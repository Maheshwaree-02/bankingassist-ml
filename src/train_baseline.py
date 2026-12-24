"""TF-IDF + Logistic Regression baseline experiments with MLflow tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, AppConfig, load_config, set_seed
from src.data import load_processed_splits


@dataclass(frozen=True)
class BaselineExperiment:
    run_name: str
    ngram_range: tuple[int, int]
    sublinear_tf: bool
    c_value: float
    class_weight: str | None


EXPERIMENTS: list[BaselineExperiment] = [
    BaselineExperiment("tfidf_unigram_C1", (1, 1), False, 1.0, None),
    BaselineExperiment("tfidf_bigram_C1", (1, 2), True, 1.0, None),
    BaselineExperiment("tfidf_bigram_C0.1", (1, 2), True, 0.1, None),
    BaselineExperiment("tfidf_bigram_C5", (1, 2), True, 5.0, None),
    BaselineExperiment("tfidf_bigram_C10", (1, 2), True, 10.0, None),
    BaselineExperiment("tfidf_bigram_C5_balanced", (1, 2), True, 5.0, "balanced"),
]


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute classification metrics with Macro F1 as primary metric."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def run_baseline_experiments(cfg: AppConfig) -> tuple[str, dict[str, float]]:
    """Train and evaluate baseline experiments, logging all runs to MLflow."""
    set_seed(cfg.project.seed)

    train_df, val_df, _ = load_processed_splits(PROJECT_ROOT / cfg.data.processed_dir)
    model_dir = PROJECT_ROOT / cfg.baseline.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    best_macro_f1 = -1.0
    best_run_name = ""
    best_metrics: dict[str, float] = {}
    best_pipeline: Pipeline | None = None
    best_val_preds: pd.Series | None = None

    for exp in EXPERIMENTS:
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=exp.ngram_range,
                        max_features=cfg.baseline.max_features,
                        sublinear_tf=exp.sublinear_tf,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=exp.c_value,
                        max_iter=cfg.baseline.max_iter,
                        class_weight=exp.class_weight,
                        random_state=cfg.project.seed,
                    ),
                ),
            ]
        )

        pipeline.fit(train_df["text"], train_df["label"])
        val_preds = pipeline.predict(val_df["text"])
        metrics = compute_metrics(val_df["label"], val_preds)

        with mlflow.start_run(run_name=exp.run_name):
            mlflow.log_params(
                {
                    "model_family": "tfidf_logistic_regression",
                    "ngram_range": str(exp.ngram_range),
                    "sublinear_tf": exp.sublinear_tf,
                    "max_features": cfg.baseline.max_features,
                    "C": exp.c_value,
                    "class_weight": str(exp.class_weight),
                    "seed": cfg.project.seed,
                    "split": "val",
                }
            )
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

        print(
            f"[{exp.run_name}] val_macro_f1={metrics['macro_f1']:.4f} | "
            f"val_accuracy={metrics['accuracy']:.4f} | val_weighted_f1={metrics['weighted_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_run_name = exp.run_name
            best_metrics = metrics
            best_pipeline = pipeline
            best_val_preds = val_preds

    if best_pipeline is None or best_val_preds is None:
        raise RuntimeError("No baseline experiments succeeded.")

    best_model_path = model_dir / cfg.baseline.model_filename
    joblib.dump(best_pipeline, best_model_path)

    report_path = model_dir / "val_classification_report.json"
    report = classification_report(val_df["label"], best_val_preds, output_dict=True, zero_division=0)
    with Path(report_path).open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with mlflow.start_run(run_name=f"{best_run_name}_best_artifact"):
        mlflow.log_params({"best_run": best_run_name, "model_family": "tfidf_logistic_regression"})
        mlflow.log_metrics({f"val_{k}": v for k, v in best_metrics.items()})
        mlflow.log_artifact(str(best_model_path))
        mlflow.log_artifact(str(report_path))

    print(f"\nBest baseline: {best_run_name} (val_macro_f1={best_macro_f1:.4f}) -> {best_model_path}")
    return best_run_name, best_metrics


if __name__ == "__main__":
    config = load_config()
    run_baseline_experiments(config)
