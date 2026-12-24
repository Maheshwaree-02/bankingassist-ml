"""Final untouched test-set evaluation, model comparison, and error analysis."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.calibrate import compute_ece
from src.config import PROJECT_ROOT, AppConfig, get_device, load_config
from src.data import load_processed_splits
from src.train_distilbert import IntentDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _predict_distilbert(
    texts: list[str],
    labels: list[int],
    model_dir: Path,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    encodings = tokenizer(texts, truncation=True, max_length=max_length)
    dataset = IntentDataset(encodings, labels)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
        pin_memory=(device.type == "cuda"),
    )

    all_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs)
            all_logits.append(outputs.logits.detach().cpu().numpy())

    return np.concatenate(all_logits, axis=0)


def _save_comparison_plot(
    baseline_metrics: dict[str, float],
    distilbert_metrics: dict[str, float],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    labels = ["Accuracy", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1"]
    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    b_vals = [baseline_metrics[k] for k in keys]
    d_vals = [distilbert_metrics[k] for k in keys]
    ax.bar(x - width / 2, b_vals, width, label="TF-IDF + LR (Baseline)", color="#718096")
    ax.bar(x + width / 2, d_vals, width, label="DistilBERT (Fine-tuned)", color="#2b6cb0")

    ax.set_ylim(0.75, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Test Set Comparison: Baseline vs. DistilBERT (3,080 queries)")
    ax.legend()

    for i, (bv, dv) in enumerate(zip(b_vals, d_vals, strict=True)):
        ax.text(i - width / 2, bv + 0.004, f"{bv:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, dv + 0.004, f"{dv:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_confused_pairs_plot(pairs: list[tuple[str, int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not pairs:
        return
    labels, counts = zip(*reversed(pairs[:15]), strict=True)
    plt.figure(figsize=(11, 6))
    plt.barh(labels, counts, color="#c53030")
    plt.xlabel("Misclassification Count")
    plt.title("Top 15 Most Confused Intent Pairs (DistilBERT on Test)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_test_evaluation(cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Evaluate baseline and calibrated DistilBERT on the untouched test split."""
    _, _, test_df = load_processed_splits(PROJECT_ROOT / cfg.data.processed_dir)
    with (PROJECT_ROOT / cfg.data.label_mapping_path).open("r", encoding="utf-8") as f:
        id2label = {int(k): v for k, v in json.load(f)["id2label"].items()}

    y_true = test_df["label"].astype(int).to_numpy()
    texts = test_df["text"].tolist()

    # 1. Baseline
    baseline_path = PROJECT_ROOT / cfg.baseline.model_dir / cfg.baseline.model_filename
    baseline_model = joblib.load(baseline_path)
    base_preds = baseline_model.predict(texts)
    base_metrics = _classification_metrics(y_true, base_preds)

    # 2. DistilBERT + Temperature Scaling
    distil_dir = PROJECT_ROOT / cfg.distilbert.model_dir
    logits = _predict_distilbert(texts, y_true.tolist(), distil_dir, cfg.distilbert.max_length)
    cal_path = distil_dir / "calibration.json"
    temperature = 1.0
    if cal_path.exists():
        with cal_path.open("r", encoding="utf-8") as f:
            temperature = float(json.load(f)["temperature"])

    raw_probs = softmax(logits, axis=1)
    cal_probs = softmax(logits / temperature, axis=1)
    distil_preds = np.argmax(cal_probs, axis=1)

    distil_metrics = _classification_metrics(y_true, distil_preds)
    distil_metrics["raw_ece"] = compute_ece(raw_probs, y_true)
    distil_metrics["calibrated_ece"] = compute_ece(cal_probs, y_true)
    distil_metrics["temperature"] = temperature

    # 3. Error Analysis CSV
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    error_rows = []
    pair_counts: Counter[str] = Counter()

    for idx, (text, true_id, pred_id, prob_vec) in enumerate(
        zip(texts, y_true, distil_preds, cal_probs, strict=True)
    ):
        if true_id != pred_id:
            top3_idx = np.argsort(prob_vec)[::-1][:3]
            top3_str = "; ".join(f"{id2label[int(i)]}:{prob_vec[int(i)]:.3f}" for i in top3_idx)
            true_name = id2label[int(true_id)]
            pred_name = id2label[int(pred_id)]
            pair_counts[f"{true_name} -> {pred_name}"] += 1
            error_rows.append(
                {
                    "test_idx": idx,
                    "text": text,
                    "true_intent": true_name,
                    "pred_intent": pred_name,
                    "confidence": float(prob_vec[int(pred_id)]),
                    "margin": float(prob_vec[top3_idx[0]] - prob_vec[top3_idx[1]]),
                    "top3": top3_str,
                }
            )

    error_df = pd.DataFrame(error_rows)
    error_csv_path = reports_dir / "error_analysis.csv"
    error_df.to_csv(error_csv_path, index=False)

    top_pairs = pair_counts.most_common(15)
    comparison_path = reports_dir / "test_comparison.json"
    summary = {
        "test_samples": len(y_true),
        "baseline": base_metrics,
        "distilbert": distil_metrics,
        "num_errors_distilbert": len(error_df),
        "top_confused_pairs": [{"pair": p, "count": c} for p, c in top_pairs],
    }
    with comparison_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save classification report & plots
    clf_report_path = reports_dir / "distilbert_test_classification_report.json"
    with clf_report_path.open("w", encoding="utf-8") as f:
        json.dump(
            classification_report(
                y_true,
                distil_preds,
                target_names=[id2label[i] for i in range(len(id2label))],
                output_dict=True,
                zero_division=0,
            ),
            f,
            indent=2,
        )

    comp_fig = reports_dir / "figures" / "model_comparison.png"
    conf_fig = reports_dir / "figures" / "top_confused_pairs.png"
    _save_comparison_plot(base_metrics, distil_metrics, comp_fig)
    _save_confused_pairs_plot(top_pairs, conf_fig)

    # Log to MLflow
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name="final_test_evaluation"):
        mlflow.log_metrics({f"test_baseline_{k}": v for k, v in base_metrics.items()})
        mlflow.log_metrics({f"test_distilbert_{k}": v for k, v in distil_metrics.items()})
        mlflow.log_artifact(str(comparison_path))
        mlflow.log_artifact(str(error_csv_path))
        mlflow.log_artifact(str(comp_fig))
        mlflow.log_artifact(str(conf_fig))

    print("=== TEST SET COMPARISON (n=3,080) ===")
    print(f"Baseline   | Macro F1={base_metrics['macro_f1']:.4f} | Acc={base_metrics['accuracy']:.4f}")
    print(
        f"DistilBERT | Macro F1={distil_metrics['macro_f1']:.4f} | Acc={distil_metrics['accuracy']:.4f} | "
        f"ECE={distil_metrics['raw_ece']:.4f} -> {distil_metrics['calibrated_ece']:.4f}"
    )
    print(f"Misclassified queries: {len(error_df)}/{len(y_true)} -> {error_csv_path}")
    return {"baseline": base_metrics, "distilbert": distil_metrics}


if __name__ == "__main__":
    config = load_config()
    run_test_evaluation(config)
