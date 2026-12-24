"""Post-hoc temperature scaling calibration and ECE evaluation on validation logits."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from src.config import PROJECT_ROOT, AppConfig, load_config


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Compute mean negative log-likelihood for temperature-scaled logits."""
    scaled = logits / temperature
    probs = softmax(scaled, axis=1)
    eps = 1e-12
    selected = np.clip(probs[np.arange(len(labels)), labels], eps, 1.0)
    return float(-np.mean(np.log(selected)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)

        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)

    return float(ece)


def fit_temperature_scaling(cfg: AppConfig) -> dict[str, float]:
    """Fit optimal temperature T on validation logits and save calibration.json."""
    model_dir = PROJECT_ROOT / cfg.distilbert.model_dir
    logits_path = model_dir / "val_logits.npy"
    labels_path = model_dir / "val_labels.npy"

    if not logits_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Missing validation logits/labels in {model_dir}. Run Phase 4 training first."
        )

    logits = np.load(logits_path)
    labels = np.load(labels_path)

    raw_probs = softmax(logits, axis=1)
    raw_nll = compute_nll(logits, labels, temperature=1.0)
    raw_ece = compute_ece(raw_probs, labels)

    res = minimize_scalar(
        lambda t: compute_nll(logits, labels, t),
        bounds=(0.1, 10.0),
        method="bounded",
    )
    optimal_t = float(res.x)

    cal_probs = softmax(logits / optimal_t, axis=1)
    cal_nll = compute_nll(logits, labels, temperature=optimal_t)
    cal_ece = compute_ece(cal_probs, labels)

    calibration_data = {
        "temperature": optimal_t,
        "raw_nll": raw_nll,
        "calibrated_nll": cal_nll,
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
    }

    cal_path = Path(model_dir) / "calibration.json"
    with cal_path.open("w", encoding="utf-8") as f:
        json.dump(calibration_data, f, indent=2)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name="distilbert_temperature_calibration"):
        mlflow.log_params({"model_family": "distilbert", "calibration": "temperature_scaling"})
        mlflow.log_metrics(calibration_data)
        mlflow.log_artifact(str(cal_path))

    print(
        f"Calibration complete | T={optimal_t:.4f} | "
        f"NLL: {raw_nll:.4f} -> {cal_nll:.4f} | "
        f"ECE: {raw_ece:.4f} -> {cal_ece:.4f}"
    )
    return calibration_data


if __name__ == "__main__":
    config = load_config()
    fit_temperature_scaling(config)
