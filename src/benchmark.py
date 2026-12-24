"""Latency benchmarking for TF-IDF + LR baseline vs. calibrated DistilBERT."""

from __future__ import annotations

import json
import time

import joblib
import numpy as np

from app.services.predictor import IntentPredictor
from src.config import PROJECT_ROOT, load_config


def _percentile_stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=float)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def run_benchmark(n_runs: int = 50) -> dict[str, object]:
    cfg = load_config()
    sample_query = "I tried to withdraw cash at an ATM but the machine kept my card."
    batch_queries = [sample_query] * 16

    baseline = joblib.load(PROJECT_ROOT / cfg.baseline.model_dir / cfg.baseline.model_filename)
    predictor = IntentPredictor(cfg)

    # Warmup
    for _ in range(5):
        baseline.predict_proba([sample_query])
        predictor.predict(sample_query)
        predictor.predict_batch(batch_queries)

    base_latencies: list[float] = []
    distil_single_latencies: list[float] = []
    distil_batch_latencies: list[float] = []

    for _ in range(n_runs):
        t0 = time.perf_counter()
        baseline.predict_proba([sample_query])
        base_latencies.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        predictor.predict(sample_query)
        distil_single_latencies.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        predictor.predict_batch(batch_queries)
        distil_batch_latencies.append((time.perf_counter() - t0) * 1000.0)

    results = {
        "device": str(predictor.device),
        "n_runs": n_runs,
        "baseline_single": _percentile_stats(base_latencies),
        "distilbert_single": _percentile_stats(distil_single_latencies),
        "distilbert_batch_16": _percentile_stats(distil_batch_latencies),
    }

    out_path = PROJECT_ROOT / "reports" / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_benchmark()
