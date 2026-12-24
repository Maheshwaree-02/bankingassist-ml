# BankingAssist ML – Customer Support Intent Classification & Intelligent Routing

End-to-end ML application that classifies banking customer queries into **77 intents** (`PolyAI/banking77`), calibrates prediction confidence via **Temperature Scaling**, and routes each query to the appropriate banking support department through a **FastAPI** service.

---

## System Architecture

```mermaid
flowchart LR
    A["Customer Query"] --> B["Text Normalization & Guardrails"]
    B --> C["DistilBERT Classifier (77 classes)"]
    C --> D["Temperature Scaling (T = 0.7231)"]
    D --> E["Confidence & Margin Router"]
    E -->|"conf >= 0.80 & margin >= 0.15"| F["AUTO_ROUTED -> Department"]
    E -->|"0.55 <= conf < 0.80"| G["NEEDS_REVIEW -> Department"]
    E -->|"conf < 0.55 or invalid"| H["HUMAN_REVIEW / OUT_OF_SCOPE"]
```

---

## Dataset Summary (`PolyAI/banking77`)

- **Raw splits:** `train` = 10,003 queries | `test` = 3,080 queries (balanced 40/class) | 77 intents.
- **Data hygiene:** Removed 4 normalized in-train duplicates and 7 cross-split overlapping queries from `train`, keeping the official `test` set completely untouched.
- **Processed splits:** `train` = **8,493** | `val` = **1,499** (stratified 85/15) | `test` = **3,080**.
- **Token lengths:** P99 = 53 DistilBERT tokens, max = 98 (`max_length=128` covers 100% with dynamic padding).

---

## Model Evaluation & Calibration Results (`n = 3,080` Test Set)

| Metric | TF-IDF + LR (Baseline) | DistilBERT (Calibrated) |
|---|---:|---:|
| **Accuracy** | 0.8877 | **0.8984** |
| **Macro Precision** | 0.8932 | **0.9080** |
| **Macro Recall** | 0.8877 | **0.8984** |
| **Macro F1** *(Primary)* | 0.8879 | **0.8973** |
| **Weighted F1** | 0.8879 | **0.8973** |
| **ECE (Test)** | — | `0.1190` → **`0.0155`** ($T = 0.7231$) |

---

## Inference Latency Benchmarks (50 runs, CPU)

| Model / Mode | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|---:|
| TF-IDF + LR (single) | 0.75 | 0.74 | 0.83 | 0.89 |
| DistilBERT (single) | 20.87 | 21.13 | 22.36 | 22.76 |
| DistilBERT (batch = 16) | 46.42 | 46.94 | 48.40 | 49.06 |

---

## Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the ML Pipeline
```bash
# Data preprocessing & leakage-free splits
python -m src.data

# Train & track TF-IDF + LR baseline experiments
python -m src.train_baseline

# Fine-tune DistilBERT (CUDA / Apple Silicon MPS / CPU)
python -m src.train_distilbert

# Fit temperature scaling calibration on validation logits
python -m src.calibrate

# Evaluate both models on untouched test set & export error_analysis.csv
python -m src.evaluate

# View MLflow experiment dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. Serve the FastAPI Application
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I lost my card and need to freeze it"}'
```

### 4. Run Tests & Linter
```bash
ruff check src/ app/ tests/
pytest -v
```

---

## Known Limitations & Future Scope
- **Out-of-domain queries:** Short/punctuation-only inputs are caught as `OUT_OF_SCOPE`; semantic OOD queries (e.g., non-banking topics) rely on calibrated confidence + margin thresholds.
- **Confused fine-grained pairs:** Most remaining errors occur between closely related intents (e.g., `virtual_card_not_working` vs. `getting_virtual_card`).
- **Future scope:** Containerization (Docker), ONNX/INT8 quantization, and drift monitoring on logged predictions.
