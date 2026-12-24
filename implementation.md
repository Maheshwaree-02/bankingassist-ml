# BankingAssist ML – Upgraded End-to-End Implementation Plan

> **Scope:** Customer Support Intent Classification & Intelligent Routing System (`PolyAI/banking77`, TF-IDF + Logistic Regression baseline, Fine-tuned DistilBERT, Calibration, MLflow, FastAPI, Pytest). *(Docker/containerization deferred to future scope.)*

This document refines the original 10-phase roadmap to eliminate data leakage risks, fix MLOps ordering (tracking experiments from Day 1), add probability calibration & out-of-scope handling, and harden FastAPI serving for production readiness.

---

## 1. Key Architectural & Methodological Upgrades

1. **Preserve the Official `PolyAI/banking77` Test Split**
   - `PolyAI/banking77` ships with `train` (10,003 rows) and `test` (3,080 rows).
   - Do **not** merge and re-split `train + test` unless you deduplicate first. Instead, keep the official `test` set completely untouched for final evaluation, and split `train` into **85% train / 15% validation** (stratified on `label`). This keeps your metrics directly comparable to published Banking77 benchmarks.
2. **Shift MLflow Left (Phase 0 / Phase 3, not Phase 6)**
   - Initialize MLflow tracking *before* training the baseline so every TF-IDF experiment, DistilBERT epoch, confusion matrix, and calibration run is logged automatically.
3. **Scripts First, Notebooks Second**
   - Use Jupyter notebooks strictly for **EDA** (`01_data_exploration.ipynb`) and **post-hoc error analysis** (`05_error_analysis.ipynb`).
   - Put all preprocessing, training, evaluation, and calibration into importable `src/` modules driven by a central config (`configs/config.yaml`) and CLI entrypoints.
4. **Confidence Calibration & Out-of-Scope (OOS) Guardrails**
   - Raw softmax probabilities from transformers are overconfident on ambiguous or non-banking queries.
   - Add **Temperature Scaling** fitted on the validation set, measure **Expected Calibration Error (ECE)**, and combine calibrated confidence with **top-1 vs. top-2 margin** and **gibberish/length checks** before auto-routing.
5. **FastAPI Production Hygiene**
   - Use FastAPI `lifespan` (not deprecated `on_event`), run PyTorch inference in sync endpoints (or `run_in_threadpool`) so the asyncio event loop is never blocked, cap `/predict/batch` size, and embed `id2label` / `label2id` directly inside the saved Hugging Face model `config.json`.

---

## 2. Project Structure

```text
bankingassist-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Lint (ruff) + unit/API tests (pytest)
├── configs/
│   ├── config.yaml                 # Hyperparameters, paths, seeds, thresholds
│   └── intent_routing.yaml         # Single source of truth: 77 intents -> departments
├── data/
│   ├── raw/                        # Git-ignored cached Hugging Face dataset
│   └── processed/                  # Git-ignored train.parquet / val.parquet / test.parquet
├── notebooks/
│   ├── 01_data_exploration.ipynb   # EDA, class balance, duplicates, token lengths
│   └── 02_error_analysis.ipynb     # Confusion pairs, misclassified samples, ECE plots
├── src/
│   ├── __init__.py
│   ├── config.py                   # Pydantic/YAML config loader + seed setter
│   ├── data.py                     # Download, deduplicate check, stratified split
│   ├── train_baseline.py           # TF-IDF + Logistic Regression + MLflow logging
│   ├── train_distilbert.py         # PyTorch + HF DistilBERT + AdamW + warmup + MLflow
│   ├── calibrate.py                # Temperature scaling & threshold calibration on val set
│   ├── evaluate.py                 # Test-set metrics, macro F1, confusion matrix, error log
│   └── routing.py                  # Confidence + margin + OOS routing engine
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app with lifespan, middleware, endpoints
│   ├── schemas.py                  # Pydantic v2 request/response models & validation
│   └── services/
│       └── predictor.py            # Model/tokenizer loader, device handling, batch inference
├── tests/
│   ├── test_data.py                # Split integrity, no leakage, label mapping
│   ├── test_routing.py             # All 77 intents mapped, threshold & margin logic
│   ├── test_api.py                 # Endpoint validation, batch limits, error codes
│   └── test_behavioral.py          # Slice & invariance tests (typos, urgency, gibberish)
├── models/                         # Git-ignored saved baseline (.joblib) & distilbert/
├── mlruns/                         # Git-ignored local MLflow tracking store
├── pyproject.toml                  # Dependencies, ruff, pytest config
└── README.md
```

---

## 3. Phase-by-Phase Execution Plan

### Phase 0 – Project Setup, Reproducibility & MLflow Init (0.5 day)
- Initialize Git repo `bankingassist-ml` with Python 3.11+ virtual environment.
- Manage dependencies in `pyproject.toml` (plus locked `requirements.txt` if needed):
  - Core: `pandas`, `numpy`, `pyarrow`, `pyyaml`, `pydantic`, `pydantic-settings`
  - ML/NLP: `scikit-learn`, `torch`, `transformers`, `datasets`, `accelerate`, `joblib`
  - Tracking/Viz: `mlflow`, `matplotlib`, `seaborn`
  - Serving/Testing: `fastapi`, `uvicorn[standard]`, `pytest`, `httpx`, `ruff`
- Configure `.gitignore` to exclude `.venv/`, `data/`, `models/`, `mlruns/`, `__pycache__/`.
- Implement `src/config.py` with global deterministic seeding (`random`, `numpy`, `torch`, `torch.manual_seed`, `mps`/`cuda` seeds).
- Verify MLflow local tracking (`mlflow ui`) works before running any model.

**Deliverables:** `pyproject.toml`, `.gitignore`, `configs/config.yaml`, `src/config.py`, initialized Git repo.

---

### Phase 1 – Dataset Understanding & EDA (1 day)
- Load `PolyAI/banking77` via `datasets.load_dataset("PolyAI/banking77")`.
  - Note: Columns are `text` (string) and `label` (int `0..76` with `ClassLabel` names), **not** `category`.
- Audit both `train` (10,003) and `test` (3,080) splits:
  - Missing/empty/whitespace-only texts.
  - Exact duplicates *within* `train` and *across* `train` vs `test` (check if any duplicate texts have conflicting labels).
  - Class distribution across all 77 intents (min, max, median counts).
  - Character length and DistilBERT subword token length distribution (check 95th/99th percentile to justify `max_length`).
  - Top unigrams/bigrams per high-frequency intent.

**Deliverables:** `notebooks/01_data_exploration.ipynb`, EDA plots saved to `reports/figures/`, documented cleaning decisions.

---

### Phase 2 – Data Preprocessing & Leakage-Free Splitting (0.5–1 day)
- Implement `src/data.py`:
  - Normalize Unicode (NFC) and collapse excessive whitespace without stripping punctuation or stopwords (DistilBERT uses full natural-language context).
  - Resolve exact duplicates with identical labels in `train`; flag/remove any cross-split overlap between `train` and `test` if discovered.
  - Split `train` into **85% train / 15% validation** using `stratify=df["label"]`, keeping the official `test` set completely untouched.
  - Save `data/processed/{train,val,test}.parquet` and `configs/label_mapping.json` (`id2label`, `label2id`).

**Deliverables:** `src/data.py`, processed parquet splits, unit tests in `tests/test_data.py`.

---

### Phase 3 – Baseline ML Model + MLflow Tracking (1 day)
- Implement `src/train_baseline.py`:
  - Fit `TfidfVectorizer` **only on `train`** (never on `val` or `test`).
  - Run structured experiments logged to MLflow (`BankingAssist-Intent-Classification`):
    1. Unigram TF-IDF (`ngram_range=(1, 1)`) + Logistic Regression (`C=1.0`)
    2. Unigram + Bigram TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) + Logistic Regression
    3. Regularization sweep (`C in [0.1, 1.0, 5.0, 10.0]`) + `class_weight="balanced"` comparison
  - Evaluate on `val` using Accuracy, Macro Precision, Macro Recall, **Macro F1 (primary)**, and Weighted F1.
  - Save best baseline pipeline to `models/baseline/tfidf_lr.joblib` and log it as an MLflow artifact.

**Deliverables:** `src/train_baseline.py`, logged MLflow baseline runs, `models/baseline/tfidf_lr.joblib`.

---

### Phase 4 – Fine-Tune DistilBERT with PyTorch (2–3 days)
- Implement `src/train_distilbert.py`:
  - Model: `distilbert-base-uncased` via `AutoModelForSequenceClassification.from_pretrained(..., num_labels=77, id2label=id2label, label2id=label2id)`.
  - Tokenization: `DataCollatorWithPadding` (dynamic padding per batch) with `max_length=128` (or `96` based on Phase 1 P99 token length).
  - Device handling: Auto-select `cuda` → `mps` (Apple Silicon, with `pin_memory=False`) → `cpu`.
  - Training setup:
    - Optimizer: `AdamW(lr=2e-5, weight_decay=0.01)`
    - Scheduler: `get_linear_schedule_with_warmup` (10% warmup steps)
    - Gradient clipping: `clip_grad_norm_(model.parameters(), 1.0)`
    - Epochs: `5` with **early stopping** (patience `2`) monitoring **validation Macro F1**.
  - Log per-epoch train loss, val loss, val accuracy, and val Macro F1 to MLflow.
  - Save best checkpoint + tokenizer (`save_pretrained("models/distilbert")`) so `id2label` is bundled in `config.json`.

**Deliverables:** `src/train_distilbert.py`, fine-tuned model & tokenizer in `models/distilbert/`, MLflow training curves.

---

### Phase 5 – Confidence Calibration & Intelligent Routing Engine (1 day)
- Implement `src/calibrate.py`:
  - Fit a **Temperature Scaling** parameter `T` on validation logits to minimize NLL.
  - Compute **Expected Calibration Error (ECE)** before and after scaling.
  - Save `T` into `models/distilbert/calibration.json`.
- Create `configs/intent_routing.yaml`:
  - Map all **77 intents** to ~8–10 banking departments (e.g., *Card Services*, *Fraud & Security*, *Cash Operations*, *Transfers & Payments*, *Fees & Charges*, *Account & KYC*, *FX & Travel*, *App Support*).
- Implement `src/routing.py`:
  - Calibrated confidence + **top-1 vs. top-2 margin** + input sanity checks:
    - `AUTO_ROUTED`: `confidence >= T_high` (calibrated on val) AND `margin >= M_min`
    - `NEEDS_REVIEW`: `T_low <= confidence < T_high` OR `margin < M_min`
    - `HUMAN_REVIEW` / `OUT_OF_SCOPE`: `confidence < T_low`
  - Return top-3 predicted intents with probabilities.

**Deliverables:** `src/calibrate.py`, `configs/intent_routing.yaml`, `src/routing.py`, `tests/test_routing.py`.

---

### Phase 6 – Final Test Evaluation & Error Analysis (1 day)
- Implement `src/evaluate.py`:
  - Run both Baseline and DistilBERT **once** on the untouched `test` set.
  - Compute Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, ECE, and per-class F1.
  - Generate normalized confusion matrix & top-15 most confused intent pairs.
  - Export all misclassified test examples (`text`, `true_intent`, `pred_intent`, `confidence`, `top3`) to `reports/error_analysis.csv`.
  - Log final comparison metrics and artifacts to MLflow.
- Inspect `reports/error_analysis.csv` in `notebooks/02_error_analysis.ipynb`.

**Deliverables:** `src/evaluate.py`, `notebooks/02_error_analysis.ipynb`, `reports/error_analysis.csv`, MLflow comparison artifacts.

---

### Phase 7 – FastAPI Model Serving (1–2 days)
- Implement `app/schemas.py` (Pydantic v2):
  - `PredictRequest`: strip whitespace, enforce `min_length=3`, `max_length=512`.
  - `BatchPredictRequest`: enforce `1 <= len(queries) <= 64`.
  - `PredictResponse`: `query`, `predicted_intent`, `confidence`, `margin`, `department`, `status`, `top_intents`, `latency_ms`.
- Implement `app/services/predictor.py`:
  - Singleton/lifespan-loaded model, tokenizer, and temperature scaler; `model.eval()`; `torch.inference_mode()`.
  - Dynamic batch tokenization for `/predict/batch`.
- Implement `app/main.py`:
  - `lifespan` context manager to load model once at startup.
  - Endpoints:
    - `GET /health` (liveness) & `GET /ready` (model loaded check)
    - `GET /model/info` (model name, device, calibration temperature, num classes)
    - `POST /predict` (sync handler so FastAPI runs it in threadpool without blocking event loop)
    - `POST /predict/batch` (sync handler, capped batch size)
  - Structured JSON logging with `request_id` and `latency_ms` middleware.

**Deliverables:** `app/main.py`, `app/schemas.py`, `app/services/predictor.py`.

---

### Phase 8 – Testing, Benchmarking, Containerization & Docs (1–2 days)
- **Testing (`pytest`)**:
  - `tests/test_data.py`: no train/val/test leakage, exact 77 labels.
  - `tests/test_routing.py`: 100% of 77 intents mapped to valid departments, threshold/margin edge cases.
  - `tests/test_api.py`: FastAPI `TestClient` tests for `/health`, `/predict`, `/predict/batch`, empty/oversized inputs, batch limit exceeded (`422`).
  - `tests/test_behavioral.py`: Minimum Functionality Tests (known banking queries, typos, gibberish/OOS queries).
- **Benchmarking**:
  - Measure P50 / P95 / P99 latency (ms) and peak RSS memory for:
    - TF-IDF + LR vs. DistilBERT (single & batch=16) on CPU/MPS.
- **CI & Docs**:
  - Add `.github/workflows/ci.yml` running `ruff check` and `pytest` (mocking heavy model weights in CI or using tiny test fixture).
  - Complete `README.md` with architecture diagram, dataset summary, baseline vs. DistilBERT comparison table, calibration results, latency benchmarks, API usage examples, and known limitations.
  - *(Future scope: Dockerfile & containerization.)*

**Deliverables:** Complete test suite, `.github/workflows/ci.yml`, `README.md`.

**Deliverables:** Complete test suite, `Dockerfile`, `.github/workflows/ci.yml`, `README.md`.
