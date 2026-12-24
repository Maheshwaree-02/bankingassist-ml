"""Model loading, calibrated inference, and routing service."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.schemas import IntentCandidateSchema, PredictResponse
from src.config import PROJECT_ROOT, AppConfig, get_device, load_config
from src.data import clean_text
from src.routing import load_routing_map, route_prediction


class IntentPredictor:
    """Thread-safe calibrated DistilBERT intent predictor and support router."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or load_config()
        self.device = get_device()

        model_dir = PROJECT_ROOT / self.cfg.distilbert.model_dir
        if not model_dir.exists():
            raise FileNotFoundError(f"DistilBERT model directory not found: {model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

        self.id2label: dict[int, str] = {
            int(k): v for k, v in self.model.config.id2label.items()
        }
        self.routing_map = load_routing_map(PROJECT_ROOT / self.cfg.routing.config_path)

        cal_path = Path(model_dir) / "calibration.json"
        self.temperature = 1.0
        if cal_path.exists():
            with cal_path.open("r", encoding="utf-8") as f:
                self.temperature = float(json.load(f).get("temperature", 1.0))

    def predict_batch(self, queries: list[str]) -> list[PredictResponse]:
        """Run calibrated batched inference and routing."""
        start = time.perf_counter()
        cleaned = [clean_text(q) for q in queries]
        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.distilbert.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs_batch = torch.softmax(logits / self.temperature, dim=1).detach().cpu().numpy()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = elapsed_ms / max(len(queries), 1)

        responses: list[PredictResponse] = []
        for raw_q, clean_q, probs in zip(queries, cleaned, probs_batch, strict=True):
            decision = route_prediction(
                query=clean_q,
                probs=probs,
                id2label=self.id2label,
                routing_map=self.routing_map,
                settings=self.cfg.routing,
                top_k=3,
            )
            responses.append(
                PredictResponse(
                    query=raw_q,
                    predicted_intent=decision.predicted_intent,
                    confidence=round(decision.confidence, 4),
                    margin=round(decision.margin, 4),
                    department=decision.department,
                    status=decision.status,
                    top_intents=[
                        IntentCandidateSchema(
                            intent=c.intent,
                            confidence=round(c.confidence, 4),
                            department=c.department,
                        )
                        for c in decision.top_intents
                    ],
                    latency_ms=round(per_item_ms, 2),
                )
            )
        return responses

    def predict(self, query: str) -> PredictResponse:
        """Run calibrated inference and routing for a single query."""
        return self.predict_batch([query])[0]
