"""FastAPI application for BankingAssist ML intent classification and routing."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from app.services.predictor import IntentPredictor

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("bankingassist.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model, tokenizer, calibration, and routing table once at startup."""
    app.state.predictor = IntentPredictor()
    logger.info(
        json.dumps(
            {
                "event": "startup",
                "device": str(app.state.predictor.device),
                "temperature": app.state.predictor.temperature,
                "num_classes": len(app.state.predictor.id2label),
            }
        )
    )
    yield
    app.state.predictor = None


app = FastAPI(
    title="BankingAssist ML API",
    description="Customer Support Intent Classification & Intelligent Routing System",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            }
        )
    )
    return response


def _get_predictor(request: Request) -> IntentPredictor:
    predictor: IntentPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not loaded yet.")
    return predictor


STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse(status="ok")


@app.get("/ready", response_model=HealthResponse, tags=["Health"])
def ready(request: Request) -> JSONResponse:
    """Readiness probe verifying the model is loaded."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse(status_code=200, content={"status": "ready"})


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info(request: Request) -> ModelInfoResponse:
    """Return loaded model metadata and routing thresholds."""
    predictor = _get_predictor(request)
    return ModelInfoResponse(
        model_name=predictor.cfg.distilbert.pretrained_model_name,
        device=str(predictor.device),
        num_classes=len(predictor.id2label),
        temperature=round(predictor.temperature, 4),
        high_confidence_threshold=predictor.cfg.routing.high_confidence_threshold,
        low_confidence_threshold=predictor.cfg.routing.low_confidence_threshold,
        min_margin=predictor.cfg.routing.min_margin,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict intent, calibrated confidence, and support department for a single query."""
    predictor = _get_predictor(request)
    return predictor.predict(payload.text)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    """Predict intents and support departments for up to 64 queries."""
    predictor = _get_predictor(request)
    start = time.perf_counter()
    results = predictor.predict_batch(payload.queries)
    total_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return BatchPredictResponse(results=results, total_latency_ms=total_ms)
