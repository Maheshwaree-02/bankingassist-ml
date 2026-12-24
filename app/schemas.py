"""Pydantic v2 request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, description="Customer support query text.")

    @field_validator("text")
    @classmethod
    def strip_and_validate_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty or whitespace-only.")
        return cleaned


class BatchPredictRequest(BaseModel):
    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=64,
        description="List of customer support queries (max 64 per batch).",
    )

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, items: list[str]) -> list[str]:
        cleaned_items: list[str] = []
        for item in items:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("Batch queries must not contain empty or whitespace-only strings.")
            if len(cleaned) > 512:
                raise ValueError("Each query in batch must be <= 512 characters.")
            cleaned_items.append(cleaned)
        return cleaned_items


class IntentCandidateSchema(BaseModel):
    intent: str
    confidence: float
    department: str


class PredictResponse(BaseModel):
    query: str
    predicted_intent: str
    confidence: float
    margin: float
    department: str
    status: Literal["AUTO_ROUTED", "NEEDS_REVIEW", "HUMAN_REVIEW", "OUT_OF_SCOPE"]
    top_intents: list[IntentCandidateSchema]
    latency_ms: float


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_latency_ms: float


class ModelInfoResponse(BaseModel):
    model_name: str
    device: str
    num_classes: int
    temperature: float
    high_confidence_threshold: float
    low_confidence_threshold: float
    min_margin: float


class HealthResponse(BaseModel):
    status: str
