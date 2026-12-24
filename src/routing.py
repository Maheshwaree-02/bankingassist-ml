"""Confidence- and margin-based intelligent support routing engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from src.config import PROJECT_ROOT, RoutingSettings

RoutingStatus = Literal["AUTO_ROUTED", "NEEDS_REVIEW", "HUMAN_REVIEW", "OUT_OF_SCOPE"]


@dataclass(frozen=True)
class IntentCandidate:
    intent: str
    confidence: float
    department: str


@dataclass(frozen=True)
class RoutingDecision:
    predicted_intent: str
    confidence: float
    margin: float
    department: str
    status: RoutingStatus
    top_intents: list[IntentCandidate]


def load_routing_map(path: str | Path | None = None) -> dict[str, str]:
    """Load the 77-intent to banking department mapping YAML."""
    target = Path(path) if path else PROJECT_ROOT / "configs" / "intent_routing.yaml"
    with target.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    departments: dict[str, str] = data.get("departments", {})
    if not departments:
        raise ValueError(f"No department mappings found in {target}")
    return departments


def is_valid_query_text(text: str, min_chars: int = 3) -> bool:
    """Guardrail against empty, punctuation-only, or non-meaningful inputs."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return False
    return bool(re.search(r"[a-zA-Z0-9]", cleaned))


def route_prediction(
    query: str,
    probs: np.ndarray,
    id2label: dict[int, str],
    routing_map: dict[str, str],
    settings: RoutingSettings,
    top_k: int = 3,
) -> RoutingDecision:
    """Determine support department and routing status from calibrated probabilities."""
    if probs.ndim != 1:
        raise ValueError("Expected 1D probability vector for a single query.")

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_intents = [
        IntentCandidate(
            intent=id2label[int(idx)],
            confidence=float(probs[int(idx)]),
            department=routing_map.get(id2label[int(idx)], "General Support"),
        )
        for idx in top_indices
    ]

    top1 = top_intents[0]
    top2_conf = top_intents[1].confidence if len(top_intents) > 1 else 0.0
    margin = float(top1.confidence - top2_conf)

    if not is_valid_query_text(query, min_chars=settings.min_query_chars):
        return RoutingDecision(
            predicted_intent=top1.intent,
            confidence=top1.confidence,
            margin=margin,
            department="General Support",
            status="OUT_OF_SCOPE",
            top_intents=top_intents,
        )

    if top1.confidence >= settings.high_confidence_threshold and margin >= settings.min_margin:
        status: RoutingStatus = "AUTO_ROUTED"
        department = top1.department
    elif top1.confidence >= settings.low_confidence_threshold:
        status = "NEEDS_REVIEW"
        department = top1.department
    else:
        status = "HUMAN_REVIEW"
        department = "General Support"

    return RoutingDecision(
        predicted_intent=top1.intent,
        confidence=top1.confidence,
        margin=margin,
        department=department,
        status=status,
        top_intents=top_intents,
    )
