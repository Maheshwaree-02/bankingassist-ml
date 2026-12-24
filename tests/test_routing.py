"""Unit tests for 77-intent department mapping and routing thresholds."""

import json

import numpy as np

from src.config import PROJECT_ROOT, RoutingSettings, load_config
from src.routing import load_routing_map, route_prediction


def test_all_77_intents_mapped_to_departments():
    cfg = load_config()
    with (PROJECT_ROOT / cfg.data.label_mapping_path).open("r", encoding="utf-8") as f:
        id2label = json.load(f)["id2label"]

    routing_map = load_routing_map(PROJECT_ROOT / cfg.routing.config_path)
    assert len(routing_map) == 77

    for intent in id2label.values():
        assert intent in routing_map, f"Missing routing for intent: {intent}"
        assert isinstance(routing_map[intent], str) and len(routing_map[intent].strip()) > 0


def _dummy_setup():
    id2label = {0: "lost_or_stolen_card", 1: "compromised_card", 2: "card_arrival"}
    routing_map = {
        "lost_or_stolen_card": "Fraud & Security",
        "compromised_card": "Fraud & Security",
        "card_arrival": "Card Services",
    }
    settings = RoutingSettings(
        high_confidence_threshold=0.80,
        low_confidence_threshold=0.55,
        min_margin=0.15,
        min_query_chars=3,
    )
    return id2label, routing_map, settings


def test_auto_routed_high_confidence_and_margin():
    id2label, routing_map, settings = _dummy_setup()
    probs = np.array([0.90, 0.06, 0.04])
    decision = route_prediction("I lost my card", probs, id2label, routing_map, settings)
    assert decision.status == "AUTO_ROUTED"
    assert decision.department == "Fraud & Security"
    assert decision.predicted_intent == "lost_or_stolen_card"
    assert len(decision.top_intents) == 3


def test_needs_review_and_human_review_thresholds():
    id2label, routing_map, settings = _dummy_setup()
    probs_low = np.array([0.50, 0.45, 0.05])
    decision_low = route_prediction("My card might be stolen", probs_low, id2label, routing_map, settings)
    assert decision_low.status == "HUMAN_REVIEW"
    assert decision_low.department == "General Support"

    probs_med = np.array([0.65, 0.30, 0.05])
    decision_med = route_prediction("Card issue", probs_med, id2label, routing_map, settings)
    assert decision_med.status == "NEEDS_REVIEW"
    assert decision_med.department == "Fraud & Security"


def test_out_of_scope_short_or_punctuation_query():
    id2label, routing_map, settings = _dummy_setup()
    probs = np.array([0.95, 0.03, 0.02])
    decision = route_prediction("???", probs, id2label, routing_map, settings)
    assert decision.status == "OUT_OF_SCOPE"
    assert decision.department == "General Support"
