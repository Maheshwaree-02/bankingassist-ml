"""Behavioral & Minimum Functionality Tests (MFT) for intent routing."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    ("query", "expected_intent", "expected_dept"),
    [
        ("I lost my card and need to freeze it", "lost_or_stolen_card", "Fraud & Security"),
        ("When will my new physical card arrive in the mail?", "card_arrival", "Card Services"),
        ("I want to close and delete my bank account", "terminate_account", "Account & KYC"),
        ("Why did I get charged a fee for transferring money?", "transfer_fee_charged", "Fees & Charges"),
    ],
)
def test_known_banking_intents(client: TestClient, query: str, expected_intent: str, expected_dept: str):
    resp = client.post("/predict", json={"text": query})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_intent"] == expected_intent
    assert body["department"] == expected_dept


def test_exchange_rate_intent_top_prediction(client: TestClient):
    resp = client.post("/predict", json={"text": "What is the current exchange rate for euros?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_intent"] == "exchange_rate"
    assert body["status"] in {"AUTO_ROUTED", "NEEDS_REVIEW", "HUMAN_REVIEW"}


def test_heavy_typos_fall_back_safely_to_human_review(client: TestClient):
    resp = client.post("/predict", json={"text": "i lst my crd and need to freze it"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "HUMAN_REVIEW"
    assert body["department"] == "General Support"


def test_out_of_scope_punctuation_guardrail(client: TestClient):
    resp = client.post("/predict", json={"text": "???"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "OUT_OF_SCOPE"
