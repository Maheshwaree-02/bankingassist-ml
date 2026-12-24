"""Integration and validation tests for the FastAPI serving layer."""

from fastapi.testclient import TestClient

from app.main import app


def test_ui_root_and_health_ready_model_info():
    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "BankingAssist ML" in r_ui.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json() == {"status": "ready"}

        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["num_classes"] == 77
        assert info["model_name"] == "distilbert-base-uncased"


def test_predict_single_query():
    with TestClient(app) as client:
        resp = client.post("/predict", json={"text": "I lost my card and need to freeze it"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_intent"] == "lost_or_stolen_card"
        assert body["department"] == "Fraud & Security"
        assert 0.0 <= body["confidence"] <= 1.0
        assert len(body["top_intents"]) == 3
        assert "X-Process-Time-Ms" in resp.headers


def test_predict_batch_and_validation_errors():
    with TestClient(app) as client:
        # Valid batch
        resp = client.post(
            "/predict/batch",
            json={
                "queries": [
                    "Where is my new card?",
                    "Why was I charged an extra fee on my transfer?",
                ]
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 2
        assert data["total_latency_ms"] >= 0

        # Empty string -> 422
        r_empty = client.post("/predict", json={"text": "   "})
        assert r_empty.status_code == 422

        # Too long (>512 chars) -> 422
        r_long = client.post("/predict", json={"text": "a" * 600})
        assert r_long.status_code == 422

        # Batch > 64 -> 422
        r_big_batch = client.post("/predict/batch", json={"queries": ["help"] * 65})
        assert r_big_batch.status_code == 422
