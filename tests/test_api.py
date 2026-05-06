"""Tests for the FastAPI serving layer (transferlab.serving.api).

Uses a FakePredictor — no real model is loaded, no files are read,
uvicorn is never started.

Run with:
    pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient

from transferlab.serving.api import create_app

# ---------------------------------------------------------------------------
# Fake predictor
# ---------------------------------------------------------------------------


class FakePredictor:
    model_dir = "fake/model"
    temperature = 1.5
    abstention_threshold = 0.5
    max_length = 512
    device = "cpu"
    id2label = {0: "balance", 1: "card_arrival"}

    def predict(self, text: str) -> dict:
        if text == "bad":
            raise ValueError("bad input")
        return {
            "label": "card_arrival",
            "raw_label": "card_arrival",
            "confidence": 0.9,
            "abstained": False,
            "probabilities": {"balance": 0.1, "card_arrival": 0.9},
            "model_dir": self.model_dir,
            "temperature": self.temperature,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(text) for text in texts]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def client() -> TestClient:
    app = create_app(predictor=FakePredictor())
    return TestClient(app)


@pytest.fixture()
def no_model_client() -> TestClient:
    """Client for an app where the predictor was never loaded."""
    app = create_app(predictor=None, predictor_settings=None)
    return TestClient(app)


# ---------------------------------------------------------------------------
# Ops endpoints
# ---------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_when_model_loaded(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["model_loaded"] is True


def test_ready_when_predictor_missing(no_model_client: TestClient) -> None:
    response = no_model_client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["model_loaded"] is False


# ---------------------------------------------------------------------------
# Model-info endpoint
# ---------------------------------------------------------------------------


def test_model_info(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_dir"] == FakePredictor.model_dir
    assert data["labels"] == ["balance", "card_arrival"]
    assert data["temperature"] == FakePredictor.temperature
    assert data["abstention_threshold"] == FakePredictor.abstention_threshold
    assert data["max_length"] == FakePredictor.max_length
    assert data["device"] == FakePredictor.device


# ---------------------------------------------------------------------------
# /predict endpoint
# ---------------------------------------------------------------------------


def test_predict_success(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "When will my replacement card arrive?"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "card_arrival"
    assert data["raw_label"] == "card_arrival"
    assert data["confidence"] == pytest.approx(0.9)
    assert data["abstained"] is False
    assert "probabilities" in data
    assert data["model_dir"] == FakePredictor.model_dir
    assert data["temperature"] == FakePredictor.temperature


def test_predict_rejects_empty_text(client: TestClient) -> None:
    response = client.post("/predict", json={"text": ""})
    assert response.status_code in (400, 422)


def test_predict_value_error_becomes_400(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "bad"})
    assert response.status_code == 400
    assert "bad input" in response.json()["detail"]


def test_predict_when_not_ready_returns_503(no_model_client: TestClient) -> None:
    response = no_model_client.post(
        "/predict", json={"text": "When will my replacement card arrive?"}
    )
    assert response.status_code == 503


# ---------------------------------------------------------------------------
# /predict_batch endpoint
# ---------------------------------------------------------------------------


def test_predict_batch_success(client: TestClient) -> None:
    response = client.post("/predict_batch", json={"texts": ["one", "two"]})
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_predict_batch_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/predict_batch", json={"texts": []})
    assert response.status_code in (400, 422)
