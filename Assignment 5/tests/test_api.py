import pytest
from fastapi.testclient import TestClient

import main

SAMPLE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["documentation"] == "/docs"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_type"] == "RandomForestClassifier"
    assert len(data["feature_names"]) == 4
    assert 0 <= data["test_accuracy"] <= 1


def test_valid_prediction(client):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_species"] == "setosa"
    assert data["confidence"] == data["probabilities"][data["predicted_species"]]
    assert sum(data["probabilities"].values()) == pytest.approx(1, abs=0.0002)


@pytest.mark.parametrize("change", [
    {"sepal_length": -5}, {"sepal_length": 21}, {"sepal_length": "large"},
    {"sepal_length": "5.1"}, {"sepal_length": True},
])
def test_invalid_value(client, change):
    response = client.post("/predict", json={**SAMPLE, **change})
    assert response.status_code == 422


def test_missing_feature(client):
    response = client.post("/predict", json={k: v for k, v in SAMPLE.items() if k != "petal_width"})
    assert response.status_code == 422


def test_unknown_endpoint(client):
    assert client.get("/unknown").status_code == 404


def test_openapi(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "post" in response.json()["paths"]["/predict"]
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_model_unavailable(monkeypatch):
    def missing_artifact(_):
        raise FileNotFoundError("iris_model.joblib")

    monkeypatch.setattr(main.joblib, "load", missing_artifact)
    with TestClient(main.app) as test_client:
        assert test_client.get("/health").status_code == 503
        assert test_client.get("/model-info").status_code == 503
        assert test_client.post("/predict", json=SAMPLE).status_code == 503


def test_prediction_failure(client, monkeypatch):
    model = main.app.state.model_bundle["model"]

    def fail(_):
        raise RuntimeError("internal test error")

    monkeypatch.setattr(model, "predict", fail)
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 500
    assert response.json() == {"detail": "The model could not generate a prediction."}
