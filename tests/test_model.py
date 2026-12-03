import pytest

import train
from app import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_labels_are_flipped_so_1_is_malignant():
    X, y = train.load_data()
    assert X.shape == (569, 30)
    assert y.sum() == 212  # the dataset has 212 malignant cases


def test_metrics_are_strong(client):
    m = client.get("/api/metrics").get_json()
    assert m["test_accuracy"] > 0.93
    assert m["test_recall"] > 0.9
    assert len(m["model_comparison"]) == 4


def test_predicts_on_real_samples(client):
    for _ in range(5):
        sample = client.get("/api/sample").get_json()
        res = client.post("/api/predict", json={"features": sample["features"]}).get_json()
        assert res["prediction"] in {"Benign", "Malignant"}


def test_rejects_unknown_or_bad_features(client):
    assert client.post("/api/predict", json={"features": {"height": 1}}).status_code == 400
    assert client.post("/api/predict", json={"features": {"mean radius": "big"}}).status_code == 400


def test_pages_and_charts_served(client):
    assert b"Breast Cancer Predictor" in client.get("/").data
    assert client.get("/artifacts/confusion_matrix.png").status_code == 200
