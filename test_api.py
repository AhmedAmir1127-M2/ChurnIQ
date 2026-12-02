
from fastapi.testclient import TestClient
from api import app, classify_risk
import pytest

client = TestClient(app)


# Test 1: Home endpoint
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["application"] == "ChurnIQ"


# Test 2: API health
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


# Test 3: Model metrics
def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200

    data = response.json()

    assert "Accuracy" in data
    assert "ROC-AUC" in data
    assert 0 <= data["Accuracy"] <= 1
    assert 0 <= data["ROC-AUC"] <= 1


# Test 4: Sample customer
def test_sample_customer():
    response = client.get("/sample")
    assert response.status_code == 200
    assert len(response.json()) == 13


# Test 5: Valid prediction
def test_valid_prediction():
    customer = client.get("/sample").json()

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["churn_score"] <= 1
    assert result["risk_level"] in [
        "Low", "Medium", "High"
    ]


# Test 6: Missing feature
def test_missing_feature():
    customer = client.get("/sample").json()

    del customer["complains"]

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 7: Invalid input
def test_invalid_input():
    customer = client.get("/sample").json()

    customer["complains"] = 999

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 8: Negative customer usage
def test_negative_usage():
    customer = client.get("/sample").json()

    customer["seconds_of_use"] = -100

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 9: Risk classification
@pytest.mark.parametrize(
    "score,expected",
    [
        (0.00, "Low"),
        (0.29, "Low"),
        (0.30, "Medium"),
        (0.50, "Medium"),
        (0.69, "Medium"),
        (0.70, "High"),
        (0.95, "High"),
        (1.00, "High")
    ]
)
def test_risk_classification(score, expected):
    assert classify_risk(score) == expected


# Test 10: Prediction consistency
def test_prediction_consistency():
    customer = client.get("/sample").json()

    first = client.post("/predict", json=customer)
    second = client.post("/predict", json=customer)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
