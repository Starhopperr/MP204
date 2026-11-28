"""API endpoint tests using TestClient.
Author: Ahmed Bin Asad (Service & Ops Lead) - S24CSEU0975
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify GET /health returns status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_predict_valid_request():
    """Verify POST /predict returns valid status and prediction with compliant payload."""
    payload = {
        "storage_days": 120.0,
        "temp_set_c": 4.5,
        "humidity_pct": 85.0,
        "power_cuts_hours": 12.0,
        "bag_weight_kg": 50.0,
        "door_openings_per_day": 15.0,
        "crop": "potato",
        "chamber": "Chamber 1"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert isinstance(data["prediction"], float)


def test_predict_rejects_storage_days_above_300():
    """Client Rule 1: storage_days > 300 must be rejected with 422."""
    payload = {
        "storage_days": 305.0,  # Exceeds limit
        "temp_set_c": 4.5,
        "humidity_pct": 85.0,
        "power_cuts_hours": 12.0,
        "bag_weight_kg": 50.0,
        "door_openings_per_day": 15.0,
        "crop": "potato",
        "chamber": "Chamber 1"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_negative_door_openings():
    """Client Rule 2: door_openings_per_day < 0 must be rejected with 422."""
    payload = {
        "storage_days": 120.0,
        "temp_set_c": 4.5,
        "humidity_pct": 85.0,
        "power_cuts_hours": 12.0,
        "bag_weight_kg": 50.0,
        "door_openings_per_day": -2.0,  # Negative value
        "crop": "onion",
        "chamber": "Chamber 2"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    """Verify 422 when a required field is missing."""
    payload = {
        "storage_days": 120.0,
        "temp_set_c": 4.5,
        # humidity_pct missing
        "power_cuts_hours": 12.0,
        "bag_weight_kg": 50.0,
        "door_openings_per_day": 10.0,
        "crop": "apple",
        "chamber": "Chamber 3"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
