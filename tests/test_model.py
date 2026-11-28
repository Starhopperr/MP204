"""Model and parameter tests.
Author: Riya Yadav (Model Lead) - S24CSEU1558
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from src.mp204.utils import load_params
from src.mp204.train import build_pipeline


def test_params_loading():
    """Verify params.yaml loads correctly via load_params."""
    params = load_params()
    assert "data" in params
    assert "features" in params
    assert "tracking" in params
    assert params["tracking"]["registered_model_name"] == "mp204_model"


def test_model_pipeline_synthetic_train_and_predict():
    """Verify that build_pipeline fits and predicts on synthetic data."""
    num_cols = [
        "storage_days", "temp_set_c", "humidity_pct",
        "power_cuts_hours", "bag_weight_kg", "door_openings_per_day"
    ]
    cat_cols = ["crop", "chamber"]

    synthetic_X = pd.DataFrame({
        "storage_days": [10.0, 50.0, 100.0, 150.0],
        "temp_set_c": [2.0, 4.0, 6.0, 8.0],
        "humidity_pct": [80.0, 85.0, 90.0, 95.0],
        "power_cuts_hours": [5.0, 10.0, 20.0, 30.0],
        "bag_weight_kg": [45.0, 50.0, 52.0, 48.0],
        "door_openings_per_day": [10.0, 15.0, 20.0, 25.0],
        "crop": ["potato", "onion", "apple", "potato"],
        "chamber": ["Chamber 1", "Chamber 2", "Chamber 3", "Chamber 1"]
    })
    synthetic_y = pd.Series([4.0, 7.5, 9.0, 12.0])

    pipeline = build_pipeline(Ridge(alpha=1.0), num_cols, cat_cols)
    pipeline.fit(synthetic_X, synthetic_y)

    test_point = pd.DataFrame([{
        "storage_days": 60.0,
        "temp_set_c": 5.0,
        "humidity_pct": 88.0,
        "power_cuts_hours": 15.0,
        "bag_weight_kg": 50.0,
        "door_openings_per_day": 18.0,
        "crop": "onion",
        "chamber": "Chamber 2"
    }])

    pred = pipeline.predict(test_point)
    assert len(pred) == 1
    assert isinstance(float(pred[0]), float)
