"""Data cleaning and quality tests.
Author: Kunsh Kakkar (Data Lead) - S24CSEU1029
"""

import pandas as pd
import numpy as np
from src.mp204.clean import clean_training_data


def test_clean_training_data_synthetic():
    """Verify data cleaning on synthetic data without depending on disk CSVs."""
    synthetic_df = pd.DataFrame({
        "record_id": ["R001", "R002", "R003"],
        "date": ["2026-03-01", "2026-03-02", "2026-03-03"],
        "storage_days": [50.0, 60.0, 70.0],
        "temp_set_c": [-999.0, 4.0, 6.0],  # Has sentinel -999.0
        "humidity_pct": [80.0, 85.0, 90.0],
        "power_cuts_hours": [30.0, 1800.0, 20.0],  # Row 2 in Chamber 3 has minutes
        "bag_weight_kg": [50.0, 52.0, 48.0],
        "door_openings_per_day": [40.0, 15.0, 20.0],
        "crop": ["potato", "onion", "apple"],
        "chamber": ["Chamber 1", "Chamber 3", "Chamber 2"],
        "spoilage_found_at_unloading": [5.2, 8.1, 4.3],  # Leaking column
        "spoilage_pct": [5.1, 8.0, 4.2]
    })

    cleaned = clean_training_data(synthetic_df)

    # 1. Leaking column must be removed
    assert "spoilage_found_at_unloading" not in cleaned.columns

    # 2. Sentinel in temp_set_c must be replaced and imputed
    assert -999.0 not in cleaned["temp_set_c"].values
    assert not cleaned["temp_set_c"].isnull().any()

    # 3. Unit mixup: Chamber 3 power_cuts_hours (1800.0) must be divided by 60 -> 30.0
    ch3_row = cleaned[cleaned["chamber"] == "Chamber 3"].iloc[0]
    assert ch3_row["power_cuts_hours"] == 30.0
