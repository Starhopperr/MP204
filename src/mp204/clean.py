"""Data cleaning pipeline for MP204.
Author: Kunsh Kakkar (Data Lead) - S24CSEU1029

Remediates the discovered data quality issues in train.csv:
1. Drops leaking column 'spoilage_found_at_unloading'.
2. Corrects unit mixup in Chamber 3 ('power_cuts_hours' / 60).
3. Replaces sentinel -999.0 in 'temp_set_c' with NaN and imputes with median.
4. Corrects stuck sensor values in 'door_openings_per_day' (from 2026-02-25 to 2026-03-12).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from src.mp204.utils import load_params


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the training dataframe according to audited rules.

    Args:
        df: Raw training dataframe.

    Returns:
        Cleaned dataframe ready for modeling.
    """
    cleaned = df.copy()

    # 1. Drop leaking column if present
    if "spoilage_found_at_unloading" in cleaned.columns:
        cleaned = cleaned.drop(columns=["spoilage_found_at_unloading"])

    # 2. Fix unit mixup in Chamber 3 (recorded in minutes instead of hours)
    if "chamber" in cleaned.columns and "power_cuts_hours" in cleaned.columns:
        ch3_mask = cleaned["chamber"] == "Chamber 3"
        cleaned.loc[ch3_mask, "power_cuts_hours"] = cleaned.loc[ch3_mask, "power_cuts_hours"] / 60.0

    # 3. Replace sentinel value in temp_set_c with NaN and impute median
    if "temp_set_c" in cleaned.columns:
        cleaned.loc[cleaned["temp_set_c"] == -999.0, "temp_set_c"] = np.nan
        temp_median = cleaned["temp_set_c"].median()
        cleaned["temp_set_c"] = cleaned["temp_set_c"].fillna(temp_median)

    # 4. Handle stuck sensor period in door_openings_per_day
    if "door_openings_per_day" in cleaned.columns and "date" in cleaned.columns:
        stuck_mask = (
            (cleaned["date"] >= "2026-02-25") &
            (cleaned["date"] <= "2026-03-12") &
            (cleaned["door_openings_per_day"] == 40)
        )
        door_median = cleaned.loc[~stuck_mask, "door_openings_per_day"].median()
        cleaned.loc[stuck_mask, "door_openings_per_day"] = door_median

    return cleaned


def main():
    params = load_params()
    raw_path = params["data"]["raw_train_path"]
    clean_path = params["data"]["clean_train_path"]

    print(f"Loading raw train data from: {raw_path}")
    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_training_data(raw_df)

    Path(clean_path).parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(clean_path, index=False)
    print(f"Cleaned training data saved to: {clean_path} (Shape: {cleaned_df.shape})")


if __name__ == "__main__":
    main()
