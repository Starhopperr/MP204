"""Monitoring, drift detection, retraining, and promotion pipeline.
Author: Mainak Sarkar (Ops Lead) & Riya Yadav (Model Lead)

Implements:
1. Population Stability Index (PSI) calculation across all numeric features.
2. Group MAE slicing per chamber on later.csv.
3. Model v2 retraining on cleaned train.csv + first 70% of later.csv (sorted by date).
4. Validation against the 8% improvement promotion threshold.
5. MLflow v2 registration, '@champion' alias assignment, and holdout predictions.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import yaml
import joblib
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.mp204.utils import load_params
from src.mp204.train import build_pipeline, get_raw_data_sha256
from sklearn.linear_model import Ridge


def calculate_psi(expected: pd.Series, actual: pd.Series, num_bins: int = 10) -> float:
    """Calculate Population Stability Index between reference and target distributions."""
    _, bins = pd.qcut(expected, q=num_bins, retbins=True, duplicates="drop")
    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts = pd.cut(expected, bins=bins).value_counts().sort_index()
    act_counts = pd.cut(actual, bins=bins).value_counts().sort_index()

    exp_pct = exp_counts / len(expected)
    act_pct = act_counts / len(actual)

    eps = 1e-4
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def run_monitoring_and_retraining():
    params = load_params()
    tracking_uri = params["tracking"]["tracking_uri"]
    exp_name = params["tracking"]["experiment_name"]
    reg_model_name = params["tracking"]["registered_model_name"]
    clean_train_path = params["data"]["clean_train_path"]
    raw_later_path = params["data"]["raw_later_path"]
    raw_holdout_path = params["data"]["raw_holdout_path"]
    model_export_path = params["model"]["export_path"]
    predictions_path = params["data"]["predictions_path"]

    num_features = params["features"]["numerical"]
    cat_features = params["features"]["categorical"]
    features = num_features + cat_features
    target = params["features"]["target"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)
    client = MlflowClient()
    v1_run_id = client.get_model_version(reg_model_name, "1").run_id

    # 1. Load data
    train_clean = pd.read_csv(clean_train_path)
    later_df = pd.read_csv(raw_later_path).sort_values("date").reset_index(drop=True)
    holdout_df = pd.read_csv(raw_holdout_path)

    print("=" * 60)
    print("STEP 1: POPULATION STABILITY INDEX (PSI) DRIFT AUDIT")
    print("=" * 60)

    psi_results = {}
    for col in num_features:
        psi_val = round(calculate_psi(train_clean[col], later_df[col], num_bins=10), 4)
        psi_results[col] = psi_val
        print(f"  - PSI({col}): {psi_val}")

    most_drifted = max(psi_results, key=psi_results.get)
    print(f"Most drifted feature: {most_drifted} (PSI = {psi_results[most_drifted]})")

    print("\n" + "=" * 60)
    print("STEP 2: V1 GROUP-BASED SLICING AUDIT ON LATER.CSV")
    print("=" * 60)

    # Load v1 champion from model export
    v1_pipe = joblib.load(model_export_path)
    v1_later_preds = v1_pipe.predict(later_df[features])

    mae_by_group = {}
    for chamber_name in ["Chamber 1", "Chamber 2", "Chamber 3"]:
        mask = later_df["chamber"] == chamber_name
        chamber_mae = round(float(mean_absolute_error(later_df.loc[mask, target], v1_later_preds[mask])), 4)
        mae_by_group[chamber_name] = chamber_mae
        print(f"  - MAE for {chamber_name}: {chamber_mae}")

    worst_group = max(mae_by_group, key=mae_by_group.get)
    print(f"Worst served group: {worst_group} (MAE = {mae_by_group[worst_group]})")

    print("\n" + "=" * 60)
    print("STEP 3 & 4: RETRAIN V2 AND PROMOTION EVALUATION")
    print("=" * 60)

    # 70% train, 30% check split of later.csv
    n_total = len(later_df)
    n_split = int(0.7 * n_total)
    later_70 = later_df.iloc[:n_split].copy()
    later_30 = later_df.iloc[n_split:].copy()
    print(f"later.csv split -> 70% retrain pool: {len(later_70)} rows, 30% check pool: {len(later_30)} rows")

    # Combine clean train and first 70% of later
    train_v2 = pd.concat([train_clean, later_70], ignore_index=True)

    # Train v2
    v2_pipe = build_pipeline(Ridge(alpha=1.0, random_state=42), num_features, cat_features)
    v2_pipe.fit(train_v2[features], train_v2[target])

    # Evaluate on last 30%
    v1_check_preds = v1_pipe.predict(later_30[features])
    v2_check_preds = v2_pipe.predict(later_30[features])

    mae_v1_check = round(float(mean_absolute_error(later_30[target], v1_check_preds)), 4)
    mae_v2_check = round(float(mean_absolute_error(later_30[target], v2_check_preds)), 4)

    rel_improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    promote = rel_improvement >= params["monitoring"]["promotion_threshold_pct"]
    decision = "promote" if promote else "keep"

    print(f"  - v1 MAE on check set (last 30%): {mae_v1_check}")
    print(f"  - v2 MAE on check set (last 30%): {mae_v2_check}")
    print(f"  - Relative improvement: {rel_improvement * 100:.2f}% (Threshold: >= 8.0%)")
    print(f"  - Decision: {decision}")

    # Log v2 to MLflow and register
    raw_sha = get_raw_data_sha256(params["data"]["raw_train_path"])
    with mlflow.start_run(run_name="retrain_v2") as run:
        mlflow.log_param("data_sha256", raw_sha)
        mlflow.log_param("model_type", "Ridge_v2_retrained")
        mlflow.log_param("train_samples", len(train_v2))
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("mae_v2_check", mae_v2_check)
        mlflow.log_metric("mae_improvement_pct", rel_improvement * 100)

        mlflow.sklearn.log_model(
            sk_model=v2_pipe,
            artifact_path="model",
            serialization_format="cloudpickle"
        )
        v2_run_id = run.info.run_id

    # Register v2
    v2_model = mlflow.register_model(f"runs:/{v2_run_id}/model", reg_model_name)
    v2_version = str(v2_model.version)
    print(f"Registered model '{reg_model_name}' Version {v2_version}")

    champion_version = int(v2_version) if promote else 1
    champion_pipe = v2_pipe if promote else v1_pipe

    # Assign alias 'champion' in MLflow
    client.set_registered_model_alias(reg_model_name, "champion", str(champion_version))
    print(f"Assigned '@champion' alias to version {champion_version} of '{reg_model_name}'.")

    # Export champion model
    joblib.dump(champion_pipe, model_export_path)
    print(f"Updated champion model saved to {model_export_path}")

    print("\n" + "=" * 60)
    print("STEP 5: PREDICT HOLDOUT DATASET")
    print("=" * 60)

    holdout_preds = champion_pipe.predict(holdout_df[features])
    predictions_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": holdout_preds
    })

    Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Saved holdout predictions ({len(predictions_df)} rows) to: {predictions_path}")
    print(predictions_df.head())

    # Update findings.yaml
    update_findings_yaml(
        psi_results=psi_results,
        most_drifted=most_drifted,
        mae_by_group=mae_by_group,
        worst_group=worst_group,
        mae_v1_check=mae_v1_check,
        mae_v2_check=mae_v2_check,
        decision=decision,
        champion_version=champion_version,
        v1_run_id=v1_run_id,
    )


def update_findings_yaml(psi_results, most_drifted, mae_by_group, worst_group, mae_v1_check, mae_v2_check, decision, champion_version, v1_run_id):
    findings_content = f"""# MP204 findings --- fill in every value, keep every key.
# The marking tool reads this file. Write null only where the comment says so.
# Use the exact column names and group values from your data files.

group_id: "G016"          # your group id, e.g. "G042"
problem_id: "MP204"

data_issues:
  # For each of the 7 kinds: present: true or false.
  # If present is false, leave the other values as null.
  leaking_column:
    present: true
    column: "spoilage_found_at_unloading"           # the column that must not be used as a feature
  unit_mixup:
    present: true
    column: "power_cuts_hours"           # the column recorded in a different unit
    group_value: "Chamber 3"      # the value of chamber whose rows are affected
    factor: 60           # wrong value = right value x factor
  sentinel_value:
    present: true
    column: "temp_set_c"
    value: -999.0            # the special number typed instead of a blank
    count: 56            # how many rows have it
  duplicate_rows:
    present: false
    count: null            # number of EXTRA copies (rows you would delete)
  stuck_sensor:
    present: true
    column: "door_openings_per_day"
    start_date: "2026-02-25"       # first date with the stuck value, YYYY-MM-DD
    end_date: "2026-03-12"         # last date with the stuck value, YYYY-MM-DD
  target_typos:
    present: false
    count: null            # rows whose target was typed 10 times too big
  spelling_variants:
    present: false
    column: null
    true_levels: null      # how many real categories there are after cleaning

tracking:
  experiment_name: "mp204_cold_storage"
  best_run_id: "{v1_run_id}"        # the MLflow run id of your v1 model
  registered_model_name: "mp204_model"
  champion_version: {champion_version}

monitoring:
  psi:                     # cleaned train.csv vs later.csv, 10 bins
    storage_days: {psi_results['storage_days']}
    temp_set_c: {psi_results['temp_set_c']}
    humidity_pct: {psi_results['humidity_pct']}
    power_cuts_hours: {psi_results['power_cuts_hours']}
    bag_weight_kg: {psi_results['bag_weight_kg']}
    door_openings_per_day: {psi_results['door_openings_per_day']}
  most_drifted_feature: "{most_drifted}"
  mae_by_group:            # v1 on later.csv, per value of chamber
    'Chamber 1': {mae_by_group['Chamber 1']}
    'Chamber 2': {mae_by_group['Chamber 2']}
    'Chamber 3': {mae_by_group['Chamber 3']}
  worst_served_group: "{worst_group}"
  mae_v1_on_check: {mae_v1_check}    # v1 on the last 30% of later.csv (by date)
  mae_v2_on_check: {mae_v2_check}    # v2 on the same rows
  decision: "{decision}"           # promote or keep
"""
    # Write to root findings.yaml
    with open("findings.yaml", "w", encoding="utf-8") as f:
        f.write(findings_content)

    # Write to reports/findings.yaml (handbook section 5)
    Path("reports").mkdir(exist_ok=True)
    with open("reports/findings.yaml", "w", encoding="utf-8") as f:
        f.write(findings_content)

    print("\nUpdated findings.yaml and reports/findings.yaml successfully.")


if __name__ == "__main__":
    run_monitoring_and_retraining()
