"""Model training and MLflow tracking pipeline.
Author: Riya Yadav (Model Lead) - S24CSEU1558

Tracks experiments to SQLite database (sqlite:///mlflow.db), logs:
- 'data_sha256': SHA-256 of original raw train.csv
- metrics containing 'mae' (e.g., mae_cv, mae_train)
- registers best model as version 1 of registered model name
- saves serialized champion pipeline to models/model.joblib
"""

import hashlib
import os
from pathlib import Path
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp204.utils import load_params


def get_raw_data_sha256(path: str = "data/raw/train.csv") -> str:
    """Compute SHA-256 hash of the original raw train dataset."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_pipeline(model, num_features, cat_features) -> Pipeline:
    """Build preprocessor and regressor pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_features,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_features,
            ),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])


def train_models():
    """Execute training runs with MLflow tracking and register v1."""
    params = load_params()
    tracking_uri = params["tracking"]["tracking_uri"]
    exp_name = params["tracking"]["experiment_name"]
    reg_model_name = params["tracking"]["registered_model_name"]
    raw_train_path = params["data"]["raw_train_path"]
    clean_train_path = params["data"]["clean_train_path"]
    model_export_path = params["model"]["export_path"]

    raw_sha = get_raw_data_sha256(raw_train_path)
    print(f"Original train.csv SHA-256: {raw_sha}")

    # Set MLflow SQLite tracking URI
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)

    # Load cleaned data
    train_df = pd.read_csv(clean_train_path)
    num_features = params["features"]["numerical"]
    cat_features = params["features"]["categorical"]
    features = num_features + cat_features
    target = params["features"]["target"]

    X = train_df[features]
    y = train_df[target]

    # Candidate model configurations
    candidates = [
        ("ridge_alpha_0_1", Ridge(alpha=0.1, random_state=42), {"model_type": "Ridge", "alpha": 0.1}),
        ("ridge_alpha_1_0", Ridge(alpha=1.0, random_state=42), {"model_type": "Ridge", "alpha": 1.0}),
        ("ridge_alpha_10_0", Ridge(alpha=10.0, random_state=42), {"model_type": "Ridge", "alpha": 10.0}),
        ("gradient_boosting", GradientBoostingRegressor(n_estimators=100, random_state=42), {"model_type": "GradientBoosting", "n_estimators": 100}),
    ]

    best_run_id = None
    best_mae = float("inf")
    best_pipe = None

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for run_name, regressor, param_dict in candidates:
        with mlflow.start_run(run_name=run_name) as run:
            pipe = build_pipeline(regressor, num_features, cat_features)

            # Compute cross-validation MAE
            scores = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error")
            cv_mae = float(np.mean(scores))

            # Train on full cleaned dataset
            pipe.fit(X, y)
            train_preds = pipe.predict(X)
            train_mae = float(mean_absolute_error(y, train_preds))

            # Log parameters (MUST include data_sha256)
            mlflow.log_param("data_sha256", raw_sha)
            for k, v in param_dict.items():
                mlflow.log_param(k, v)

            # Log metrics (MUST contain 'mae')
            mlflow.log_metric("mae_cv", cv_mae)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("mae_eval", cv_mae)

            # Log model with cloudpickle serialization
            mlflow.sklearn.log_model(
                sk_model=pipe,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            print(f"Run {run_name} (ID: {run.info.run_id}): CV MAE = {cv_mae:.4f}, Train MAE = {train_mae:.4f}")

            if cv_mae < best_mae:
                best_mae = cv_mae
                best_run_id = run.info.run_id
                best_pipe = pipe

    print(f"\nBest run ID: {best_run_id} with CV MAE: {best_mae:.4f}")

    # Register best model as version 1
    model_uri = f"runs:/{best_run_id}/model"
    reg_model = mlflow.register_model(model_uri, reg_model_name)
    print(f"Registered model '{reg_model_name}' Version {reg_model.version}")

    # Assign alias 'champion' to version 1
    client = MlflowClient()
    client.set_registered_model_alias(reg_model_name, "champion", str(reg_model.version))
    print(f"Assigned '@champion' alias to version {reg_model.version} of '{reg_model_name}'.")

    # Export model to models/model.joblib
    Path(model_export_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_export_path)
    print(f"Exported model to {model_export_path}")

    return best_run_id, reg_model.version


if __name__ == "__main__":
    train_models()
