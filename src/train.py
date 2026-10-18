"""
Training stage for Loan Default Prediction Pipeline.
Trains a baseline Logistic Regression model and a champion Cost-Sensitive XGBoost model.
Saves trained models to models/ directory.
"""

import os
import sys
import yaml
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb


def load_params(params_path="params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_train(params_path="params.yaml"):
    params = load_params(params_path)
    X_train_path = params["features"]["output_train_fe"]
    y_train_path = params["features"]["output_y_train"]
    random_state = params["base"]["random_state"]
    scale_pos_weight = params["train"]["scale_pos_weight"]
    n_estimators = params["train"]["n_estimators"]
    learning_rate = params["train"]["learning_rate"]
    max_depth = params["train"]["max_depth"]
    subsample = params["train"]["subsample"]
    colsample_bytree = params["train"]["colsample_bytree"]

    print("[TRAIN] Loading engineered training features...")
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()

    print(f"[TRAIN] Training dataset shape: {X_train.shape}")
    os.makedirs("models", exist_ok=True)

    # 1. Train Baseline Model: Logistic Regression with balanced weights
    print("[TRAIN] Training Baseline 1: Logistic Regression...")
    baseline_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state
    )
    baseline_model.fit(X_train, y_train)
    joblib.dump(baseline_model, "models/baseline_logistic_regression.joblib")
    print("[TRAIN] Baseline model saved to models/baseline_logistic_regression.joblib")

    # 2. Train Champion Model: Cost-Sensitive XGBoost
    print(f"[TRAIN] Training Champion Model: Cost-Sensitive XGBoost (scale_pos_weight={scale_pos_weight})...")
    champion_model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        eval_metric="auc",
        tree_method="hist"
    )
    champion_model.fit(X_train, y_train)
    joblib.dump(champion_model, "models/champion_xgboost.joblib")
    print("[TRAIN] Champion XGBoost model saved to models/champion_xgboost.joblib")
    print("[TRAIN] Model training stage completed successfully!")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    run_train(params_file)
