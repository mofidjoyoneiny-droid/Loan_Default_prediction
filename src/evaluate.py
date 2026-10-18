"""
Evaluation stage for Loan Default Prediction Pipeline.
Computes ROC-AUC, PR-AUC, Brier score, Defaulter Recall, and Total Financial Misclassification Cost.
Generates metrics.json artifact.
"""

import os
import sys
import json
import yaml
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, classification_report
)


def load_params(params_path="params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def calculate_financial_cost(y_true, y_pred, cost_fn=5.0, cost_fp=1.0):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    return total_cost, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def run_evaluate(params_path="params.yaml"):
    params = load_params(params_path)
    X_test_path = params["features"]["output_test_fe"]
    y_test_path = params["features"]["output_y_test"]
    threshold = params["train"]["decision_threshold"]
    cost_ratio = params["evaluate"]["cost_ratio_fn_fp"]

    print("[EVALUATE] Loading test data and trained models...")
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()

    baseline_model = joblib.load("models/baseline_logistic_regression.joblib")
    champion_model = joblib.load("models/champion_xgboost.joblib")

    # Predictions
    p_baseline = baseline_model.predict_proba(X_test)[:, 1]
    p_champion = champion_model.predict_proba(X_test)[:, 1]

    # Baseline predictions (at default 0.50 threshold)
    pred_baseline = (p_baseline >= 0.50).astype(int)
    cost_base, cm_base = calculate_financial_cost(y_test, pred_baseline, cost_fn=cost_ratio, cost_fp=1.0)

    # Champion predictions (at cost-optimal threshold theta*)
    pred_champion = (p_champion >= threshold).astype(int)
    cost_champ, cm_champ = calculate_financial_cost(y_test, pred_champion, cost_fn=cost_ratio, cost_fp=1.0)

    cost_reduction_pct = ((cost_base - cost_champ) / cost_base) * 100.0

    metrics = {
        "baseline_logistic_regression": {
            "roc_auc": round(float(roc_auc_score(y_test, p_baseline)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_baseline)), 4),
            "brier_score": round(float(brier_score_loss(y_test, p_baseline)), 4),
            "total_financial_cost": round(float(cost_base), 2),
            "confusion_matrix": cm_base
        },
        "champion_cost_sensitive_xgboost": {
            "roc_auc": round(float(roc_auc_score(y_test, p_champion)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_champion)), 4),
            "brier_score": round(float(brier_score_loss(y_test, p_champion)), 4),
            "decision_threshold": threshold,
            "total_financial_cost": round(float(cost_champ), 2),
            "financial_cost_reduction_pct": round(float(cost_reduction_pct), 2),
            "confusion_matrix": cm_champ
        }
    }

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("=" * 60)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"Baseline (Logistic Regression) AUC: {metrics['baseline_logistic_regression']['roc_auc']}")
    print(f"Champion (Cost-Sensitive XGBoost) AUC: {metrics['champion_cost_sensitive_xgboost']['roc_auc']}")
    print(f"Financial Cost Reduction: {metrics['champion_cost_sensitive_xgboost']['financial_cost_reduction_pct']}%")
    print("=" * 60)
    print("[EVALUATE] Metrics saved to metrics.json successfully!")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    run_evaluate(params_file)
