"""
Validation stage for Loan Default Prediction Pipeline.
Performs data integrity, schema assertions, and missingness audits on the training split.
"""

import os
import sys
import yaml
import pandas as pd


def load_params(params_path="params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_validate(params_path="params.yaml"):
    params = load_params(params_path)
    train_path = params["ingest"]["train_path"]
    target_col = params["base"]["target_col"]
    expected_rows_min = params["validate"]["expected_rows_min"]
    expected_cols = params["validate"]["expected_cols"]
    target_values = set(params["validate"]["target_values"])

    print(f"[VALIDATE] Validating dataset at: {train_path}")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train data file not found: {train_path}")

    df = pd.read_csv(train_path)

    # 1. Shape assertions
    n_rows, n_cols = df.shape
    print(f"[VALIDATE] Training split shape: {n_rows} rows x {n_cols} columns")
    assert n_cols == expected_cols, f"Column count mismatch! Expected {expected_cols}, got {n_cols}"
    assert n_rows >= expected_rows_min * 0.7, f"Row count {n_rows} lower than expected minimum!"

    # 2. Target integrity
    assert target_col in df.columns, f"Target column '{target_col}' missing from train data!"
    actual_targets = set(df[target_col].dropna().unique())
    assert actual_targets.issubset(target_values), f"Unexpected target values: {actual_targets}"
    assert df[target_col].isna().sum() == 0, "Target column contains missing values!"

    # 3. Missing values audit
    missing_counts = df.isna().sum()
    cols_with_missing = missing_counts[missing_counts > 0]
    print(f"[VALIDATE] Columns with missing values ({len(cols_with_missing)} total):")
    for col, count in cols_with_missing.items():
        pct = (count / n_rows) * 100
        print(f"   - {col}: {count:,} ({pct:.2f}%)")

    # 4. Critical financial feature assertions
    assert (df["loan_amount"] > 0).all(), "loan_amount contains non-positive values!"
    assert (df["Credit_Score"].between(300, 900)).all(), "Credit_Score values outside standard 300-900 range!"

    print("[VALIDATE] All schema validation and integrity assertions PASSED!")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    run_validate(params_file)
