"""
Ingestion stage for Loan Default Prediction Pipeline.
Loads raw dataset, performs basic structural checks, splits into train and test sets cleanly,
and saves outputs without lookahead bias.
"""

import os
import sys
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split


def load_params(params_path="params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_ingest(params_path="params.yaml"):
    params = load_params(params_path)
    raw_path = params["ingest"]["raw_data_path"]
    train_path = params["ingest"]["train_path"]
    test_path = params["ingest"]["test_path"]
    test_size = params["ingest"]["test_size"]
    target_col = params["base"]["target_col"]
    random_state = params["base"]["random_state"]
    stratify = params["ingest"]["stratify"]

    print(f"[INGEST] Reading raw data from: {raw_path}")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data file not found at: {raw_path}")

    df = pd.read_csv(raw_path)
    print(f"[INGEST] Loaded dataset with shape: {df.shape[0]} rows, {df.shape[1]} columns")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset!")

    stratify_target = df[target_col] if stratify else None

    print(f"[INGEST] Performing stratified train/test split ({1 - test_size:.0%} train, {test_size:.0%} test)...")
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target
    )

    os.makedirs(os.path.dirname(train_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(test_path) or ".", exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[INGEST] Train partition saved to: {train_path} ({len(train_df)} rows)")
    print(f"[INGEST] Test partition saved to: {test_path} ({len(test_df)} rows)")
    print(f"[INGEST] Target distribution in Train: {train_df[target_col].value_counts(normalize=True).to_dict()}")
    print(f"[INGEST] Ingestion stage completed successfully.")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    run_ingest(params_file)
