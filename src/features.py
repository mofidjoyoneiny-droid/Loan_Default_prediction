"""
Feature Engineering stage for Loan Default Prediction Pipeline.
Implements principled missingness indicators, domain financial interaction ratios,
ordinal mapping, log transformations, and strict leakage-free preprocessing.
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd


def load_params(params_path="params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LoanFeaturePipeline:
    def __init__(self, params):
        self.params = params
        self.drop_cols = params["features"]["drop_cols"]
        self.missing_ind_cols = params["features"]["missing_indicator_cols"]
        self.log_cols = params["features"]["log_transform_cols"]
        self.outlier_cap = params["features"]["outlier_cap_percentile"]
        self.target_col = params["base"]["target_col"]
        
        # Artifacts fitted on Train ONLY (zero-leakage guarantee)
        self.numeric_medians = {}
        self.numeric_caps = {}
        self.cat_modes = {}
        self.one_hot_columns = []
        self.final_medians = {}

    def fit(self, df_train):
        print("[FEATURE-ENG] Fitting pipeline exclusively on training partition...")
        df = df_train.copy()
        
        # 1. Learn median and capping thresholds on numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_col in numeric_cols:
            numeric_cols.remove(self.target_col)
        for col in self.drop_cols:
            if col in numeric_cols:
                numeric_cols.remove(col)

        for col in numeric_cols:
            self.numeric_medians[col] = df[col].median()
            if self.outlier_cap:
                self.numeric_caps[col] = df[col].quantile(self.outlier_cap)

        # 2. Learn modes for categorical columns
        cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        for col in cat_cols:
            self.cat_modes[col] = df[col].mode()[0] if not df[col].mode().empty else "Missing"

        # Fit temporary transform to learn final dummy columns and final medians
        temp_transformed = self._engineer_features(df, is_train=True)
        self.one_hot_columns = temp_transformed.columns.tolist()
        self.final_medians = temp_transformed.median().to_dict()
        print(f"[FEATURE-ENG] Learned schema with {len(self.one_hot_columns)} engineered features.")
        return self

    def transform(self, df_input, is_train=False):
        df = df_input.copy()
        return self._engineer_features(df, is_train=is_train)

    def _engineer_features(self, df, is_train=False):
        # A. Create Structural Missingness Indicator Flags
        for col in self.missing_ind_cols:
            if col in df.columns:
                df[f"{col}_is_missing"] = df[col].isna().astype(int)

        # B. Impute values using Train-learned stats
        for col, median_val in self.numeric_medians.items():
            if col in df.columns:
                df[col] = df[col].fillna(median_val)
                # Apply clipping
                if col in self.numeric_caps:
                    df[col] = df[col].clip(upper=self.numeric_caps[col])

        for col, mode_val in self.cat_modes.items():
            if col in df.columns:
                df[col] = df[col].fillna("Missing")

        # C. Domain Financial Ratios & Interaction Features
        # 1. Calculated LTV and spread
        calculated_ltv = (df["loan_amount"] / (df["property_value"] + 1e-5)) * 100
        df["ltv_discrepancy"] = df["LTV"] - calculated_ltv

        # 2. Monthly installment burden
        term_months = df["term"].replace(0, 360)
        est_monthly_installment = df["loan_amount"] / term_months
        monthly_income = (df["income"] / 12.0) + 1e-5
        df["installment_to_income"] = est_monthly_installment / monthly_income

        # 3. Interest rate spread ratio (if available at t0)
        if "Interest_rate_spread" in df.columns and "rate_of_interest" in df.columns:
            df["spread_ratio"] = df["Interest_rate_spread"] / (df["rate_of_interest"] + 1e-5)

        # 4. Combined high risk financial flag (LTV > 80% & DTI > 40%)
        df["high_leverage_flag"] = ((df["LTV"] > 80) & (df["dtir1"] > 40)).astype(int)

        # 5. Upfront charges ratio (if available at t0)
        if "Upfront_charges" in df.columns:
            df["upfront_charges_ratio"] = df["Upfront_charges"] / (df["loan_amount"] + 1e-5)

        # 6. Credit score tier categorization
        df["credit_score_tier"] = pd.cut(
            df["Credit_Score"],
            bins=[0, 580, 670, 740, 900],
            labels=["Poor", "Fair", "Good", "Excellent"]
        ).astype(str)

        # D. Ordinal Encodings
        age_map = {
            "<25": 0, "25-34": 1, "35-44": 2, "45-54": 3,
            "55-64": 4, "65-74": 5, ">74": 6, "Missing": 2
        }
        if "age" in df.columns:
            df["age_ordinal"] = df["age"].map(age_map).fillna(2).astype(int)

        units_map = {"1U": 1, "2U": 2, "3U": 3, "4U": 4, "Missing": 1}
        if "total_units" in df.columns:
            df["units_ordinal"] = df["total_units"].map(units_map).fillna(1).astype(int)

        # E. Log Transformations for heavily skewed positive monetary variables
        for col in self.log_cols:
            if col in df.columns:
                df[f"log_{col}"] = np.log1p(np.maximum(df[col], 0))

        # F. Drop raw metadata & constant columns
        cols_to_drop = [c for c in self.drop_cols if c in df.columns]
        if self.target_col in df.columns:
            cols_to_drop.append(self.target_col)
        # Drop raw age and total_units since we mapped them ordinally
        for raw_ord in ["age", "total_units"]:
            if raw_ord in df.columns:
                cols_to_drop.append(raw_ord)
                
        df_clean = df.drop(columns=cols_to_drop, errors="ignore")

        # G. One-Hot Encoding for remaining nominal categories
        cat_nominal = df_clean.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        df_encoded = pd.get_dummies(df_clean, columns=cat_nominal, drop_first=True)

        # Align columns
        if is_train and not self.one_hot_columns:
            df_out = df_encoded
        else:
            df_out = df_encoded.reindex(columns=self.one_hot_columns, fill_value=0)

        # Fill any remaining NaNs in newly engineered ratios using train medians
        if self.final_medians:
            df_out = df_out.fillna(self.final_medians)
        df_out = df_out.fillna(0)
        return df_out


def run_features(params_path="params.yaml"):
    params = load_params(params_path)
    train_path = params["features"]["train_input_path"]
    test_path = params["features"]["test_input_path"]
    out_X_train = params["features"]["output_train_fe"]
    out_X_test = params["features"]["output_test_fe"]
    out_y_train = params["features"]["output_y_train"]
    out_y_test = params["features"]["output_y_test"]
    target_col = params["base"]["target_col"]

    print(f"[FEATURE-ENG] Loading raw split files...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    y_train = df_train[target_col].copy()
    y_test = df_test[target_col].copy()

    pipeline = LoanFeaturePipeline(params)
    pipeline.fit(df_train)

    print("[FEATURE-ENG] Transforming training split...")
    X_train_fe = pipeline.transform(df_train, is_train=True)
    
    print("[FEATURE-ENG] Transforming test split with zero lookahead leakage...")
    X_test_fe = pipeline.transform(df_test, is_train=False)

    print(f"[FEATURE-ENG] Engineered Matrix Shapes: Train {X_train_fe.shape}, Test {X_test_fe.shape}")
    
    # Save processed datasets
    os.makedirs(os.path.dirname(out_X_train) or ".", exist_ok=True)
    X_train_fe.to_csv(out_X_train, index=False)
    X_test_fe.to_csv(out_X_test, index=False)
    y_train.to_csv(out_y_train, index=False)
    y_test.to_csv(out_y_test, index=False)

    print(f"[FEATURE-ENG] Engineered features saved:")
    print(f"   - X_train: {out_X_train}")
    print(f"   - X_test:  {out_X_test}")
    print(f"   - y_train: {out_y_train}")
    print(f"   - y_test:  {out_y_test}")
    print("[FEATURE-ENG] Pipeline execution completed successfully!")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    run_features(params_file)
