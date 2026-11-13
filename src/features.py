"""features.py — compute the inputs x using only data available up to t0.

t0 = the moment the loan is issued (issue_d). Any information created after t0
is data leakage and gives misleadingly good offline scores.

Two separate steps, matching the lecture's P5 / P6 split:

- ``build_features`` (pandas): derive a few columns from raw fields, coerce
  the contract-flagged invalid values to NaN, and select x by an ALLOW-list
  (not a drop-list) — the safest way to guarantee a forbidden column such as
  ``address`` (target leak, see DATASHEET.md) can never reach the model.
- ``build_preprocessor`` (sklearn): one ``ColumnTransformer`` that imputes,
  encodes and scales. It is fit once, inside the single training
  ``Pipeline`` built in ``src.train`` (W02, P6 — "one pipeline object for
  training and serving", lecture slide 29), and the same fitted object is
  used at serving time. No feature store: one model, batch predictions,
  does not need one (lecture slide 31).

Run from the project root:
    python -X utf8 -m src.features
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.ingest import load_raw
from src.utils import ROOT, load_params

EMP_LENGTH_YEARS = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}

# Columns with zero missing values and no transform beyond scaling.
PASSTHROUGH_NUMERIC_COLS = [
    "loan_amnt", "int_rate", "installment", "open_acc", "pub_rec",
    "total_acc", "credit_history_months", "term_months",
]


def _derive_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add columns computed from raw fields. All are known at t0 = issue_d."""
    df = df.copy()
    issue_d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    earliest = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
    df["credit_history_months"] = (
        (issue_d.dt.year - earliest.dt.year) * 12 + (issue_d.dt.month - earliest.dt.month)
    ).astype(float)
    df["term_months"] = df["term"].str.strip().str.extract(r"(\d+)")[0].astype(float)
    df["emp_length_years"] = df["emp_length"].map(EMP_LENGTH_YEARS)
    return df


def _coerce_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the contract-flagged invalid values (src/schema.py) into NaN, so
    the P5 imputer treats them as missing instead of training on them as-is.
    """
    df = df.copy()
    df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = np.nan
    df.loc[(df["revol_util"] < 0) | (df["revol_util"] > 100), "revol_util"] = np.nan
    df.loc[df["annual_inc"] <= 0, "annual_inc"] = np.nan
    return df


def build_features(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) ready for the preprocessing Pipeline. X only ever
    contains the allow-listed columns below — address, loan_status,
    emp_title, title and issue_d structurally cannot reach it."""
    cfg = params["features"]
    base = params["base"]

    df = _derive_columns(df)
    df = _coerce_invalid(df)

    allow_cols = (
        PASSTHROUGH_NUMERIC_COLS
        + cfg["median_cols"]
        + cfg["median_indicator_cols"]
        + cfg["log1p_cols"]
        + cfg["onehot_cols"]
    )
    forbidden_in_x = set(allow_cols) & set(cfg["forbidden_cols"])
    assert not forbidden_in_x, f"forbidden columns leaked into the allow-list: {forbidden_in_x}"

    X = df[allow_cols].copy()
    y = (df[base["target_col"]] == base["positive_class"]).astype(int)
    return X, y


def build_preprocessor(params: dict) -> ColumnTransformer:
    """The single transformer used for both training and serving (P6)."""
    cfg = params["features"]

    median_pipe = SimpleImputer(strategy="median", add_indicator=False)
    median_indicator_pipe = SimpleImputer(strategy="median", add_indicator=True)
    log1p_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    passthrough_pipe = StandardScaler()
    onehot_pipe = OneHotEncoder(handle_unknown="ignore")

    return ColumnTransformer([
        ("passthrough", passthrough_pipe, PASSTHROUGH_NUMERIC_COLS),
        ("median", Pipeline([("impute", median_pipe), ("scale", StandardScaler())]), cfg["median_cols"]),
        ("median_indicator", Pipeline([("impute", median_indicator_pipe), ("scale", StandardScaler())]),
         cfg["median_indicator_cols"]),
        ("log1p", log1p_pipe, cfg["log1p_cols"]),
        ("onehot", onehot_pipe, cfg["onehot_cols"]),
    ])


def main() -> None:
    params = load_params()
    df = load_raw(params)
    X, y = build_features(df, params)

    out_dir = ROOT / params["features"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    X.to_csv(out_dir / "X.csv", index=False)
    y.to_frame("y").to_csv(out_dir / "y.csv", index=False)
    print(f"x shape {X.shape}, y mean {y.mean():.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
