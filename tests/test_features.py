"""Unit tests for src/features.py (W02, P5 imputation + P6 single pipeline).

No data download needed — a tiny synthetic DataFrame matching the shape of
the real raw data.
"""
import copy

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.features import build_features, build_preprocessor
from src.utils import load_params


@pytest.fixture
def params():
    return copy.deepcopy(load_params())


@pytest.fixture
def raw_df():
    return pd.DataFrame({
        "loan_amnt": [10000.0, 15000.0, 20000.0, 5000.0],
        "term": [" 36 months", " 60 months", " 36 months", " 60 months"],
        "int_rate": [10.0, 12.5, 15.0, 20.0],
        "installment": [300.0, 400.0, 500.0, 150.0],
        "grade": ["A", "B", "C", "D"],
        "sub_grade": ["A1", "B2", "C3", "D4"],
        "emp_title": ["baker", "nurse", "teacher", None],
        "emp_length": ["10+ years", "2 years", None, "5 years"],
        "home_ownership": ["MORTGAGE", "RENT", "OWN", "OTHER"],
        "annual_inc": [50000.0, -1.0, 70000.0, 40000.0],   # row 1 is invalid (<=0)
        "verification_status": ["Verified", "Source Verified", "Not Verified", "Verified"],
        "issue_d": ["Jan-2015", "Feb-2015", "Mar-2015", "Apr-2015"],
        "loan_status": ["Fully Paid", "Charged Off", "Fully Paid", "Fully Paid"],
        "purpose": ["debt_consolidation", "credit_card", "car", "other"],
        "title": ["Debt", "Card", "Car", None],
        "dti": [15.0, 9999.0, 10.0, 5.0],                  # row 1 is the sentinel value
        "earliest_cr_line": ["Jan-2005", "Feb-2008", "Mar-2010", "Apr-2012"],
        "open_acc": [5.0, 6.0, 7.0, 8.0],
        "pub_rec": [0.0, 1.0, 0.0, 2.0],
        "revol_bal": [1000.0, 2000.0, 0.0, 500.0],
        "revol_util": [30.5, 150.0, 10.0, np.nan],         # row 1 is out of range
        "total_acc": [10.0, 12.0, 15.0, 20.0],
        "initial_list_status": ["f", "w", "f", "w"],
        "application_type": ["INDIVIDUAL", "JOINT", "DIRECT_PAY", "INDIVIDUAL"],
        "mort_acc": [1.0, 2.0, np.nan, 3.0],
        "pub_rec_bankruptcies": [0.0, 1.0, 0.0, np.nan],
        "address": ["123 Main St", "456 Oak Ave", "789 Pine Rd", "321 Elm St"],
    })


def test_forbidden_columns_never_reach_x(raw_df, params):
    X, _ = build_features(raw_df, params)
    forbidden = set(params["features"]["forbidden_cols"])
    assert forbidden.isdisjoint(X.columns)


def test_target_is_binary_and_matches_loan_status(raw_df, params):
    _, y = build_features(raw_df, params)
    assert list(y) == [0, 1, 0, 0]  # Charged Off -> 1, Fully Paid -> 0


def test_invalid_values_are_coerced_to_nan(raw_df, params):
    X, _ = build_features(raw_df, params)
    assert pd.isna(X.loc[1, "annual_inc"])   # was -1.0
    assert pd.isna(X.loc[1, "dti"])          # was 9999.0
    assert pd.isna(X.loc[1, "revol_util"])   # was 150.0


def test_derived_columns_are_present_and_numeric(raw_df, params):
    X, _ = build_features(raw_df, params)
    assert "credit_history_months" in X.columns
    assert "term_months" in X.columns
    assert list(X["term_months"]) == [36.0, 60.0, 36.0, 60.0]


def test_preprocessor_output_has_no_missing_values(raw_df, params):
    X, _ = build_features(raw_df, params)
    Xt = build_preprocessor(params).fit_transform(X)
    dense = Xt.toarray() if sp.issparse(Xt) else Xt
    assert not np.isnan(dense).any()
