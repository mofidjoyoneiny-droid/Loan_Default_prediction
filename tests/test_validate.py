"""Unit tests for src/validate.py, including the Pandera contract in
src/schema.py (W02, P2). No data download needed."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.utils import load_params
from src.validate import run_checks


@pytest.fixture
def params():
    p = copy.deepcopy(load_params())
    p["validate"]["min_rows"] = 4  # test data is tiny
    p["validate"]["accepted_contract_failures"] = {}  # strict contract unless a test says otherwise
    return p


@pytest.fixture
def good_df():
    """Small DataFrame that satisfies every rule, including the full data
    contract (types, categories, ranges, row-level consistency)."""
    return pd.DataFrame({
        "loan_amnt": [10000.0, 15000.0, 20000.0, 5000.0],
        "term": [" 36 months", " 60 months", " 36 months", " 60 months"],
        "int_rate": [10.0, 12.5, 15.0, 20.0],
        "installment": [300.0, 400.0, 500.0, 150.0],
        "grade": ["A", "B", "C", "D"],
        "sub_grade": ["A1", "B2", "C3", "D4"],
        "emp_title": ["baker", "nurse", "teacher", "cook"],
        "emp_length": ["10+ years", "2 years", "< 1 year", "5 years"],
        "home_ownership": ["MORTGAGE", "RENT", "OWN", "OTHER"],
        "annual_inc": [50000.0, 60000.0, 70000.0, 40000.0],
        "verification_status": ["Verified", "Source Verified", "Not Verified", "Verified"],
        "issue_d": ["Jan-2015", "Feb-2015", "Mar-2015", "Apr-2015"],
        "loan_status": ["Fully Paid", "Charged Off", "Fully Paid", "Fully Paid"],
        "purpose": ["debt_consolidation", "credit_card", "car", "other"],
        "title": ["Debt", "Card", "Car", "Cook"],
        "dti": [15.0, 20.0, 10.0, 5.0],
        "earliest_cr_line": ["Jan-2005", "Feb-2008", "Mar-2010", "Apr-2012"],
        "open_acc": [5.0, 6.0, 7.0, 8.0],
        "pub_rec": [0.0, 1.0, 0.0, 2.0],
        "revol_bal": [1000.0, 2000.0, 0.0, 500.0],
        "revol_util": [30.5, 45.0, 10.0, 5.0],
        "total_acc": [10.0, 12.0, 15.0, 20.0],
        "initial_list_status": ["f", "w", "f", "w"],
        "application_type": ["INDIVIDUAL", "JOINT", "DIRECT_PAY", "INDIVIDUAL"],
        "mort_acc": [1.0, 2.0, 0.0, 3.0],
        "pub_rec_bankruptcies": [0.0, 1.0, 0.0, 0.0],
        "address": ["123 Main St", "456 Oak Ave", "789 Pine Rd", "321 Elm St"],
    })


def _failed(results):
    return {r["rule"] for r in results if not r["passed"]}


def test_good_data_passes(good_df, params):
    assert _failed(run_checks(good_df, params)) == set()


def test_missing_column_fails(good_df, params):
    assert "expected_columns" in _failed(run_checks(good_df.drop(columns="dti"), params))


def test_unknown_target_value_fails(good_df, params):
    good_df.loc[0, "loan_status"] = "Current"
    assert "target_values" in _failed(run_checks(good_df, params))


def test_duplicates_fail(good_df, params):
    df = pd.concat([good_df, good_df.iloc[[0]]], ignore_index=True)
    assert "no_duplicates" in _failed(run_checks(df, params))


def test_too_many_missing_fails(good_df, params):
    good_df["mort_acc"] = [np.nan, np.nan, 1.0, 2.0]  # 50% missing
    assert "max_missing_ratio" in _failed(run_checks(good_df, params))


def test_contract_catches_negative_income(good_df, params):
    good_df.loc[0, "annual_inc"] = -100.0
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_contract_catches_dti_sentinel(good_df, params):
    good_df.loc[0, "dti"] = 9999.0
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_contract_catches_bad_category(good_df, params):
    good_df.loc[0, "grade"] = "Z"
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_contract_catches_grade_sub_grade_mismatch(good_df, params):
    good_df.loc[0, "sub_grade"] = "B1"  # grade is "A" -> must start with A
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_contract_catches_credit_line_after_issue(good_df, params):
    good_df.loc[0, "earliest_cr_line"] = "Jan-2020"  # after issue_d (Jan-2015)
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_installment_mismatch_is_informational_only(good_df, params):
    """A mismatch is reported but never fails the batch (specs/W02.md
    decisions log): installment is the servicer's real figure."""
    good_df.loc[0, "installment"] = 9999.0
    results = run_checks(good_df, params)
    assert "installment_consistency" not in _failed(results)
    rule = next(r for r in results if r["rule"] == "installment_consistency")
    assert rule["details"]["mismatched_rows"] >= 1


# --- W04: accepted known contract failures ---------------------------------

def test_accepted_contract_failure_does_not_fail(good_df, params):
    good_df.loc[0, "dti"] = 9999.0
    params["validate"]["accepted_contract_failures"] = {"dti / in_range(0, 100)": 8}
    results = run_checks(good_df, params)
    assert "data_contract" not in _failed(results)
    contract = next(r for r in results if r["rule"] == "data_contract")
    assert contract["details"]["accepted"] == {"dti / in_range(0, 100)": 1}


def test_more_rows_than_accepted_fails(good_df, params):
    good_df.loc[[0, 1], "dti"] = 9999.0
    params["validate"]["accepted_contract_failures"] = {"dti / in_range(0, 100)": 1}
    assert "data_contract" in _failed(run_checks(good_df, params))


def test_new_kind_of_failure_still_fails(good_df, params):
    good_df.loc[0, "annual_inc"] = -100.0
    params["validate"]["accepted_contract_failures"] = {"dti / in_range(0, 100)": 8}
    assert "data_contract" in _failed(run_checks(good_df, params))
