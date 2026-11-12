"""Unit tests for the rules in src/validate.py (no data download needed)."""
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
    return p


@pytest.fixture
def good_df(params):
    """Small clean DataFrame that passes every rule."""
    n = 4
    df = pd.DataFrame({c: ["x"] * n for c in params["validate"]["expected_columns"]})
    for c in params["validate"]["non_negative_cols"]:
        df[c] = np.arange(1, n + 1, dtype=float)
    df["int_rate"] = [10.0, 12.5, 15.0, 20.0]
    df["term"] = [" 36 months", " 60 months", " 36 months", " 60 months"]
    df["grade"] = ["A", "B", "C", "D"]
    df["loan_status"] = ["Fully Paid", "Charged Off", "Fully Paid", "Fully Paid"]
    return df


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


def test_negative_value_fails(good_df, params):
    good_df.loc[0, "annual_inc"] = -100
    assert "non_negative" in _failed(run_checks(good_df, params))


def test_out_of_range_fails(good_df, params):
    good_df.loc[0, "int_rate"] = 150
    assert "value_ranges" in _failed(run_checks(good_df, params))


def test_too_many_missing_fails(good_df, params):
    good_df.loc[:1, "mort_acc"] = np.nan  # 50% missing
    assert "max_missing_ratio" in _failed(run_checks(good_df, params))


def test_bad_category_fails(good_df, params):
    good_df.loc[0, "grade"] = "Z"
    assert "allowed_values" in _failed(run_checks(good_df, params))
