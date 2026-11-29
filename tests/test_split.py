"""Unit tests for the time-ordered split in src/split.py (W02, P3).

There is no borrower id in this dataset (0 duplicates found in the audit),
so a group split is impossible; these tests cover the time-ordered split we
use instead and its train/test-overlap gate.
"""
import copy

import pandas as pd
import pytest

from src.split import time_split
from src.utils import load_params


@pytest.fixture
def params():
    p = copy.deepcopy(load_params())
    p["split"]["cutoff_quantile"] = 0.5
    p["split"]["validation_quantile"] = None   # two-way split for the W02 tests
    return p


@pytest.fixture
def df():
    # 10 rows, one per month Jan..Oct 2015 -> median cutoff lands mid-year
    return pd.DataFrame({
        "issue_d": [pd.Timestamp(f"2015-{m}-01").strftime("%b-%Y") for m in range(1, 11)],
    })


def test_split_has_no_overlap(df, params):
    ids, _ = time_split(df, params)
    train_ids = set(ids.loc[ids["split"] == "train", "row_id"])
    test_ids = set(ids.loc[ids["split"] == "test", "row_id"])
    assert train_ids & test_ids == set()
    assert train_ids | test_ids == set(df.index)


def test_train_is_strictly_older_than_test(df, params):
    ids, cutoff_date = time_split(df, params)
    issue_d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    train_dates = issue_d[ids["split"] == "train"]
    test_dates = issue_d[ids["split"] == "test"]
    assert (train_dates <= cutoff_date).all()
    assert (test_dates > cutoff_date).all()
    if len(train_dates) and len(test_dates):
        assert train_dates.max() <= test_dates.min()


def test_cutoff_quantile_controls_split_size(df, params):
    params["split"]["cutoff_quantile"] = 0.8
    ids, _ = time_split(df, params)
    train_share = (ids["split"] == "train").mean()
    assert train_share >= 0.7  # roughly 80%, exact share depends on ties


# --- W04: validation part --------------------------------------------------

def test_validation_sits_between_train_and_test(df, params):
    params["split"]["cutoff_quantile"] = 0.8
    params["split"]["validation_quantile"] = 0.5
    ids, _ = time_split(df, params)
    issue_d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    parts = {name: issue_d[ids["split"] == name] for name in ("train", "validation", "test")}
    assert all(len(v) for v in parts.values())
    assert parts["train"].max() < parts["validation"].min()
    assert parts["validation"].max() < parts["test"].min()


def test_validation_does_not_change_test_rows(df, params):
    params["split"]["cutoff_quantile"] = 0.8
    two_way, _ = time_split(df, params)
    params["split"]["validation_quantile"] = 0.5
    three_way, _ = time_split(df, params)
    assert (two_way["split"] == "test").equals(three_way["split"] == "test")


def test_validation_quantile_must_be_below_cutoff(df, params):
    params["split"]["validation_quantile"] = 0.9
    with pytest.raises(ValueError):
        time_split(df, params)
