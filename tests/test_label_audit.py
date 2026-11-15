"""Smoke test for src/label_audit.py after the W03 contamination fix
(the preprocessor must be refit inside each CV fold, not on the whole
dataset beforehand — see specs/W03.md)."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.label_audit import audit_labels
from src.utils import load_params


@pytest.fixture
def params():
    p = copy.deepcopy(load_params())
    p["label_audit"]["cv_folds"] = 3  # small synthetic data
    return p


@pytest.fixture
def synthetic_df():
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame({
        "loan_amnt": rng.uniform(1000, 20000, n), "term": [" 36 months"] * n,
        "int_rate": rng.uniform(5, 25, n), "installment": rng.uniform(50, 500, n),
        "grade": rng.choice(list("ABCDEFG"), n),
        "sub_grade": [g + str(rng.integers(1, 6)) for g in rng.choice(list("ABCDEFG"), n)],
        "emp_title": ["x"] * n, "emp_length": rng.choice(["10+ years", "2 years", "< 1 year"], n),
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], n),
        "annual_inc": rng.uniform(20000, 100000, n),
        "verification_status": rng.choice(["Verified", "Not Verified"], n),
        "issue_d": rng.choice(["Jan-2015", "Feb-2015"], n),
        "loan_status": rng.choice(["Fully Paid", "Charged Off"], n, p=[0.7, 0.3]),
        "purpose": rng.choice(["debt_consolidation", "credit_card"], n), "title": ["x"] * n,
        "dti": rng.uniform(0, 40, n), "earliest_cr_line": rng.choice(["Jan-2005", "Feb-2008"], n),
        "open_acc": rng.integers(1, 20, n).astype(float), "pub_rec": np.zeros(n),
        "revol_bal": rng.uniform(0, 20000, n), "revol_util": rng.uniform(0, 90, n),
        "total_acc": rng.integers(2, 30, n).astype(float),
        "initial_list_status": rng.choice(["f", "w"], n), "application_type": ["INDIVIDUAL"] * n,
        "mort_acc": rng.integers(0, 3, n).astype(float), "pub_rec_bankruptcies": np.zeros(n),
        "address": ["1 Main St"] * n,
    })


def test_audit_labels_runs_end_to_end(synthetic_df, params):
    flagged, pred_probs = audit_labels(synthetic_df, params)
    assert pred_probs.shape == (len(synthetic_df), 2)
    assert 0 <= len(flagged) <= len(synthetic_df)
    # out-of-sample probabilities must be valid probabilities
    assert (pred_probs >= 0).all() and (pred_probs <= 1).all()
    assert np.allclose(pred_probs.sum(axis=1), 1.0)
