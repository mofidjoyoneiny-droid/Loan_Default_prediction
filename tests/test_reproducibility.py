"""Unit tests for the W04 reproducibility modules: seed, tolerance, run_id,
gate, and the bitwise-repeatable training in src/train.py. Synthetic data
only, no download."""
import copy
import random

import numpy as np
import pandas as pd
import pytest

from src.gate import decide
from src.run_id import build_run_id
from src.seed import check_pythonhashseed, set_global_seed
from src.tolerance import compare, summarize, within_tolerance
from src.train import model_fingerprint, split_rows, train
from src.features import build_features
from src.utils import dict_hash, load_params


@pytest.fixture
def params():
    p = copy.deepcopy(load_params())
    p["split"]["cutoff_quantile"] = 0.8
    p["split"]["validation_quantile"] = 0.6
    return p


@pytest.fixture
def loans():
    """300 synthetic loans over 24 months, both classes in every period."""
    rng = np.random.default_rng(0)
    n = 300
    months = pd.date_range("2014-01-01", periods=24, freq="MS")
    grades = np.array(list("ABCDEFG"))
    g = rng.integers(0, 7, n)
    return pd.DataFrame({
        "loan_amnt": rng.uniform(1000, 35000, n).round(-2),
        "term": rng.choice([" 36 months", " 60 months"], n),
        "int_rate": 6 + 3 * g + rng.uniform(0, 2, n),
        "installment": rng.uniform(50, 1200, n),
        "grade": grades[g],
        "sub_grade": [f"{grades[i]}{rng.integers(1, 6)}" for i in g],
        "emp_title": "x",
        "emp_length": rng.choice(["< 1 year", "2 years", "5 years", "10+ years", None], n),
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], n),
        "annual_inc": rng.uniform(20000, 150000, n),
        "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
        "issue_d": [m.strftime("%b-%Y") for m in months[rng.integers(0, 24, n)]],
        "loan_status": np.where(rng.uniform(size=n) < 0.1 + 0.1 * g, "Charged Off", "Fully Paid"),
        "purpose": rng.choice(["debt_consolidation", "credit_card", "car"], n),
        "title": "x",
        "dti": rng.uniform(0, 40, n),
        "earliest_cr_line": rng.choice(["Jan-2000", "Jun-2005", "Mar-2010"], n),
        "open_acc": rng.integers(1, 30, n).astype(float),
        "pub_rec": rng.integers(0, 3, n).astype(float),
        "revol_bal": rng.uniform(0, 50000, n),
        "revol_util": rng.uniform(0, 100, n),
        "total_acc": rng.integers(5, 60, n).astype(float),
        "initial_list_status": rng.choice(["f", "w"], n),
        "application_type": "INDIVIDUAL",
        "mort_acc": np.where(rng.uniform(size=n) < 0.1, np.nan, rng.integers(0, 5, n)),
        "pub_rec_bankruptcies": rng.integers(0, 2, n).astype(float),
        "address": "x",
    })


# --- seed ---------------------------------------------------------------

def test_set_global_seed_makes_python_and_numpy_repeatable():
    set_global_seed(7)
    a = (random.random(), np.random.rand())
    set_global_seed(7)
    assert (random.random(), np.random.rand()) == a


def test_check_pythonhashseed_warns_when_missing(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    with pytest.warns(UserWarning):
        assert check_pythonhashseed(42) is False
    monkeypatch.setenv("PYTHONHASHSEED", "42")
    assert check_pythonhashseed(42) is True


# --- tolerance ----------------------------------------------------------

def test_summarize_uses_sample_std():
    s = summarize([0.58, 0.60, 0.62])
    assert s["mean"] == pytest.approx(0.60)
    assert s["std"] == pytest.approx(0.02)   # ddof=1
    assert s["n"] == 3


def test_lecture_worked_example_is_within_tolerance():
    # W04 slide 23: 0.61 vs mean 0.596 with seed spread 0.034 -> not evidence
    assert within_tolerance(0.61, 0.596, 0.034)
    assert compare(0.61, 0.596, 0.034) == "equivalent"
    assert compare(0.70, 0.596, 0.034) == "better"
    assert compare(0.50, 0.596, 0.034) == "worse"


# --- run id -------------------------------------------------------------

def test_run_id_changes_with_params(params):
    a = build_run_id(params)
    params["train"]["max_iter"] = 999
    b = build_run_id(params)
    assert a["run_id"] != b["run_id"]
    assert a["parts"]["code"] == b["parts"]["code"]


def test_dict_hash_is_stable_and_order_independent():
    assert dict_hash({"a": 1, "b": 2}) == dict_hash({"b": 2, "a": 1})


# --- gate ---------------------------------------------------------------

def _report(recall, pr_auc):
    return {"summary": {"recall": {"mean": recall}, "pr_auc": {"mean": pr_auc}}, "run": {"run_id": "x"}}


@pytest.mark.parametrize("cand, expected", [
    (_report(0.80, 0.45), "equivalent"),   # within eps on both
    (_report(0.85, 0.45), "promote"),      # recall better by > 0.02
    (_report(0.85, 0.40), "reject"),       # guard metric regressed by > 0.01
    (_report(0.75, 0.45), "reject"),       # primary worse by > 0.02
])
def test_gate_decisions(params, cand, expected):
    assert decide(cand, _report(0.80, 0.45), params)["decision"] == expected


def test_gate_promotes_first_candidate(params):
    assert decide(_report(0.5, 0.3), None, params)["decision"] == "promote"


# --- training is bitwise repeatable ------------------------------------

def test_same_seed_gives_bitwise_identical_model(loans, params):
    X_probe, _ = build_features(split_rows(loans, params, "validation"), params)
    a = model_fingerprint(train(params, seed=3, bootstrap=True, df=loans), X_probe)
    b = model_fingerprint(train(params, seed=3, bootstrap=True, df=loans), X_probe)
    assert a == b


def test_different_bootstrap_seeds_give_different_models(loans, params):
    X_probe, _ = build_features(split_rows(loans, params, "validation"), params)
    a = model_fingerprint(train(params, seed=1, bootstrap=True, df=loans), X_probe)
    b = model_fingerprint(train(params, seed=2, bootstrap=True, df=loans), X_probe)
    assert a != b
