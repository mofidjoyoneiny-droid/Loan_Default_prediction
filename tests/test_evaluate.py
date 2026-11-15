"""Unit tests for src/evaluate.py (W03): metrics, bootstrap CI, slice
metrics and the test-evaluation log. No data download needed."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import _log_test_evaluation, _metrics, bootstrap_ci, slice_metrics


def test_metrics_basic_values():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]          # 1 FP, 0 FN -> recall 1.0, precision 2/3
    y_prob = [0.1, 0.6, 0.9, 0.8]
    m = _metrics(y_true, y_pred, y_prob)
    assert m["recall"] == 1.0
    assert round(m["precision"], 4) == round(2 / 3, 4)
    assert m["roc_auc"] is not None


def test_metrics_roc_auc_none_with_one_class():
    m = _metrics([1, 1, 1], [1, 1, 0], [0.9, 0.8, 0.4])
    assert m["roc_auc"] is None  # roc_auc needs both classes present


def test_bootstrap_ci_bounds_are_ordered_and_contain_point_estimate():
    rng = np.random.default_rng(0)
    y_true = (rng.random(500) < 0.3).astype(int)
    y_prob = np.clip(y_true * 0.6 + rng.random(500) * 0.4, 0, 1)
    y_pred = (y_prob >= 0.5).astype(int)

    ci = bootstrap_ci(y_true, y_pred, y_prob, n_resamples=200, seed=1)
    point = _metrics(y_true, y_pred, y_prob)
    for k, (lo, hi) in ci.items():
        assert lo <= hi
        if point[k] is not None:
            assert lo - 0.05 <= point[k] <= hi + 0.05  # point estimate near the interval


def test_slice_metrics_reports_size_and_flags_small_n():
    df = pd.DataFrame({"grade": ["A"] * 40 + ["G"] * 5})
    y_true = pd.Series([0] * 35 + [1] * 5 + [0, 1, 0, 1, 0], index=df.index)
    y_pred = np.array([0] * 40 + [1, 1, 0, 0, 0])
    y_prob = np.where(y_pred == 1, 0.8, 0.2)

    out = slice_metrics(df, y_true, y_pred, y_prob, slice_cols=["grade"], min_slice_n=30)
    a_row = out[out["slice_value"] == "A"].iloc[0]
    g_row = out[out["slice_value"] == "G"].iloc[0]

    assert a_row["n"] == 40 and not a_row["small_n"]
    assert g_row["n"] == 5 and g_row["small_n"]


def test_slice_metrics_null_when_slice_has_one_class_only():
    df = pd.DataFrame({"home_ownership": ["ANY"] * 3})
    y_true = pd.Series([0, 0, 0], index=df.index)   # no positives in this slice
    y_pred = np.array([0, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.1])

    out = slice_metrics(df, y_true, y_pred, y_prob, slice_cols=["home_ownership"], min_slice_n=30)
    row = out.iloc[0]
    assert row["n_pos"] == 0
    assert row["recall"] is None and row["roc_auc"] is None


def test_log_test_evaluation_counts_distinct_model_hashes(tmp_path):
    params = {"evaluate": {"test_eval_log_path": str(tmp_path / "log.json").replace("\\", "/")}}
    # patch ROOT-relative path resolution by writing an absolute path directly
    from src import evaluate as ev
    original_root = ev.ROOT
    try:
        ev.ROOT = tmp_path.parent  # so ROOT / path == tmp_path / "log.json" below
        params["evaluate"]["test_eval_log_path"] = str(tmp_path.relative_to(tmp_path.parent) / "log.json")

        _, distinct_1 = _log_test_evaluation(params, "hash_a")
        _, distinct_2 = _log_test_evaluation(params, "hash_a")   # same model re-evaluated
        _, distinct_3 = _log_test_evaluation(params, "hash_b")   # a different model version

        assert distinct_1 == 1
        assert distinct_2 == 1
        assert distinct_3 == 2

        log_path = tmp_path / "log.json"
        entries = json.loads(log_path.read_text(encoding="utf-8"))
        assert len(entries) == 3
    finally:
        ev.ROOT = original_root
