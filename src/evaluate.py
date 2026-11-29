"""evaluate.py — honest evaluation of the baseline model (W03, Evaluation &
Leakage).

Loads the TEST side of the time split (src.split.time_split — the exact
same split src.train used, nothing recomputed differently), scores the
model fit in src.train, and reports:

- the primary metric (Recall on Charged Off, W01) and secondaries
  (Precision, PR-AUC, ROC-AUC), each with a bootstrap 95% confidence
  interval — the lecture's point that a point estimate alone can hide how
  much noise is in it (slide 22-23);
- the same metrics per slice (grade, home_ownership, purpose,
  verification_status, issue_year), chosen from domain knowledge before
  looking at any result, each reported with its own size (slide 25-26);
- an append-only log of every test-set evaluation
  (reports/test_eval_log.json), so it stays auditable whether the test set
  was ever used to choose between several model versions (the "golden
  rule", slide 27: a test set a decision was made from is no longer an
  honest estimate).

The decision threshold is the sklearn default (0.5), not tuned — see
specs/W03.md. Accuracy is not reported (W01: majority-class baseline gets
80% accuracy and 0 recall).

W04 adds a second, separate entry point: the multi-seed report on the
VALIDATION split (``--multiseed``). Each seed trains on a bootstrap resample
of the train rows (src.train) and is scored on validation; the report gives
mean ± sample std per metric and compares the spread with the tolerance eps
fixed in params.yaml. The test set is never touched by it. Every run, test
or multi-seed, is logged with its Run ID (src.tracking).

Run from the project root:
    python -X utf8 -m src.evaluate               # test split, once
    python -X utf8 -m src.evaluate --multiseed   # validation split, several seeds
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from src.features import build_features
from src.ingest import load_raw
from src.run_id import build_run_id
from src.seed import check_pythonhashseed
from src.split import time_split
from src.tolerance import summarize_runs
from src.tracking import log_run
from src.train import split_rows, train
from src.utils import ROOT, load_params, save_json


def _metrics(y_true, y_pred, y_prob, threshold_note: str = "") -> dict:
    """Recall/precision/PR-AUC/ROC-AUC. No accuracy (see module docstring)."""
    y_true = np.asarray(y_true)
    out = {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if 0 < y_true.sum() < len(y_true) else None
    return out


def bootstrap_ci(y_true, y_pred, y_prob, n_resamples: int, seed: int) -> dict:
    """95% CI per metric by resampling the test rows with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    draws = {"recall": [], "precision": [], "pr_auc": [], "roc_auc": []}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:   # a resample missing one class can't score all metrics
            continue
        m = _metrics(yt, y_pred[idx], y_prob[idx])
        for k, v in m.items():
            if v is not None:
                draws[k].append(v)

    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in draws.items() if v
    }


def slice_metrics(test_df: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray,
                   y_prob: np.ndarray, slice_cols: list[str], min_slice_n: int) -> pd.DataFrame:
    """Per-slice recall/precision/PR-AUC/ROC-AUC, each with n and n_pos.
    Slices are evaluated independently; a slice missing one class gets
    null metrics instead of a misleading score."""
    y_pred_s = pd.Series(y_pred, index=y_true.index)
    y_prob_s = pd.Series(y_prob, index=y_true.index)

    rows = []
    for col in slice_cols:
        for value in sorted(test_df[col].dropna().unique(), key=str):
            mask = test_df[col] == value
            n = int(mask.sum())
            yt = y_true.loc[mask]
            n_pos = int(yt.sum())
            row = {"slice_col": col, "slice_value": str(value), "n": n, "n_pos": n_pos,
                   "small_n": n < min_slice_n}
            if 0 < n_pos < n:
                row.update(_metrics(yt, y_pred_s.loc[mask].to_numpy(), y_prob_s.loc[mask].to_numpy()))
            else:
                row.update({"recall": None, "precision": None, "pr_auc": None, "roc_auc": None})
            rows.append(row)
    return pd.DataFrame(rows)


def _model_hash(model_path) -> str:
    return hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]


def _log_test_evaluation(params: dict, model_hash: str) -> tuple[list[dict], int]:
    """Append this run to the test-evaluation log and report how many
    DISTINCT model versions have now been scored against the test set."""
    log_path = ROOT / params["evaluate"]["test_eval_log_path"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    entries.append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_hash": model_hash,
    })
    log_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    distinct_models = len({e["model_hash"] for e in entries})
    return entries, distinct_models


def evaluate(params: dict) -> dict:
    """Score the frozen W02 baseline on the test split exactly once per
    run; return the metrics dict and save it + the slice table + the
    test-evaluation log."""
    cfg = params["evaluate"]

    df = load_raw(params)
    ids, _ = time_split(df, params)
    test_row_ids = ids.loc[ids["split"] == "test", "row_id"]
    test_df = df.loc[test_row_ids].copy()
    test_df["issue_year"] = pd.to_datetime(test_df["issue_d"], format="%b-%Y").dt.year

    model_path = ROOT / params["train"]["model_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found — run `python -X utf8 -m src.train` first")
    model = joblib.load(model_path)

    X_test, y_test = build_features(test_df, params)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= cfg["threshold"]).astype(int)

    overall = _metrics(y_test, y_pred, y_prob)
    ci = bootstrap_ci(y_test.to_numpy(), y_pred, y_prob,
                       n_resamples=cfg["bootstrap"]["n_resamples"], seed=cfg["bootstrap"]["seed"])
    slices = slice_metrics(test_df, y_test, y_pred, y_prob, cfg["slice_cols"], cfg["min_slice_n"])

    _, distinct_models = _log_test_evaluation(params, _model_hash(model_path))

    result = {
        "test_rows": len(test_df),
        "threshold": cfg["threshold"],
        "threshold_note": "sklearn default, not tuned — threshold tuning on the validation split is W09",
        "metrics": overall,
        "metrics_95ci_bootstrap": ci,
        "distinct_models_scored_against_this_test_set": distinct_models,
    }
    if distinct_models > 1:
        result["warning"] = (
            f"{distinct_models} different model versions have now been scored against this "
            "test set. If a later one was chosen because of an earlier test score, the test "
            "set is no longer an honest estimate (golden rule, W03) — see reports/test_eval_log.json."
        )

    metrics_path = ROOT / cfg["metrics_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    slice_path = ROOT / cfg["slice_metrics_path"]
    slices.to_csv(slice_path, index=False)

    return result


def multiseed(params: dict) -> dict:
    """Train one model per seed (bootstrap of the train rows) and score each
    on the validation split. Returns and saves per-seed metrics, their
    summary (mean ± std) and the comparison of the spread with eps."""
    seeds_cfg, eps = params["seeds"], params["tolerance"]["epsilon"]
    df = load_raw(params)
    val_df = split_rows(df, params, "validation")
    if val_df.empty:
        raise ValueError("no validation rows — set split.validation_quantile in params.yaml")
    X_val, y_val = build_features(val_df, params)
    threshold = params["evaluate"]["threshold"]

    runs = []
    for seed in seeds_cfg["values"]:
        model = train(params, seed=seed, bootstrap=seeds_cfg["bootstrap_train"], df=df)
        y_prob = model.predict_proba(X_val)[:, 1]
        m = _metrics(y_val, (y_prob >= threshold).astype(int), y_prob)
        runs.append({"seed": seed, **{k: m[k] for k in seeds_cfg["metrics"]}})
        print(f"seed {seed}: " + ", ".join(f"{k} {m[k]:.4f}" for k in seeds_cfg["metrics"]))

    summary = summarize_runs(runs, seeds_cfg["metrics"])
    spread_vs_eps = {
        m: {"epsilon": e, "std": summary[m]["std"], "spread_within_eps": summary[m]["std"] <= e}
        for m, e in eps.items()
    }
    report = {
        "split": "validation",
        "validation_rows": len(val_df),
        "threshold": threshold,
        "bootstrap_train": seeds_cfg["bootstrap_train"],
        "seeds": seeds_cfg["values"],
        "per_seed": runs,
        "summary": summary,
        "tolerance": spread_vs_eps,
        "report": {m: f"{summary[m]['mean']:.3f} ± {summary[m]['std']:.3f} over {summary[m]['n']} seeds"
                   for m in seeds_cfg["metrics"]},
        "run": build_run_id(params),
    }
    save_json(report, ROOT / seeds_cfg["report_path"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--multiseed", action="store_true",
                        help="multi-seed report on the validation split (never the test split)")
    args = parser.parse_args()

    params = load_params()
    check_pythonhashseed(params["base"]["random_state"])
    if args.multiseed:
        report = multiseed(params)
        where = log_run(params, "multiseed-validation", report["run"],
                        {"seeds": params["seeds"], "tolerance": params["tolerance"],
                         "train": params["train"], "split": params["split"]},
                        {f"{m}_{stat}": report["summary"][m][stat]
                         for m in report["summary"] for stat in ("mean", "std")},
                        [ROOT / params["seeds"]["report_path"]])
        print(json.dumps(report["report"], ensure_ascii=False, indent=2), f"\nlogged -> {where}")
    else:
        result = evaluate(params)
        where = log_run(params, "test-evaluation", build_run_id(params),
                        {"train": params["train"], "split": params["split"],
                         "threshold": params["evaluate"]["threshold"]},
                        {f"test_{k}": v for k, v in result["metrics"].items()},
                        [ROOT / params["evaluate"]["metrics_path"],
                         ROOT / params["evaluate"]["slice_metrics_path"]])
        print(json.dumps(result, indent=2), f"\nlogged -> {where}")


if __name__ == "__main__":
    main()
