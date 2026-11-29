"""train.py — fit the baseline Pipeline (W02, P6: one Pipeline object for
training and serving) on the TRAIN part of the time split, and check that
training is bitwise reproducible (W04).

Baseline only: not hyperparameter-tuned (HPO is W06). Every hyperparameter
comes from params.yaml (W04 slide 18).

W04 additions:
- ``train(params, seed, bootstrap)``: the seed is set globally and passed to
  the model; with ``bootstrap=True`` the train rows are a bootstrap resample
  drawn with that seed (used by the multi-seed report in src.evaluate).
- Bitwise check: the production model is fit twice with the same seed and
  its coefficients and predicted probabilities must be byte-identical
  (W04 slide 5, repeatability). The result goes to reports/train_check.json.

Run from the project root:
    python -X utf8 -m src.train
"""
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import build_features, build_preprocessor
from src.ingest import load_raw
from src.run_id import build_run_id
from src.seed import check_pythonhashseed, set_global_seed
from src.split import time_split
from src.utils import ROOT, load_params, save_json


def split_rows(df: pd.DataFrame, params: dict, part: str) -> pd.DataFrame:
    """Rows of one part ("train", "validation", "test") of the time split."""
    ids, _ = time_split(df, params)
    return df.loc[ids.loc[ids["split"] == part, "row_id"]]


def build_model(params: dict, seed: int) -> Pipeline:
    cfg = params["train"]
    return Pipeline([
        ("pre", build_preprocessor(params)),
        ("clf", LogisticRegression(max_iter=cfg["max_iter"], class_weight=cfg["class_weight"],
                                    random_state=seed)),
    ])


def train(params: dict, seed: int | None = None, bootstrap: bool = False,
          df: pd.DataFrame | None = None) -> Pipeline:
    """Fit the Pipeline on the train part of the time split and return it.

    seed defaults to base.random_state. bootstrap=True resamples the train
    rows with replacement (same size), drawn with ``seed``.
    """
    seed = params["base"]["random_state"] if seed is None else seed
    set_global_seed(seed)
    df = load_raw(params) if df is None else df
    train_df = split_rows(df, params, "train")
    if bootstrap:
        rng = np.random.default_rng(seed)
        train_df = train_df.iloc[rng.integers(0, len(train_df), len(train_df))]

    X, y = build_features(train_df, params)
    model = build_model(params, seed)
    model.fit(X, y)
    return model


def model_fingerprint(model: Pipeline, X_probe: pd.DataFrame) -> str:
    """sha256 of the fitted coefficients + predicted probabilities on X_probe.
    Byte-level, not approximate: two fingerprints match only if the models
    are bitwise identical in behaviour."""
    clf = model.named_steps["clf"]
    h = hashlib.sha256()
    for arr in (clf.coef_, clf.intercept_, model.predict_proba(X_probe)):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def main() -> None:
    params = load_params()
    seed = params["base"]["random_state"]
    check_pythonhashseed(seed)
    df = load_raw(params)

    model = train(params, seed, df=df)
    rerun = train(params, seed, df=df)
    X_probe, _ = build_features(split_rows(df, params, "validation"), params)
    fp1, fp2 = model_fingerprint(model, X_probe), model_fingerprint(rerun, X_probe)
    check = {
        "seed": seed,
        "bitwise_identical": fp1 == fp2,
        "fingerprint": fp1,
        "probe": "validation rows",
        "run": build_run_id(params),
    }
    save_json(check, ROOT / params["train"]["check_path"])
    if fp1 != fp2:
        raise SystemExit("Training is not repeatable: two fits with the same seed differ. "
                         f"See {params['train']['check_path']}")

    model_path = ROOT / params["train"]["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"model fit on the train split (seed {seed}); bitwise check passed "
          f"[{fp1[:12]}] -> {model_path}")


if __name__ == "__main__":
    main()
