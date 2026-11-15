"""label_audit.py — confident learning label audit (W02, P4).

loan_status is a recorded financial outcome, not an annotator's opinion, so
Cohen's kappa (which needs two independent annotators) does not apply here.
What does apply is confident learning (Northcutt et al., 2021, via
cleanlab): train a baseline classifier out-of-sample (cross_val_predict, so
no row is scored by a model that saw its own label), then flag every row
where the model is confidently sure of a different class than the one
recorded.

Nothing is auto-deleted. The output is a ranked review queue
(data/processed/label_issues.csv, most suspicious first) plus a small
summary (reports/label_audit_summary.json). Read both with the project's own
framing in mind: the audit on the real data flags ~31% of rows, far above a
typical annotation-noise rate, because most "flags" here are genuinely hard,
surprising outcomes (e.g. a low-risk grade-A loan that still defaulted) —
not labeling mistakes. See WORKLOG.md and specs/W02.md.

Contamination fix (W03, specs/W03.md): the preprocessor used to be fit on
the *whole* dataset before cross_val_predict, so the imputer/scaler/encoder
saw every row — including the ones later held out by the time split —
before any fold was scored. It is now fit INSIDE a single Pipeline passed
to cross_val_predict, so every fold refits its own preprocessor on that
fold's training rows only (lecture slides 11-12).

Run from the project root:
    python -X utf8 -m src.label_audit
"""
import json

import numpy as np
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from src.features import build_features, build_preprocessor
from src.ingest import load_raw
from src.utils import ROOT, load_params


def audit_labels(df, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (ranked_flagged_indices, pred_probs) using out-of-sample
    predictions from an untuned baseline classifier. The preprocessor is
    refit inside every CV fold (no contamination — see module docstring)."""
    cfg = params["label_audit"]
    X, y = build_features(df, params)

    pipe = Pipeline([
        ("pre", build_preprocessor(params)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pred_probs = cross_val_predict(pipe, X, y, cv=cfg["cv_folds"], method="predict_proba", n_jobs=-1)

    flagged = find_label_issues(labels=y.to_numpy(), pred_probs=pred_probs,
                                 return_indices_ranked_by="self_confidence")
    return flagged, pred_probs


def main() -> None:
    params = load_params()
    cfg = params["label_audit"]
    df = load_raw(params)

    flagged, pred_probs = audit_labels(df, params)
    ratio = len(flagged) / len(df)

    review = df.loc[flagged, ["loan_status", "grade", "sub_grade", "dti", "annual_inc"]].copy()
    review.insert(0, "rank", range(1, len(flagged) + 1))
    review.insert(1, "row_id", flagged)
    review["p_charged_off"] = pred_probs[flagged, 1].round(4)

    out_path = ROOT / cfg["flagged_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(out_path, index=False)

    summary = {
        "rows": len(df),
        "flagged": int(len(flagged)),
        "flagged_ratio": round(ratio, 4),
        "max_flagged_ratio": cfg["max_flagged_ratio"],
        "gate_passed": ratio <= cfg["max_flagged_ratio"],
        "note": ("Most flags are expected, surprising-but-real outcomes "
                 "(e.g. a low-risk grade-A loan that defaulted), not label "
                 "errors — loan_status is a recorded outcome, not an "
                 "annotator's opinion. See specs/W02.md."),
        "label_issues_path": str(cfg["flagged_path"]),
    }
    summary_path = ROOT / cfg["summary_path"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"flagged {len(flagged)}/{len(df)} ({ratio:.1%}) -> {out_path}")
    if not summary["gate_passed"]:
        print(f"⚠ flagged ratio above {cfg['max_flagged_ratio']:.0%} — expected for this "
              f"task, see {summary_path}")


if __name__ == "__main__":
    main()
