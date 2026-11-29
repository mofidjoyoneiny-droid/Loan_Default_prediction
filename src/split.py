"""split.py — the time-ordered train/validation/test split (W02 P3, W04).

The audit found 0 exact and 0 near-duplicate rows, and there is no borrower
id, so the lecture's group split (one entity -> one side) does not apply
here. Instead we split by time on ``issue_d``: train = older loans, test =
newer loans. This also matches how the model will actually be used (trained
on the past, scored on the future) and prevents the model from "seeing the
future" the way a random split would.

W04 adds a validation part, carved from the newest end of the old train
period (train -> validation -> test, oldest to newest). Multi-seed reports,
the tolerance eps and the gate use validation only, so the test set stays
untouched (W03 golden rule). The test cutoff itself is unchanged, so the
test rows are exactly the W03 test rows. Set ``validation_quantile`` to
null to get the old two-way split.

Run from the project root:
    python -X utf8 -m src.split
"""
import json

import pandas as pd

from src.ingest import load_raw
from src.utils import ROOT, load_params


def _quantile_date(sorted_dates: pd.Series, q: float) -> pd.Timestamp:
    return sorted_dates.iloc[int(len(sorted_dates) * q)]


def time_split(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Return (ids_df with columns [row_id, issue_d, split], test_cutoff_date).

    split is "train", "validation" or "test"; validation exists only when
    params["split"]["validation_quantile"] is set.
    """
    cfg = params["split"]
    issue_d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    sorted_dates = issue_d.sort_values()

    cutoff_date = _quantile_date(sorted_dates, cfg["cutoff_quantile"])
    split = pd.Series("train", index=df.index)
    split[issue_d > cutoff_date] = "test"

    val_q = cfg.get("validation_quantile")
    if val_q is not None:
        if not 0 < val_q < cfg["cutoff_quantile"]:
            raise ValueError(f"validation_quantile ({val_q}) must be in (0, cutoff_quantile)")
        val_cutoff = _quantile_date(sorted_dates, val_q)
        split[(issue_d > val_cutoff) & (issue_d <= cutoff_date)] = "validation"

    ids = pd.DataFrame({"row_id": df.index, "issue_d": df["issue_d"], "split": split})

    # Gate (lecture: "any group appears in train and test"): each row_id is
    # assigned to exactly one part. Trivially true for a Series, kept as an
    # explicit check because it is the property the lecture asks for.
    assert ids["row_id"].is_unique, "a row id is assigned to more than one part"

    return ids, cutoff_date


def main() -> None:
    params = load_params()
    df = load_raw(params)
    ids, cutoff_date = time_split(df, params)

    out_path = ROOT / params["split"]["split_ids_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ids.to_csv(out_path, index=False)

    counts = ids["split"].value_counts()
    summary = {
        "cutoff_date": str(cutoff_date.date()),
        "cutoff_quantile": params["split"]["cutoff_quantile"],
        "validation_quantile": params["split"].get("validation_quantile"),
        "train_rows": int(counts.get("train", 0)),
        "validation_rows": int(counts.get("validation", 0)),
        "test_rows": int(counts.get("test", 0)),
        "overlap": 0,
        "split_ids_path": str(params["split"]["split_ids_path"]),
    }
    summary_path = ROOT / params["split"]["summary_path"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"test cutoff: {cutoff_date.date()} | train {counts.get('train', 0)} "
          f"| validation {counts.get('validation', 0)} | test {counts.get('test', 0)} -> {out_path}")


if __name__ == "__main__":
    main()
