"""split.py — the train/test split for P3 (duplicates across splits).

The audit found 0 exact and 0 near-duplicate rows, and there is no borrower
id, so the lecture's group split (one entity -> one side) does not apply
here. Instead we split by time on ``issue_d``: train = older loans, test =
newer loans. This also matches how the model will actually be used (trained
on the past, scored on the future) and prevents the model from "seeing the
future" the way a random split would.

Run from the project root:
    python -X utf8 -m src.split
"""
import json

import pandas as pd

from src.ingest import load_raw
from src.utils import ROOT, load_params


def time_split(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Return (ids_df with columns [row_id, issue_d, split], cutoff_date)."""
    cfg = params["split"]
    issue_d = pd.to_datetime(df["issue_d"], format="%b-%Y")

    sorted_dates = issue_d.sort_values()
    cutoff_idx = int(len(sorted_dates) * cfg["cutoff_quantile"])
    cutoff_date = sorted_dates.iloc[cutoff_idx]

    split = pd.Series("train", index=df.index)
    split[issue_d > cutoff_date] = "test"

    ids = pd.DataFrame({"row_id": df.index, "issue_d": df["issue_d"], "split": split})

    # Gate (lecture: "any group appears in train and test"): a row_id must
    # never be assigned to both sides.
    train_ids = set(ids.loc[ids["split"] == "train", "row_id"])
    test_ids = set(ids.loc[ids["split"] == "test", "row_id"])
    overlap = train_ids & test_ids
    assert not overlap, f"{len(overlap)} row ids assigned to both train and test"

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
        "train_rows": int(counts.get("train", 0)),
        "test_rows": int(counts.get("test", 0)),
        "overlap": 0,
        "split_ids_path": str(params["split"]["split_ids_path"]),
    }
    summary_path = ROOT / params["split"]["summary_path"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"cutoff: {cutoff_date.date()} | train {counts.get('train', 0)} "
          f"| test {counts.get('test', 0)} -> {out_path}")


if __name__ == "__main__":
    main()
