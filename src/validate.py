"""validate.py — data validation rules, applied before any processing.

Each rule returns its name, whether it passed, and details. Results are saved to
reports/validation_report.json, and the pipeline stops if any rule fails.

Run from the project root:
    python -m src.validate
"""
import json
import sys

import pandas as pd

from src.ingest import load_raw
from src.utils import ROOT, load_params


def _check(name: str, passed: bool, details) -> dict:
    return {"rule": name, "passed": bool(passed), "details": details}


def run_checks(df: pd.DataFrame, params: dict) -> list[dict]:
    """Apply every validation rule to the data and return a list of results."""
    cfg = params["validate"]
    base = params["base"]
    results = []

    # 1) enough rows
    results.append(_check("min_rows", len(df) >= cfg["min_rows"],
                          {"rows": len(df), "min_rows": cfg["min_rows"]}))

    # 2) all expected columns are present
    missing_cols = sorted(set(cfg["expected_columns"]) - set(df.columns))
    results.append(_check("expected_columns", not missing_cols,
                          {"missing_columns": missing_cols}))

    # 3) target has only the two expected classes and no missing values
    target = base["target_col"]
    if target in df.columns:
        allowed = {base["positive_class"], base["negative_class"]}
        found = set(df[target].dropna().unique())
        results.append(_check("target_values",
                              found <= allowed and df[target].notna().all(),
                              {"found": sorted(map(str, found)),
                               "nulls": int(df[target].isna().sum())}))

    # 4) no duplicate rows
    n_dup = int(df.duplicated().sum())
    results.append(_check("no_duplicates", n_dup == 0, {"duplicates": n_dup}))

    # 5) missing-value share per column is within the limit
    ratios = df.isna().mean()
    too_many = ratios[ratios > cfg["max_missing_ratio"]].round(4).to_dict()
    results.append(_check("max_missing_ratio", not too_many,
                          {"limit": cfg["max_missing_ratio"], "violations": too_many}))

    # 6) numeric columns that must not be negative
    negatives = {c: int((df[c] < 0).sum())
                 for c in cfg["non_negative_cols"] if c in df.columns}
    negatives = {c: n for c, n in negatives.items() if n > 0}
    results.append(_check("non_negative", not negatives, {"violations": negatives}))

    # 7) values within a plausible range
    out_of_range = {}
    for col, (lo, hi) in cfg["ranges"].items():
        if col in df.columns:
            n = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n:
                out_of_range[col] = n
    results.append(_check("value_ranges", not out_of_range, {"violations": out_of_range}))

    # 8) categorical columns contain only allowed values
    bad_values = {}
    for col, allowed in cfg["allowed_values"].items():
        if col in df.columns:
            extra = set(df[col].dropna().astype(str).str.strip()) - set(map(str, allowed))
            if extra:
                bad_values[col] = sorted(extra)
    results.append(_check("allowed_values", not bad_values, {"violations": bad_values}))

    return results


def main() -> None:
    params = load_params()
    df = load_raw(params)
    results = run_checks(df, params)

    report_path = ROOT / params["validate"]["report_path"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"passed": all(r["passed"] for r in results), "checks": results}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print(f"{'✅' if r['passed'] else '❌'} {r['rule']}: {r['details']}")

    if not report["passed"]:
        sys.exit("Data validation failed, see report: " + str(report_path))


if __name__ == "__main__":
    main()
