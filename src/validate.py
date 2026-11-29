"""validate.py — data validation rules, applied before any processing.

Each rule returns its name, whether it passed, and details. Results are saved to
reports/validation_report.json, and the pipeline stops if any rule fails.
Contract failures listed as accepted in params.yaml (W04) are reported but do
not stop the pipeline.

Run from the project root:
    python -m src.validate
"""
import json
import sys

import pandas as pd

from src.ingest import load_raw
from src.schema import installment_mismatch_count, validate_contract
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

    # 6) the data contract (W02, P2): types, nullability, categories, numeric
    # ranges and row-level consistency — see src/schema.py. Invalid values are
    # reported here, not dropped: src.features coerces them to NaN and lets
    # the P5 imputer treat them as missing.
    #
    # W04: known, already-handled failures are listed in params.yaml
    # (validate.accepted_contract_failures, check -> max rows). The contract
    # still reports them, but they no longer stop `dvc repro`; any other
    # failing check, or more failing rows than accepted, still fails.
    contract_ok, contract_failures = validate_contract(df)
    accepted = cfg.get("accepted_contract_failures") or {}
    unaccepted = {check: n for check, n in contract_failures.items()
                  if n > accepted.get(check, 0)}
    results.append(_check("data_contract", not unaccepted,
                          {"failures": contract_failures,
                           "accepted": {k: v for k, v in contract_failures.items() if k not in unaccepted},
                           "unaccepted": unaccepted}
                          if contract_failures else {"status": "all checks passed"}))

    # 7) informational only (does not fail the batch — see specs/W02.md):
    # how many rows have an installment that disagrees with the standard
    # amortisation formula. installment is the servicer's real figure, not
    # something we recompute.
    if {"int_rate", "term", "loan_amnt", "installment"} <= set(df.columns):
        n_mismatch = installment_mismatch_count(df)
        results.append(_check("installment_consistency", True,
                              {"mismatched_rows": n_mismatch, "info_only": True}))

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
