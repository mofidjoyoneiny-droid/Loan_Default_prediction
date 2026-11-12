"""validate.py — قواعد التحقق من صحة البيانات قبل أي معالجة.

كل قاعدة ترجع: اسمها، هل نجحت، وتفاصيل. النتيجة تُحفظ في reports/validation_report.json
وإذا فشلت أي قاعدة يتوقف الـ pipeline.

التشغيل من جذر المشروع:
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
    """تطبّق كل قواعد التحقق على البيانات وترجع قائمة بالنتائج."""
    cfg = params["validate"]
    base = params["base"]
    results = []

    # 1) عدد الصفوف كافٍ
    results.append(_check("min_rows", len(df) >= cfg["min_rows"],
                          {"rows": len(df), "min_rows": cfg["min_rows"]}))

    # 2) كل الأعمدة المتوقعة موجودة
    missing_cols = sorted(set(cfg["expected_columns"]) - set(df.columns))
    results.append(_check("expected_columns", not missing_cols,
                          {"missing_columns": missing_cols}))

    # 3) المتغيّر الهدف فيه القيمتان المتوقعتان فقط وبدون قيم مفقودة
    target = base["target_col"]
    if target in df.columns:
        allowed = {base["positive_class"], base["negative_class"]}
        found = set(df[target].dropna().unique())
        results.append(_check("target_values",
                              found <= allowed and df[target].notna().all(),
                              {"found": sorted(map(str, found)),
                               "nulls": int(df[target].isna().sum())}))

    # 4) لا يوجد صفوف مكررة
    n_dup = int(df.duplicated().sum())
    results.append(_check("no_duplicates", n_dup == 0, {"duplicates": n_dup}))

    # 5) نسبة القيم المفقودة لكل عمود ضمن الحد المسموح
    ratios = df.isna().mean()
    too_many = ratios[ratios > cfg["max_missing_ratio"]].round(4).to_dict()
    results.append(_check("max_missing_ratio", not too_many,
                          {"limit": cfg["max_missing_ratio"], "violations": too_many}))

    # 6) الأعمدة الرقمية التي لا يجوز أن تكون سالبة
    negatives = {c: int((df[c] < 0).sum())
                 for c in cfg["non_negative_cols"] if c in df.columns}
    negatives = {c: n for c, n in negatives.items() if n > 0}
    results.append(_check("non_negative", not negatives, {"violations": negatives}))

    # 7) القيم ضمن المجال المنطقي
    out_of_range = {}
    for col, (lo, hi) in cfg["ranges"].items():
        if col in df.columns:
            n = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n:
                out_of_range[col] = n
    results.append(_check("value_ranges", not out_of_range, {"violations": out_of_range}))

    # 8) الأعمدة الفئوية تحتوي فقط القيم المسموحة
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
        sys.exit("فشل التحقق من البيانات، راجع التقرير: " + str(report_path))


if __name__ == "__main__":
    main()
