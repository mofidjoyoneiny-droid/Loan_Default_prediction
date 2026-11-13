"""schema.py — the data contract for one batch of raw loan data (W02, P2).

A Pandera DataFrameSchema: expected types, nullability, allowed categories,
numeric ranges and row-level consistency rules. ``src.validate`` runs it with
``lazy=True`` so every failing value is reported, not just the first one.

Values this contract flags (dti, revol_util, annual_inc — see WORKLOG.md,
2026-11-13 audit) are not dropped here: ``src.features`` coerces them to NaN
and lets the P5 imputer treat them as missing. The contract's job is only to
say "this value is invalid", never to guess a replacement.

``address`` is deliberately left out of every check below: it carries no
constraint because it must never be read as a feature at all (it leaks the
target via a 10-value synthetic zip code — see DATASHEET.md). That rule is
enforced again, structurally, in ``src.features.build_features``.
"""
import pandas as pd
import pandera.pandas as pa
from pandera import Check
from pandera.errors import SchemaErrors

EMP_LENGTH_VALUES = [
    "< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years",
    "6 years", "7 years", "8 years", "9 years", "10+ years",
]

PURPOSE_VALUES = [
    "car", "credit_card", "debt_consolidation", "educational",
    "home_improvement", "house", "major_purchase", "medical", "moving",
    "other", "renewable_energy", "small_business", "vacation", "wedding",
]

# RAW_SCHEMA validates the data as ingested (one row per issued loan).
# strict=False: the raw batch also carries emp_title / title / address,
# which are real columns here but excluded from x downstream (not a schema
# violation to be present in the raw data, only to reach the feature table).
RAW_SCHEMA = pa.DataFrameSchema(
    {
        "loan_amnt": pa.Column(float, Check.in_range(500, 40_000), nullable=False),
        "term": pa.Column(str, Check(lambda s: s.str.strip().isin(["36 months", "60 months"])),
                          nullable=False),
        "int_rate": pa.Column(float, Check.in_range(0, 40), nullable=False),
        "installment": pa.Column(float, Check.greater_than(0), nullable=False),
        "grade": pa.Column(str, Check.isin(list("ABCDEFG")), nullable=False),
        "sub_grade": pa.Column(str, Check.str_matches(r"^[A-G][1-5]$"), nullable=False),
        "emp_title": pa.Column(str, nullable=True),
        "emp_length": pa.Column(str, Check.isin(EMP_LENGTH_VALUES), nullable=True),
        "home_ownership": pa.Column(str, Check.isin(["MORTGAGE", "RENT", "OWN", "OTHER", "NONE", "ANY"]),
                                    nullable=False),
        "annual_inc": pa.Column(float, Check.greater_than(0), nullable=False),
        "verification_status": pa.Column(str, Check.isin(["Verified", "Source Verified", "Not Verified"]),
                                         nullable=False),
        "issue_d": pa.Column(str, nullable=False),
        "loan_status": pa.Column(str, Check.isin(["Fully Paid", "Charged Off"]), nullable=False),
        "purpose": pa.Column(str, Check.isin(PURPOSE_VALUES), nullable=False),
        "title": pa.Column(str, nullable=True),
        "dti": pa.Column(float, Check.in_range(0, 100), nullable=False),
        "earliest_cr_line": pa.Column(str, nullable=False),
        "open_acc": pa.Column(float, Check.greater_than_or_equal_to(0), nullable=False),
        "pub_rec": pa.Column(float, Check.greater_than_or_equal_to(0), nullable=False),
        "revol_bal": pa.Column(float, Check.greater_than_or_equal_to(0), nullable=False),
        "revol_util": pa.Column(float, Check.in_range(0, 100), nullable=True),
        "total_acc": pa.Column(float, Check.greater_than(0), nullable=False),
        "initial_list_status": pa.Column(str, Check.isin(["f", "w"]), nullable=False),
        "application_type": pa.Column(str, Check.isin(["INDIVIDUAL", "JOINT", "DIRECT_PAY"]), nullable=False),
        "mort_acc": pa.Column(float, Check.greater_than_or_equal_to(0), nullable=True),
        "pub_rec_bankruptcies": pa.Column(float, Check.greater_than_or_equal_to(0), nullable=True),
        "address": pa.Column(str, nullable=False),
    },
    checks=[
        # Row-level consistency. 0 violations on the current batch (verified
        # 2026-11-13) — these guard against a future, silently-broken batch.
        Check(lambda d: d["open_acc"] <= d["total_acc"], name="open_acc_le_total_acc"),
        Check(lambda d: d["mort_acc"].fillna(0) <= d["total_acc"], name="mort_acc_le_total_acc"),
        Check(lambda d: d["pub_rec_bankruptcies"].fillna(0) <= d["pub_rec"], name="bankruptcies_le_pub_rec"),
        Check(lambda d: d["grade"] == d["sub_grade"].str[0], name="grade_matches_sub_grade"),
        Check(lambda d: pd.to_datetime(d["earliest_cr_line"], format="%b-%Y")
                        <= pd.to_datetime(d["issue_d"], format="%b-%Y"),
              name="earliest_cr_line_before_issue_d"),
    ],
    strict=False,
    coerce=False,
)


def validate_contract(df) -> tuple[bool, dict]:
    """Run RAW_SCHEMA with lazy=True. Returns (passed, {check: n_failing_rows})."""
    try:
        RAW_SCHEMA.validate(df, lazy=True)
        return True, {}
    except SchemaErrors as exc:
        fc = exc.failure_cases
        counts = fc.groupby(["column", "check"], dropna=False).size()
        failures = {
            f"{col if pd.notna(col) else '<row>'} / {check}": int(n)
            for (col, check), n in counts.items()
        }
        return False, failures


def installment_mismatch_count(df, tolerance: float = 1.0) -> int:
    """Count rows where `installment` disagrees with the standard loan
    amortisation formula by more than `tolerance` dollars.

    This is informational only (see specs/W02.md decisions log): the
    reported installment is the servicer's real figure, so a mismatch is
    logged for awareness, not treated as a contract violation.
    """
    r = df["int_rate"] / 1200
    n = df["term"].str.strip().str.extract(r"(\d+)")[0].astype(int)
    expected = df["loan_amnt"] * r / (1 - (1 + r) ** -n)
    return int((expected - df["installment"]).abs().gt(tolerance).sum())
