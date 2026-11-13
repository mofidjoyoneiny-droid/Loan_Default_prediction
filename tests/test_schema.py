"""Direct unit tests for src/schema.py's public helpers."""
import pandas as pd

from src.schema import installment_mismatch_count, validate_contract


def _one_row(**overrides):
    row = {
        "loan_amnt": 10000.0, "term": " 36 months", "int_rate": 10.0,
        "installment": 322.67, "grade": "A", "sub_grade": "A1",
        "emp_title": "baker", "emp_length": "5 years", "home_ownership": "RENT",
        "annual_inc": 50000.0, "verification_status": "Verified",
        "issue_d": "Jan-2015", "loan_status": "Fully Paid",
        "purpose": "debt_consolidation", "title": "Debt", "dti": 15.0,
        "earliest_cr_line": "Jan-2005", "open_acc": 5.0, "pub_rec": 0.0,
        "revol_bal": 1000.0, "revol_util": 30.0, "total_acc": 10.0,
        "initial_list_status": "f", "application_type": "INDIVIDUAL",
        "mort_acc": 1.0, "pub_rec_bankruptcies": 0.0, "address": "1 Main St",
    }
    row.update(overrides)
    return row


def test_validate_contract_passes_on_good_row():
    df = pd.DataFrame([_one_row(), _one_row()])
    passed, failures = validate_contract(df)
    assert passed is True
    assert failures == {}


def test_validate_contract_flags_out_of_range_revol_util():
    df = pd.DataFrame([_one_row(), _one_row(revol_util=892.3)])
    passed, failures = validate_contract(df)
    assert passed is False
    assert any("revol_util" in k for k in failures)


def test_installment_mismatch_count_detects_bad_installment():
    good = _one_row()                      # installment matches the formula
    bad = _one_row(installment=9999.0)     # does not
    df = pd.DataFrame([good, bad])
    assert installment_mismatch_count(df) == 1
