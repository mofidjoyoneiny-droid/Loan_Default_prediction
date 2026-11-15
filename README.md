# 🏦 Loan Default Prediction — Lending Club

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mofidjoyoneiny-droid/Loan_Default_prediction/blob/main/notebooks/Loan_Default_Prediction.ipynb)

University project for **Practical Aspects in Machine Learning and Deep Learning**.
Each week we take one lecture and apply its concepts directly to this project.

---

## 1. Six-Field Problem Statement

> **Problem:** when a loan application is about to be funded, predict whether the borrower will fail to repay it (*Charged Off*), so the lender can reject or review risky loans before the money is paid out.

| Field | Specification |
| :--- | :--- |
| **1. Input x** | Everything known about the borrower and the loan **at the moment the loan is issued**: loan terms (`loan_amnt`, `term`, `int_rate`, `installment`, `grade`, `sub_grade`, `purpose`, `initial_list_status`, `application_type`), borrower profile (`emp_length`, `home_ownership`, `annual_inc`, `verification_status`), and credit history (`dti`, `earliest_cr_line`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `mort_acc`, `pub_rec_bankruptcies`). **Excluded:** `loan_status` (the label itself), the full `address` (PII), and the free-text fields `emp_title` and `title` (privacy; `title` duplicates `purpose`). `issue_d` is used only for a time-ordered split, not as a feature. |
| **2. Output y** | Binary label from `loan_status`: **y = 1 → `Charged Off`** (default), **y = 0 → `Fully Paid`**, together with a default probability **P(y = 1 \| x)** used for the decision. The dataset contains only finished loans; loans still running are not labelled and are out of scope. |
| **3. Prediction time t₀** | **The moment of loan issuance** (`issue_d`): after Lending Club has assigned `grade`, `sub_grade` and `int_rate`, and before the money is disbursed. One prediction per application. Any information created after t₀ (payments, recoveries, final status) is **leakage** and is forbidden as input. |
| **4. Decision** | Three-tier credit policy based on the predicted default probability **p**: **approve** if p is low, **send to manual review** if p is in the middle, **reject** if p is high. The two thresholds are tuned on the validation set, never on the test set. |
| **5. Metric** | **Primary:** **Recall on `Charged Off`** (share of real defaulters we catch), reported together with **Precision**, **PR-AUC** and **ROC-AUC**. **Accuracy is not used**: with 80.4% `Fully Paid`, a model that always says "will repay" gets 80.4% accuracy and catches **zero** defaulters. **Initial goal:** Recall ≥ 0.70 on defaulters while rejecting ≤ 30% of good borrowers, and clearly beating the trivial (majority) and rule-based (`grade`) baselines. **Business metric:** default rate among approved loans (losses avoided vs. good customers lost). A missed defaulter (FN) costs far more than a rejected good borrower (FP). |
| **6. Constraints** | **Explainability:** every rejection must be explainable to the applicant (credit regulation). **Fairness:** no protected attributes; check proxies such as location from `address`. **Privacy:** no PII (`address`, free-text `emp_title`) in raw form. **No leakage:** only features known at t₀. **Latency:** scoring one application in < 100 ms. **Reproducibility:** fixed seed, all settings in `params.yaml`, pipeline in `dvc.yaml`. **Data:** 396K tabular rows, imbalanced 80 / 20. |

**Metric chain:** fewer losses from defaults → lower default rate among approved loans → binary classification at t₀ = loan issuance → Recall / Precision on `Charged Off`.

---

## 2. Data
- **Source:** [Kaggle — Lending Club Loan Pre-Processed Dataset](https://www.kaggle.com/datasets/gabrielsantello/lending-club-loan-preprocessed-dataset)
- **Size:** 396,030 loans × 27 columns
- **Target:** `loan_status` — 80.4% `Fully Paid`, 19.6% `Charged Off`
- Data is **not stored in Git** (`data/` is in `.gitignore`); it is downloaded directly from Kaggle by `src/ingest.py`.
- Full data-quality audit, sources and known biases: [DATASHEET.md](DATASHEET.md) and [reports/inventory.csv](reports/inventory.csv) (W02).

---

## 3. Repository Structure

```text
project/
├── data/                 # raw and processed data (never committed to Git)
├── src/
│   ├── ingest.py         # loads one batch of data from Kaggle into data/raw
│   ├── validate.py       # data validation rules
│   ├── schema.py         # the data contract (Pandera) — W02, P2
│   ├── split.py          # time-ordered train/test split — W02, P3
│   ├── label_audit.py    # cleanlab confident learning — W02, P4
│   ├── features.py       # computes x using only data available up to t0; imputation — W02, P5/P6
│   ├── train.py          # trains models, logs runs to MLflow
│   ├── evaluate.py       # recall/precision/PR-AUC/ROC-AUC + bootstrap CIs + slices — W03
│   └── serve/            # FastAPI app (/predict, /explain) + Dockerfile
├── monitoring/           # drift reports, retraining trigger
├── tests/                # unit tests run by CI
├── notebooks/            # project notebook, organised by lecture
├── reports/              # inventory, metrics, slice/validation/split/label-audit summaries, test-eval log
├── specs/                # per-lecture specs for work spanning more than one session
├── dvc.yaml              # pipeline: ingest → validate → split → label_audit → features → train → evaluate
├── params.yaml           # every setting lives here, not in code
├── DATASHEET.md          # dataset datasheet (Gebru et al.) — W02, P1
├── WORKLOG.md            # dated log of every step, changed file and decision
└── README.md             # six-field statement + how to reproduce
```

---

## 4. How to Reproduce

### Google Colab (main way)
1. Click **Open in Colab** above.
2. `Runtime → Run all`. The notebook clones this repository and downloads the data from Kaggle automatically.

### Locally
```bash
git clone https://github.com/mofidjoyoneiny-droid/Loan_Default_prediction.git
cd Loan_Default_prediction
pip install -r requirements.txt

python -m src.ingest           # download data from Kaggle
python -X utf8 -m src.validate # run the Pandera data contract + validation rules
python -X utf8 -m src.split    # time-ordered train/test split (no borrower id -> no group split)
python -X utf8 -m src.label_audit  # cleanlab confident learning -> reports/label_audit_summary.json
python -X utf8 -m src.features # build x, y (coerces contract-flagged invalid values to NaN)
python -X utf8 -m src.train    # fit the baseline Pipeline on the train split -> models/model.joblib
python -X utf8 -m src.evaluate # score the frozen model on the test split ONCE -> reports/metrics.json, reports/slice_metrics.csv
pytest tests                   # run unit tests

dvc repro                      # full pipeline (currently stops at `validate`: the contract
                                # correctly flags known invalid values in this snapshot — see
                                # dvc.yaml's note and specs/W02.md; run each stage above directly
                                # until a quarantine/accept workflow exists, W12)
```

---

## 5. Lecture Log

| Week | Lecture | Applied to the project |
|---|---|---|
| W01 | The ML Project Lifecycle | Six-field problem statement, repository structure, data ingestion and validation |
| W02 | Data Engineering for ML | Data inventory + datasheet (P1), Pandera data contract (P2), time-ordered split (P3), cleanlab label audit (P4), mechanism-specific imputation (P5), single sklearn Pipeline (P6) |
| W03 | Evaluation & Leakage | Target-leakage investigation (kept 6 ambiguous columns, evidence-based), fixed a contamination bug in the label audit, confirmed temporal/group/encoding leakage already handled, first honest test-set evaluation with bootstrap CIs and slice metrics |

Detailed, dated log of every step: [WORKLOG.md](WORKLOG.md). Dataset documentation: [DATASHEET.md](DATASHEET.md), [reports/inventory.csv](reports/inventory.csv). Specs and decisions: [specs/W02.md](specs/W02.md), [specs/W03.md](specs/W03.md).

## 6. Pipeline Status

| Stage | Status |
|---|---|
| `ingest` | ✅ done |
| `validate` | ✅ done (Pandera data contract, `src/schema.py` + 13 unit tests) |
| `split` | ✅ done (time-ordered split on `issue_d`, `src/split.py`) |
| `label_audit` | ✅ done (cleanlab confident learning, `src/label_audit.py`) |
| `features` | ✅ baseline done (mechanism-specific imputation + single `ColumnTransformer`, `src/features.py`); feature selection/engineering may deepen in later lectures |
| `train` | ✅ baseline done (one untuned `Pipeline`, `src/train.py`); hyperparameter tuning is W06 |
| `evaluate` | ✅ baseline done (recall/precision/PR-AUC/ROC-AUC + bootstrap CIs + slice metrics, `src/evaluate.py`); threshold/cost tuning is W09 |
| `serve` | ⏳ upcoming lectures (W10) |
| `monitoring` | ⏳ upcoming lectures (W11) |
