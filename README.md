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
│   ├── split.py          # time-ordered train/validation/test split — W02 P3, W04
│   ├── label_audit.py    # cleanlab confident learning — W02, P4
│   ├── features.py       # computes x using only data available up to t0; imputation — W02, P5/P6
│   ├── train.py          # fits the baseline Pipeline + bitwise repeatability check — W04
│   ├── evaluate.py       # test: metrics + CIs + slices (W03); validation: multi-seed report (W04)
│   ├── seed.py           # seeds every RNG; checks PYTHONHASHSEED — W04
│   ├── tolerance.py      # mean ± std over seeds, comparisons within eps — W04
│   ├── run_id.py         # Run ID = code · data · params · environment hashes — W04
│   ├── tracking.py       # logs every run (params, metrics, artifacts, Run ID) to MLflow — W04
│   ├── gate.py           # candidate vs production decision, within eps — W04
│   ├── utils.py          # params loader, hashing, JSON helpers
│   └── serve/            # FastAPI app (/predict, /explain) + Dockerfile
├── monitoring/           # drift reports, retraining trigger
├── tests/                # unit tests run by CI
├── scripts/              # repro.sh, diagnose.sh, setup_dvc.sh, run.ps1 (Windows host) — W04
├── .github/workflows/    # CI (image build + tests) and CT (pipeline + gate) — W04
├── notebooks/            # project notebook, organised by lecture
├── reports/              # inventory, metrics, slice/validation/split/label-audit summaries, test-eval log
├── specs/                # per-lecture specs for work spanning more than one session
├── dvc.yaml              # pipeline: ingest → validate → split → label_audit → features → train → multiseed → gate → evaluate
├── Dockerfile            # the declared environment (Python 3.12, hashed lock file, PYTHONHASHSEED) — W04
├── Makefile              # one-command entry points (test, repro, diagnose, promote, docker-*) — W04
├── requirements.txt      # direct dependencies (input to the lock)
├── requirements.lock     # every package pinned with hashes, Python 3.12 Linux — W04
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

### With Docker (the declared environment, W04)
The reference environment is the project image (Python 3.12 + `requirements.lock`). Results are
reproducible bitwise inside it; outside it they are only expected to agree within the tolerance ε
in `params.yaml`.
```powershell
.\scripts\run.ps1 test        # build the image, run the unit tests inside it
.\scripts\run.ps1 repro       # whole pipeline inside the image, outputs written to this folder
.\scripts\run.ps1 diagnose    # environment / data / code fingerprint (compare two machines)
```
On Linux/macOS (or in CI) the same targets are `make docker-test`, `make docker-repro`, `make diagnose`.
Every result carries a **Run ID** (`git commit · data md5 · params hash · environment hash`),
saved in the reports and logged with MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

### Locally, stage by stage
```bash
git clone https://github.com/mofidjoyoneiny-droid/Loan_Default_prediction.git
cd Loan_Default_prediction
pip install -r requirements.txt   # loose versions; the exact ones are in requirements.lock

python -m src.ingest                       # download data from Kaggle
python -X utf8 -m src.validate             # Pandera contract + rules (known, handled issues accepted via params.yaml)
python -X utf8 -m src.split                # time-ordered train / validation / test split
python -X utf8 -m src.label_audit          # cleanlab confident learning -> reports/label_audit_summary.json
python -X utf8 -m src.features             # build x, y (coerces contract-flagged invalid values to NaN)
python -X utf8 -m src.train                # fit on train + bitwise check -> models/model.joblib, reports/train_check.json
python -X utf8 -m src.evaluate --multiseed # 5 seeds on VALIDATION -> reports/multiseed_metrics.json
python -X utf8 -m src.gate                 # candidate vs production within eps -> reports/gate_decision.json
python -X utf8 -m src.evaluate             # score the model on the TEST split once -> reports/metrics.json
pytest tests                               # unit tests

dvc repro                                  # the whole pipeline with one command (W04)
```
Set `PYTHONHASHSEED=42` before starting Python for a fully reproducible local run (the image and
Makefile do this for you).

---

## 5. Lecture Log

| Week | Lecture | Applied to the project |
|---|---|---|
| W01 | The ML Project Lifecycle | Six-field problem statement, repository structure, data ingestion and validation |
| W02 | Data Engineering for ML | Data inventory + datasheet (P1), Pandera data contract (P2), time-ordered split (P3), cleanlab label audit (P4), mechanism-specific imputation (P5), single sklearn Pipeline (P6) |
| W03 | Evaluation & Leakage | Target-leakage investigation (kept 6 ambiguous columns, evidence-based), fixed a contamination bug in the label audit, confirmed temporal/group/encoding leakage already handled, first honest test-set evaluation with bootstrap CIs and slice metrics |
| W04 | Reproducible Workflows | Docker image + hashed lock file (Python 3.12), time-ordered validation split, `dvc repro` runs end to end (accepted known contract issues), seeds + PYTHONHASHSEED, bitwise repeatability check, 5-seed validation report with ε fixed in advance, Run ID, MLflow tracking, production gate, Makefile/scripts, GitHub Actions CI + CT |

Detailed, dated log of every step: [WORKLOG.md](WORKLOG.md). Dataset documentation: [DATASHEET.md](DATASHEET.md), [reports/inventory.csv](reports/inventory.csv). Specs and decisions: [specs/W02.md](specs/W02.md), [specs/W03.md](specs/W03.md).

## 6. Pipeline Status

| Stage | Status |
|---|---|
| `ingest` | ✅ done |
| `validate` | ✅ done (Pandera data contract, `src/schema.py` + 13 unit tests) |
| `split` | ✅ done (time-ordered train/validation/test split on `issue_d`, `src/split.py`) |
| `label_audit` | ✅ done (cleanlab confident learning, `src/label_audit.py`) |
| `features` | ✅ baseline done (mechanism-specific imputation + single `ColumnTransformer`, `src/features.py`); feature selection/engineering may deepen in later lectures |
| `train` | ✅ baseline done (one untuned `Pipeline`, `src/train.py`) + bitwise repeatability check (W04); hyperparameter tuning is W06 |
| `multiseed` | ✅ done (5 bootstrap seeds on the validation split, mean ± std vs ε, `src/evaluate.py --multiseed`) — W04 |
| `gate` | ✅ done (candidate vs production within ε, `src/gate.py`) — W04 |
| `evaluate` | ✅ baseline done (recall/precision/PR-AUC/ROC-AUC + bootstrap CIs + slice metrics, `src/evaluate.py`); threshold/cost tuning is W09 |
| `serve` | ⏳ upcoming lectures (W10) |
| `monitoring` | ⏳ upcoming lectures (W11) |
