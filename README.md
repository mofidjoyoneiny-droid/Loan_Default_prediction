# Student Dropout Early Warning

## Six-field statement
| Field | Value |
|---|---|
| Input x | Loan amount, interest rate, installment, grade/sub-grade, annual income, employment length, home ownership, and DTI ratio|
| Output y |$y \in \{0, 1\}$ (loan_status: Charged Off / Default = 1, Fully Paid = 0) and risk probability $P(y=1 \mid \mathbf{x})$|
| Prediction time t0 | Loan origination time (application evaluation, before issuing funds). |
| Decision | Approve loan, decline, or offer modified terms (higher interest rate / smaller amount) |
| Metric | ROC-AUC, PR-AUC, and F1/Recall on default class due to class imbalance |
| Constraints | Credit regulations (fair lending compliance), model explainability (SHAP), and latency. |

%%writefile README.md
# Loan Default Risk Prediction (End-to-End MLOps Pipeline)

## 1. Project Overview & Executive Summary
This repository contains a production-grade machine learning pipeline to predict loan default risks using the Lending Club dataset. The objective is to automate credit underwriting at application time ($t_0$), enabling risk-calibrated credit decisions that minimize financial default losses while maintaining regulatory compliance, fairness, and low latency.

---

## 2. Six-Field Machine Learning Canvas
| Field | Specification |
| :--- | :--- |
| **Input $\mathbf{x}$** | Applicant financial profile at origination: annual income, debt-to-income (DTI) ratio, revolving credit utilization, verified loan details, and historical bureau attributes. |
| **Output $\mathbf{y}$** | Binary risk classification $y \in \{0, 1\}$ ($1$ = Charged Off / Default, $0$ = Fully Paid) along with a calibrated default risk score $P(y = 1 \mid \mathbf{x})$. |
| **Prediction time $t_0$** | Instant of credit underwriting prior to loan approval and capital disbursement (strict anti-leakage boundary). |
| **Decision** | Automated tri-tier policy: instant approval for low risk, adverse rejection for high risk, and manual underwriting review/counter-offers for intermediate risk. |
| **Metric** | ROC-AUC, PR-AUC, and Recall on the minority class (`Charged Off`), combined with Brier score for probability calibration. |
| **Constraints** | Adverse action explainability (via SHAP values), demographic fairness auditing, and low inference latency (<100 ms). |

---

## 3. Repository Architecture
The repository adheres to production MLOps engineering standards:

```text
project/
├── data/              # Tracked by DVC (excluded from Git versioning)
├── src/
│   ├── ingest.py      # Automated data extraction and remote batch loading
│   ├── validate.py    # Schema validation and data integrity assertion rules
│   ├── features.py    # Feature engineering constrained strictly to t0 features
│   ├── train.py       # Model training with XGBoost and MLflow experiment tracking
│   ├── evaluate.py    # Performance metrics, probability calibration, and fairness audits
│   └── serve/         # Real-time inference service (FastAPI + Dockerfile)
│       ├── main.py    # API endpoints (/predict, /explain)
│       └── Dockerfile # Container definition for reproducible deployment
├── monitoring/        # Data drift detection and automatic retraining triggers
├── tests/             # Unit and integration tests executed by CI/CD
├── dvc.yaml           # End-to-end reproducible pipeline definition
├── params.yaml        # Centralized configuration and hyperparameter repository
└── README.md          # Project specification and reproducibility guide
