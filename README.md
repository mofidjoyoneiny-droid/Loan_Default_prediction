# Loan Default Risk Prediction (End-to-End MLOps Pipeline)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mofidjoyoneiny-droid/Loan_Default_prediction/blob/main/Loan_Default_Colab_Pipeline.ipynb)

## 1. Project Overview & Executive Summary
This repository contains a production-grade machine learning pipeline to predict loan default risks under asymmetric financial misclassification costs. The objective is to automate credit underwriting at application time ($t_0$), enabling risk-calibrated credit decisions that minimize financial default losses while maintaining regulatory compliance, fairness, and low latency.

---

## 2. Six-Field Machine Learning Canvas
| Field | Specification |
| :--- | :--- |
| **Input $\mathbf{x}$** | Applicant financial profile at origination: annual income, debt-to-income (DTI) ratio, revolving credit utilization, verified loan details, collateral valuations (LTV), and historical bureau attributes. |
| **Output $\mathbf{y}$** | Binary risk classification $y \in \{0, 1\}$ ($1$ = Charged Off / Default, $0$ = Fully Paid) along with a calibrated default risk score $P(y = 1 \mid \mathbf{x})$. |
| **Prediction time $t_0$** | Instant of credit underwriting prior to loan approval and capital disbursement (strict anti-leakage boundary). |
| **Decision** | Automated tri-tier policy: instant approval for low risk, adverse rejection for high risk, and manual underwriting review/counter-offers for intermediate risk. |
| **Metric** | ROC-AUC, PR-AUC, and Defaulter Recall under cost-optimal cutoff ($\theta^* \approx 0.28$), combined with Brier score and Total Misclassification Cost ($C_{\text{FN}} / C_{\text{FP}} = 5$). |
| **Constraints** | Adverse action explainability (via SHAP / TreeSHAP values for Basel & FCRA compliance), demographic fairness auditing, and low inference latency (<100 ms). |

---

## 3. Deliverables & Milestone Roadmap
- [x] **W01:** Framing Pack & Repository Architecture
- [x] **W02:** Literature Pack (`W02_GroupXX_LiteraturePack.pdf`, `W02_Literature_Pack.md`, `references.bib`)
- [ ] **W03:** Synthesis & Gap Analysis Table
- [ ] **W04:** DVC Pipeline Integration (`dvc repro`)
- [ ] **W05:** Exploratory Data Analysis & Feature Engineering
- [ ] **W06:** Baselines vs. Cost-Sensitive XGBoost Benchmark
- [ ] **W07:** Model Explainability with SHAP & Deployment Serving API

---

## 4. Repository Architecture
The repository adheres to production MLOps engineering standards:

```text
project/
├── data/                             # Tracked by DVC (excluded from Git versioning)
├── src/
│   ├── ingest.py                     # Automated data extraction and remote batch loading
│   ├── validate.py                   # Schema validation and data integrity assertion rules
│   ├── features.py                   # Feature engineering constrained strictly to t0 features
│   ├── train.py                      # Model training with XGBoost and MLflow experiment tracking
│   ├── evaluate.py                   # Performance metrics, probability calibration, and fairness audits
│   └── serve/                        # Real-time inference service (FastAPI + Dockerfile)
│       ├── main.py                   # API endpoints (/predict, /explain)
│       └── Dockerfile                # Container definition for reproducible deployment
├── monitoring/                       # Data drift detection and automatic retraining triggers
├── tests/                            # Unit and integration tests executed by CI/CD
├── dvc.yaml                          # End-to-end reproducible pipeline definition
├── params.yaml                       # Centralized configuration and hyperparameter repository
├── W02_GroupXX_LiteraturePack.pdf    # Standalone 4-page academic literature pack deliverable
├── W02_Literature_Pack.md            # Full markdown text of literature search and extraction forms
├── references.bib                    # Verified BibTeX library of the 15 audited studies
├── generate_w02_pdf.py               # Compilation script for the academic deliverable
└── README.md                         # Project specification and reproducibility guide
```
