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

## How to reproduce
(to be completed in W04: dvc repro)
