# Lending Club Accepted Loans Datasheet
## 1. Motivation
* **Source:** Lending Club accepted loans dataset (2007–2018).
* **Objective:** Predict borrower default risk at application time ($t_0$) before loan funding.

## 2. Composition & Selection Bias
* **Target:** $0 = 	ext{Fully Paid}$, $1 = 	ext{Charged Off / Default}$.
* **Selective Labels Problem:** The dataset contains historical records of funded loans only. Applicants rejected by the previous underwriting policy have no repayment observations ($y$ is unobserved).
* **Limitations:** Evaluation metrics reflect performance on approved candidates and cannot be generalized to the entire applicant population without rejection inference.

## 3. Pre-funding Temporal Boundary ($t_0$)
* All features must be observable prior to loan disbursement. Post-funding variables (such as recoveries, collection fees, and total payments) are strictly excluded.
