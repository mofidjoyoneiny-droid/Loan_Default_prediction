# Datasheet — Lending Club Loan Dataset

Following the structure of Gebru, T., et al. (2021). *Datasheets for datasets*.
Communications of the ACM, 64(12). Sources are listed in detail in
[reports/inventory.csv](reports/inventory.csv).

## Motivation

- **Why was it created?** Lending Club published it to disclose the loans it
  issued. We use it to predict, at the moment a loan is issued, whether it
  will later be charged off.
- **Who created it?** Lending Club (the lender); republished on Kaggle by
  user `gabrielsantello` as `lending-club-loan-preprocessed-dataset`.

## Composition

- 396,030 rows, 27 columns, one row per **issued** loan. No duplicate rows.
- Target `loan_status`: `Fully Paid` 80.4% / `Charged Off` 19.6%. Positive
  class (y = 1) is `Charged Off`.
- **The sample is not the population of applicants.** Only loans Lending
  Club approved appear — rejected applications are absent entirely, and they
  have no outcome even where published elsewhere (selective labels,
  Lakkaraju et al., 2017). A model trained here can only be evaluated on
  applicants who resemble people the old policy already approved; it says
  nothing about applicants that policy would have rejected.
- **Survivorship bias.** Only loans that reached a final state
  (`Fully Paid` / `Charged Off`) are included; loans still `Current` at
  export time were dropped. Loans issued close to the end of the collection
  window (2016) are under-represented among `Charged Off` because many had
  not yet had time to default: observed default rate by issue year is
  0.12–0.17 for 2007–2013, rises to 0.23–0.25 for 2014–2015, then **drops to
  0.13 for 2016** — a collection artefact, not a real improvement in credit
  quality.
- **Population drift.** The mix of loans changes over the collection window,
  e.g. the share of 60-month loans rises from 0% (2007–2009) to ~30% (2015).
- `address` is synthetic test data, not real addresses: the zip code takes
  only 10 distinct values, and default rate by zip ranges from 0% to 100%
  (3 zips each). This is a direct target leak if used as a feature, on top of
  being personally identifiable information. **`address` must never enter
  `x`** — enforced by `src/schema.py` and again in `src/features.py`.
- Known collection change: `mort_acc` is missing for 100% of loans issued
  before 2012 and ~0% from 2013 onward — the field was not collected
  consistently in the earlier years (see `WORKLOG.md`, 2026-11-13).

## Collection process

- No borrower identifier is included, so group-based splitting (lecture P3)
  is impossible; rows are split by `issue_d` instead (`src/split.py`).
- `issue_d` (loan issuance) is used only to order the data in time; it is not
  a feature, since at prediction time we would not yet have issued the loan.

## Preprocessing

- No cleaning is applied before `src/ingest.py` downloads the two CSVs
  as-is. All cleaning (invalid-value coercion, imputation, encoding) happens
  downstream in `src/schema.py` / `src/features.py`, and is itself recorded
  in `reports/validation_report.json`.

## Leakage check (W03)

Six columns — `open_acc`, `total_acc`, `revol_bal`, `revol_util`, `pub_rec`,
`pub_rec_bankruptcies` — are described only as values "currently in the
borrower's credit file", with no explicit "at application" wording and no
credit-pull-date column to check against directly. This matches the W03
lecture's own warning example almost exactly (a feature computed from a
later export date, that looks like a normal credit-file field).

**Investigated, not assumed.** If these were snapshotted at one fixed later
export date (rather than at loan origination), older loans would have had
more years to accumulate additional accounts, so they should show *higher*
`open_acc`/`total_acc` than newer loans. The real data shows the opposite:

| issue year | `open_acc` | `total_acc` |
|---|---|---|
| 2007 | 9.19 | 18.90 |
| 2012 | 10.60 | 23.49 |
| 2016 | **12.00** | **26.38** |

Newer loans have higher values, consistent with a secular credit-market
trend captured at origination — not with a later, shared export date. A web
search found other practitioners treat this dataset family's leakage risk
seriously in general, but nothing specifically condemning these six
columns. **Decision: keep all six columns as features** (specs/W03.md has
the full reasoning); revisit if later explainability work (W07) shows
suspicious behaviour.

## Uses

- Suitable for: predicting default risk among loans **similar to ones
  Lending Club already approved**, over the 2007–2016 period.
- Not suitable for: deciding whether to approve a new applicant from
  scratch (the rejected population is absent) or in isolation, for any
  regulatory or individualised credit decision.

## Distribution / Maintenance

- Static Kaggle snapshot; not updated. `src/ingest.py` re-downloads it via
  `kagglehub` (public, no credentials) and skips the download if the files
  are already present. The project itself never commits the data
  (`data/` is git-ignored).
