# Work Log

A running, dated record of what was done on this project, which files changed, and why.
Newest entries at the top. One section per working session; lecture work is tagged `WNN`.

Each entry lists:
- **Did** — what was done
- **Files** — files created / changed / deleted
- **Decisions** — choices made and the reason
- **Findings** — facts discovered that matter for later work
- **Next** — what comes next

---

## 2026-11-13 — W02 kickoff: lecture review, data audit, work log

**Did**
- Checked the GitHub repo and the local folder for duplicate or leftover files: local `HEAD` = `origin/main` = `e0f5bb3`, 22 tracked files, one branch (`main`). None of the 18 files deleted in the restructure (`0d659cb`) remain. Only git-ignored local extras: `data/raw/`, `.pytest_cache/`.
- Checked `data/` for duplicates: 3 distinct files; 0 duplicate rows, 0 duplicate or identical columns, 0 near-duplicates (all columns except `address`, `issue_d`, target).
- Read lecture W02 — *Data Engineering for ML* (six data problems P1–P6; CP1 deliverable: data inventory + Pandera schema + datasheet + `dvc.yaml` running validate → split → train).
- Audited the dataset against P1–P6 (see Findings). No fixes applied yet: the user will propose solutions first.
- Created this work log.

**Files**
- Added `WORKLOG.md`; linked it from `README.md` and `CLAUDE.md`.

**Decisions**
- Keep a dated work log in `WORKLOG.md` (requested by the user), in addition to the README Lecture Log (one line per lecture) and CLAUDE.md *Current state* (latest status only).

**Findings — data problems mapped to W02**
- **P1 Unrepresentative data**
  - Selective labels: only *issued* loans have outcomes; rejected applications are absent. The model can only be evaluated on applicants the old policy approved.
  - Only finished loans (`Fully Paid` / `Charged Off`) are present; `Current` loans were removed. Recent cohorts are biased: default rate by issue year is 0.12–0.17 for 2007–2013, 0.23–0.25 for 2014–2015, then drops to 0.13 for 2016 because few 2016 loans had matured.
  - Population shift over time: 60-month share goes from 0% (2007–2009) to ~30% (2015).
- **P2 Invalid data (validity / consistency)**
  - `dti`: 8 values > 100, including `9999` (sentinel) and `1622`.
  - `revol_util`: 1,167 values > 100 (max 892.3); 55 rows with `revol_bal == 0` but `revol_util > 0`.
  - `annual_inc`: 1 row ≤ 0; 65 rows > 1M.
  - `installment` disagrees with the amortisation formula by > $1 in 1,604 rows.
  - Rare categories: `home_ownership` `OTHER`/`NONE`/`ANY` (146 rows); `application_type` `JOINT`/`DIRECT_PAY` (711 rows).
  - Text inconsistency: `emp_title` has 173,105 raw values but 149,260 after `strip().lower()`; `title` matches `purpose` in only 51.8% of rows.
  - Passed: `earliest_cr_line ≤ issue_d`, `open_acc ≤ total_acc`, `mort_acc ≤ total_acc`, `pub_rec_bankruptcies ≤ pub_rec`, `grade == sub_grade[0]`.
- **Leakage in `address` (critical)**: addresses are synthetic; the zip code takes only 10 values, and 3 zips have a 100% default rate and 3 have 0%. `address` is already excluded from x (W01, as PII), and the contract must enforce that it never enters x.
- **P3 Duplicates across splits**: 0 exact and 0 near-duplicate rows. No borrower id exists, so group splitting is impossible; split by time on `issue_d`.
- **P4 Noisy labels**: `loan_status` comes from Lending Club's system, not from annotators, so Cohen's κ does not apply; confident learning (cleanlab) does.
- **P5 Missing values** (default rate when missing vs present; overall 0.196):
  - `mort_acc` 9.54% (0.147 vs 0.201)
  - `emp_title` 5.79% (0.259 vs 0.192)
  - `emp_length` 4.62% (0.275 vs 0.192)
  - `title` 0.44%, `pub_rec_bankruptcies` 0.14%, `revol_util` 0.07%
  - Missingness is informative, so missing-indicator columns are needed.
- **P6 Training–serving skew**: formatting quirks must be handled identically in training and serving (`term` leading space, `emp_length` strings, date strings `%b-%Y`). The lecture's own Lending Club example sets t₀ = *application submitted*, while W01 set t₀ = loan issuance (`issue_d`); this needs a decision.

**Next**
- The user proposes solutions per problem; review them, then implement the agreed W02 deliverables.

---

## 2026-11-12 — W01: problem framing + project restructure

**Did**
- Restructured the repo into an MLOps layout for the Lending Club dataset (`0d659cb`); removed the previous project's notebooks, reports and models.
- W01 six-field problem statement in README and notebook; switched all files to English (`eea2251`).
- Kaggle ingestion (`src/ingest.py`), 8 config-driven validation rules (`src/validate.py`, `params.yaml`) and 8 unit tests.
- Added `CLAUDE.md` with project guidance and context-preservation rules (`265d984`, `e0f5bb3`).

**Decisions**
- Positive class y=1 = `Charged Off`; accuracy is not a valid metric.
- t₀ = loan issuance; `issue_d` used for time-ordered splitting only.
- Excluded from x: `loan_status`, `address` (PII), `emp_title`, `title`.
- Initial goal: Recall ≥ 0.70 on `Charged Off` while rejecting ≤ 30% of good borrowers.
