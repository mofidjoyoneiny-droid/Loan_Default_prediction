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

## 2026-11-29 — W04 (part 2): verified inside Docker — W04 done

**Did**
- Docker Desktop installed by the user (needed WSL: `wsl --install` as
  admin + reboot; then Docker Desktop restarted to create its engine).
- First GitHub Actions run on 76ab898: CI (image build + 48 tests) and CT
  (full pipeline in the image + reproducibility check) both green.
- Local image build: failed twice on the slow/flaky connection (pip read
  timeouts, then no DNS at all). Added a BuildKit pip cache mount so a
  failed build resumes, longer pip timeout/retries; rebuilt in 4.5 min.
  48/48 tests pass inside the image (Python 3.12.16).
- `.\scripts\run.ps1 dvc-setup`: `dvc init`, local remote, full
  `dvc repro` from a fresh Kaggle download (all 9 stages, 4 min),
  `dvc push` (9 files). Fixed an overlapping-outputs error in `dvc.yaml`
  first (`features` owned all of `data/processed/`).
- Reran multi-seed inside the image → bitwise identical to the first run.
  Compared with the committed host result → within eps.
- Re-promoted production from inside the image.

**Files**
- New: `.dvc/config`, `.dvc/.gitignore`, `.dvcignore`, `dvc.lock`
- Changed: `Dockerfile`, `dvc.yaml`, `scripts/run.ps1`, `specs/W04.md`,
  `CLAUDE.md`, all `reports/*` produced by the pipeline (now from the image)

**Decisions**
- Production reference = result produced in the declared environment (the
  image), not on the host. Old host record stays in git history.
- `.dvc/config` stays empty (committed); the local remote lives in
  `.dvc/config.local` (per machine, not committed).

**Findings**
- Same environment → bitwise identical (multi-seed rerun, train check).
  Different environment (host 3.14 vs image 3.12) → tiny differences:
  validation recall 0.793580 vs 0.793674 (|diff| 0.00009 ≪ eps 0.02);
  cleanlab flagged 122,760 vs 122,734. Test metrics identical to 4 dp
  (recall 0.7951, PR-AUC 0.3764).
- Raw data md5 `ea0607df…` identical on the host and in a fresh Kaggle
  download → the Kaggle snapshot has not changed.
- `reports/test_eval_log.json` now lists 3 model hashes: W03's, the W04
  host fit and the W04 image fit (same specification, different pickle
  bytes per environment). None was chosen from test results.

**Next**
- W05 — Training deep nets (waiting for the lecture).

---

## 2026-11-29 — W04 (part 1): reproducible workflows

**Did**
- Read lecture W04 (*Reproducible Workflows*, 36 slides) and the
  instructor's 20-item reference outline (confirmed by the user as the
  official deliverable). Audited the repo against the slide-31 checklist —
  see `specs/W04.md` (DVC was never initialised; requirements unpinned;
  `dvc repro` stopped at `validate`; no seeds report, ε, Run ID or tracking).
- Implemented everything that does not need Docker running: validation
  split, accepted known contract failures, seed/tolerance/run_id/tracking/
  gate modules, bitwise check in train, multi-seed report on validation,
  `multiseed` + `gate` dvc stages, `requirements.lock`, root `Dockerfile`,
  Makefile, `scripts/`, GitHub Actions CI + CT, README, notebook W04
  section (cells run locally, all pass).

**Files**
- New: `src/seed.py`, `src/tolerance.py`, `src/run_id.py`, `src/tracking.py`,
  `src/gate.py`, `tests/test_reproducibility.py`, `requirements.lock`,
  `Dockerfile`, `.dockerignore`, `.gitattributes`, `Makefile`,
  `scripts/{repro.sh,diagnose.sh,setup_dvc.sh,run.ps1,compare_to_committed.py}`,
  `.github/workflows/ci.yml`, `specs/W04.md`, `reports/{train_check,
  multiseed_metrics,gate_decision,production}.json`
- Changed: `params.yaml`, `dvc.yaml`, `src/{split,validate,train,evaluate,utils}.py`,
  `src/serve/Dockerfile`, `tests/{test_split,test_validate}.py`, `.gitignore`,
  `README.md`, notebook, `reports/{metrics.json,slice_metrics.csv,
  split_summary.json,validation_report.json,test_eval_log.json}`

**Decisions** (full log in `specs/W04.md`)
- Docker (python:3.12-slim + hashed lock) is the declared environment; local
  Python 3.14 and Colab only agree within ε. Lock compiled with `uv` for
  Python 3.12 / manylinux since Docker was not installed yet.
- Validation = rows between the 70% and 80% `issue_d` quantiles (32,230
  rows, Feb–May 2015); test rows unchanged (78,417).
- `validate` accepts the 3 known contract failures (exact max counts) and
  fails on anything new → `dvc repro` can run end to end.
- Multi-seed = bootstrap resample of train rows per seed (lbfgs LR is
  deterministic, its seed alone changes nothing).
- ε fixed before the first multi-seed run: recall 0.02, PR-AUC 0.01.
- Gate: primary recall, guard PR-AUC; promote / equivalent / reject;
  production replaced only with `--promote`.
- MLflow with a local SQLite store (falls back to `mlartifacts/runs.jsonl`
  where MLflow isn't installed, e.g. local 3.14).

**Findings**
- Bitwise check passes: same seed twice → byte-identical coefficients and
  probabilities. Different bootstrap seeds → different models.
- Validation, 5 seeds: recall 0.794 ± 0.002, precision 0.362 ± 0.001,
  PR-AUC 0.450 ± 0.001, ROC-AUC 0.712 ± 0.000 — seed spread is ~10x below ε.
- Test (model now fit on the smaller train part, first time a 2nd model
  version is scored on test — not chosen from test results): recall 0.795,
  precision 0.286, PR-AUC 0.376, ROC-AUC 0.716 — same as W03 within noise.
- Docker Desktop install failed on the user's machine: Windows feature
  "Virtual Machine Platform" not enabled (needs an all-users / admin install).

**Next**
- Once Docker works: `.\scripts\run.ps1 test`, `.\scripts\run.ps1 repro`,
  `.\scripts\run.ps1 dvc-setup` (commits `.dvc/` + `dvc.lock`), then
  re-promote production from inside the image and commit; check the
  GitHub Actions run.

---

## 2026-11-29 — Colab clone failure: repo was private

**Did**
- Diagnosed the notebook's setup cell failing on Colab with
  `could not read Username for 'https://github.com'`. An anonymous request
  to the repo URL returned HTTP 404: the GitHub repo was **private**, so an
  unauthenticated `git clone` cannot work. Not a network hiccup.
- Kept the setup cell's more robust clone logic (real git output, removes a
  broken non-git folder, fails fast with `GIT_TERMINAL_PROMPT=0`) and
  corrected its error message to point at repo visibility first.
  Stripped saved outputs from the notebook.

**Files**
- `notebooks/Loan_Default_Prediction.ipynb` (setup cell only)

**Decisions**
- User chose to make the repo **public** (rather than cloning with a token
  from Colab Secrets). The notebook and `src.ingest` assume a public repo.

**Next**
- W04 — Reproducible workflows (waiting for the lecture).

---

## 2026-11-16 — W03: leakage audit, contamination fix, first honest evaluation

**Did**
- Read lecture W03 (*Evaluation & Leakage*, 35 slides: five leakage
  mechanisms, four causes of over-optimism, slice evaluation). Mapped each
  mechanism to the project; user asked for problems first (same W02
  workflow), proposed deleting the suspect columns for the target-leakage
  risk, then delegated the slice-evaluation design to lecture + judgment.
  Full checklist and results: `specs/W03.md`.
- **Target leakage:** audited every column against t0 = `issue_d`; the
  dataset already excludes post-origination fields. Flagged one residual
  risk: `open_acc`/`total_acc`/`revol_bal`/`revol_util`/`pub_rec`/
  `pub_rec_bankruptcies` are described only as "currently in the borrower's
  credit file" (ambiguous timing, no credit-pull-date column). Before
  applying the user's proposed fix (delete them), tested it: if these were
  a later, shared snapshot, older loans should show *higher* values (more
  years to accumulate) — the real data shows the opposite (`open_acc`
  9.19→12.00, `total_acc` 18.90→26.38 from 2007 to 2016), consistent with
  origination-time capture. A web search found the general leakage risk on
  this dataset family is well known, but nothing specific against these
  columns. Presented the evidence; user agreed to keep all six columns.
  Documented in `DATASHEET.md` §Leakage check.
- **Contamination (real bug found):** `src/label_audit.py` fit
  `build_preprocessor` on the whole dataset (`fit_transform(X)`) *before*
  `cross_val_predict`, so the imputer/scaler/encoder saw test-period rows
  before any fold was scored — exactly the lecture's slide 11-12 mistake.
  Fixed by wrapping the preprocessor and classifier in one `Pipeline`
  passed to `cross_val_predict`. Re-ran on real data: 122,760/396,030
  flagged (31.0%) vs. 122,831 (31.0%) before — negligible change, as
  expected (the fix is about correctness, not this particular number).
  `src/train.py` never had this bug (it already builds features from the
  train split only, then fits one Pipeline).
- **Temporal / group / encoding leakage:** audited, all already handled by
  W02 (`src/split.py`'s time split; no borrower id; `OneHotEncoder` only,
  no target encoding anywhere). No code changes — documented as
  cross-references in `specs/W03.md` and the notebook.
- **First honest evaluation — new `src/evaluate.py`:** loads the test
  split via `src.split.time_split` (same split as training), scores the
  frozen `models/model.joblib` exactly once, reports recall / precision /
  PR-AUC / ROC-AUC with bootstrap 95% CIs (1,000 resamples), and per-slice
  metrics for `grade`, `home_ownership`, `purpose`, `verification_status`,
  `issue_year` (chosen from domain knowledge before looking at any result,
  per the lecture's own rule), each with `n`/`n_pos` and a `small_n` flag.
  Threshold is the sklearn default 0.5 (not tuned — no validation set yet,
  W09). Every run appends `reports/test_eval_log.json` (timestamp + a hash
  of `model.joblib`) and reports how many *distinct* model versions have
  ever been scored against the test set — the infrastructure for enforcing
  the "golden rule" (W03 slide 27) going forward.
- Ran it on real data: recall 0.791 [0.784, 0.797], precision 0.290
  [0.286, 0.295], PR-AUC 0.381, ROC-AUC 0.719 — recall beats the W01 goal
  (≥ 0.70) at face value. **Slice finding:** recall collapses to 0.02 for
  grade A and saturates near 1.0 for grades E–G; the model is mostly
  re-deriving Lending Club's own risk grade rather than adding independent
  signal. `issue_year` slices (2015 vs. 2016) are close (0.80 vs. 0.77), so
  the test period itself looks stable — no obvious distribution-shift
  symptom found there.
- 7 new tests (`tests/test_evaluate.py`, `tests/test_label_audit.py`); 29
  total, all passing.
- Notebook: added a `# W03 — Evaluation & Leakage` section (cells
  `W03.1`–`W03.5` + summary), TOC updated to ✅.
- Updated README (Lecture Log, Pipeline Status, Repository Structure, How
  to Reproduce), `CLAUDE.md` (Commands, Architecture, Data facts that
  matter, Current state), `DATASHEET.md`.

**Files**
- Added: `src/evaluate.py`, `specs/W03.md`, `tests/test_evaluate.py`,
  `tests/test_label_audit.py`.
- Changed: `src/label_audit.py` (contamination fix), `params.yaml`,
  `dvc.yaml`, `DATASHEET.md`, `notebooks/Loan_Default_Prediction.ipynb`,
  `README.md`, `CLAUDE.md`.

**Decisions**
- Kept `open_acc`/`total_acc`/`revol_bal`/`revol_util`/`pub_rec`/
  `pub_rec_bankruptcies` as features — tested the leakage hypothesis
  empirically before accepting the user's proposed deletion, found no
  supporting evidence, and the user agreed once shown the trend.
- Evaluation threshold is 0.5 (sklearn default), explicitly labelled as
  not tuned, since the project has no separate validation set yet;
  threshold/cost tuning is W09's job, not this lecture's.
- `reports/test_eval_log.json` is committed to git directly, not declared
  as a `dvc.yaml` output, because it must accumulate across runs rather
  than be overwritten on `dvc repro`.
- Slice columns (`grade`, `home_ownership`, `purpose`,
  `verification_status`, `issue_year`) are operational/diagnostic slices
  for this lecture, not a fairness audit on protected attributes — that is
  explicitly W08's job.

**Next**
- W04 — Reproducible workflows (waiting for the lecture). Carry forward
  the grade-driven-recall finding for W07 (explainability) / W09
  (calibration); keep watching the `mort_acc` time-split risk from W02.

---

## 2026-11-13 — W02 implementation: all six problems fixed, CP1 done

**Did**
- User proposed a solution per problem (P1–P6); reviewed each against the
  audit below, corrected three (P1's rebalancing idea, P3's group split,
  P6's feature store — see Decisions), confirmed the other three, then
  implemented all six. Full checklist and results: `specs/W02.md`.
- **P1:** `DATASHEET.md` (Gebru et al. structure) + `reports/inventory.csv`,
  documenting selective labels and survivorship bias explicitly; no
  rebalancing source (rejected applications have no outcome).
- **P2:** `src/schema.py` — a Pandera `DataFrameSchema` (`RAW_SCHEMA`) with
  types, nullability, categorical `isin`, numeric ranges and 5 row-level
  consistency checks; wired into `src/validate.py` as the `data_contract`
  rule (replaced the old `non_negative`/`value_ranges`/`allowed_values`
  rules). Verified against the real data: catches exactly the 1,176 invalid
  values found in the audit (8 `dti` sentinels, 1,167 `revol_util` > 100%, 1
  `annual_inc` ≤ 0), 0 false positives. `installment_mismatch_count` added
  as an informational-only check (1,604 rows, never fails the batch).
- **P3:** `src/split.py` — time-ordered split on `issue_d` (80/20 by month
  boundary, not by row), since there is no borrower id and 0 duplicates
  exist. Verified: cutoff 2015-05-01, train 317,613 / test 78,417, 0
  id overlap.
- **P4:** `src/label_audit.py` — cleanlab confident learning:
  `cross_val_predict` (5-fold, out-of-sample) with a baseline
  `LogisticRegression`, then `find_label_issues`. Verified: 122,831/396,030
  rows flagged (31.0%). Inspected the top 8: mostly grade-A loans that
  defaulted and grade-F/G loans that were repaid — real, surprising
  outcomes, not labeling errors (documented clearly, since 31% is far above
  a normal annotation-noise rate and could be misread).
- **P5:** mechanism-specific imputation inside `src/features.py`'s
  `ColumnTransformer`: `mort_acc`/`emp_length_years` → median + missing
  indicator (MAR/MNAR); `dti`/`revol_util`/`pub_rec_bankruptcies` → median
  (near-MCAR once P2's invalid values are coerced to NaN); `annual_inc`,
  `revol_bal` → median + log1p + scale (right-skewed). Verified: 0 NaN in
  the transformed output.
- **P6:** `build_preprocessor` (`ColumnTransformer`) wrapped with the
  classifier in one `sklearn.Pipeline` in `src/train.py`; no feature store
  (one model, batch predictions — lecture slide 31 says not to build one
  yet). `src/features.build_features` selects x by an **allow-list**, not a
  drop-list — the structural guard against `address` or any other forbidden
  column reaching the model.
- Added `specs/W02.md` (goal, requirements, decisions log, acceptance
  checks). Updated `dvc.yaml` (`validate → split → label_audit → features →
  train`, with a note that `validate` fails by design on this snapshot, so
  `dvc repro` currently stops there), `params.yaml` (new `split:`,
  `label_audit:` sections; rewritten `features:`), `requirements.txt`
  (+pandera, +cleanlab — both already usable on local Python 3.14).
- 13 new/replacement tests (`test_schema.py`, `test_split.py`,
  `test_features.py`, rewritten `test_validate.py`); 22 total, all passing.
- Notebook: replaced the W02 placeholder with 13 cells (`W02.1`–`W02.6` +
  intro + summary), TOC updated to ✅.
- Updated README (Lecture Log, Pipeline Status, Repository Structure, How
  to Reproduce) and `CLAUDE.md` (Commands, Architecture, Data facts that
  matter, Current state).

**Files**
- Added: `DATASHEET.md`, `reports/inventory.csv`, `src/schema.py`,
  `src/split.py`, `src/label_audit.py`, `specs/W02.md`,
  `tests/test_schema.py`, `tests/test_split.py`, `tests/test_features.py`.
- Changed: `src/validate.py`, `src/features.py`, `src/train.py`,
  `params.yaml`, `dvc.yaml`, `requirements.txt`, `.gitignore`,
  `tests/test_validate.py`, `notebooks/Loan_Default_Prediction.ipynb`,
  `README.md`, `CLAUDE.md`.

**Decisions**
- Corrected the user's P1 proposal: no external source can rebalance this
  data, because Lending Club's rejected applications have no outcome at
  all; a scope statement (datasheet) is the fix, not more data.
- Corrected P3: a group split needs a borrower id, which does not exist
  here (and 0 duplicates were found anyway) — used a time-ordered split
  instead.
- Corrected P6: a feature store is not needed for one model with batch
  predictions (the lecture's own guidance); used one `sklearn.Pipeline`.
- `split_ids.csv` and `label_issues.csv` are row-level (8.9 MB / similar)
  and fully regenerable from the raw data + `params.yaml` — kept in
  git-ignored `data/processed/`, not committed; only their small JSON
  summaries are committed to `reports/`.
- The Pandera contract (`src/schema.py`) is kept as code, not YAML config —
  the one deliberate exception to "settings live in params.yaml": the
  lecture's own point is that a data contract is naturally code-shaped.
- `validate` is left failing by design on the current snapshot (the
  contract correctly flags 1,176 known-invalid values); not weakened to
  pass, since its job is to alert, not to silently coerce.
- `grade` dropped from x (redundant with `sub_grade`'s first character);
  `earliest_cr_line` converted to `credit_history_months`.
- t₀ stays loan issuance (W01's decision), not application time (the
  lecture's own Lending Club example) — `grade`/`int_rate` are known at
  issuance.

**Next**
- W03 — Evaluation & leakage (waiting for the lecture). Revisit the
  `mort_acc` time-split risk if W03's evaluation surfaces a problem.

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
