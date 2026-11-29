# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

University project for the course *Practical Aspects in Machine Learning and Deep Learning* (Syrian Private University). Every week the user sends a lecture (usually a `.pptx`) and we apply **only what that lecture asks for** to this project. The course roadmap (W01 lifecycle → W02 data engineering → W03 evaluation & leakage → W04 reproducible workflows → W05 training deep nets → W06 HPO → W07 explainability → W08 fairness → W09 calibration/imbalance/cost → W10 deployment → W11 monitoring → W12 CI/CD → W13 LLMOps → W14 AgentOps) maps onto the repo stages below.

- **Language:** chat with the user in **Arabic**; everything written to files (code, comments, notebook, README, reports) is in **English**.
- **Runtime:** Google Colab. One single notebook, `notebooks/Loan_Default_Prediction.ipynb`, organised in one section per lecture (`# WNN — Title`) with a table of contents at the top.
- **Data is never committed.** `data/` is git-ignored; data is downloaded from Kaggle (`gabrielsantello/lending-club-loan-preprocessed-dataset`) by `src/ingest.py` via `kagglehub` (public, no credentials needed).
- **Weekly PDF report** in `reports/` only when the lecture's deliverable calls for it or the user asks (W01 needed only the six-field statement in README).
- Remote: `https://github.com/mofidjoyoneiny-droid/Loan_Default_prediction` (branch `main`). The user wants the project kept pushed there.

## Commands

Run everything from the repo root (modules use `from src...` imports, so always `python -m src.<stage>`, never `python src/<stage>.py`):

```bash
pip install -r requirements.txt
python -m src.ingest                 # download data into data/raw (skips if present)
python -X utf8 -m src.validate       # Pandera contract + rules -> reports/validation_report.json, exits non-zero on failure
python -X utf8 -m src.split          # time-ordered split -> data/processed/split_ids.csv, reports/split_summary.json
python -X utf8 -m src.label_audit    # cleanlab confident learning -> data/processed/label_issues.csv, reports/label_audit_summary.json
python -X utf8 -m src.features       # build x, y -> data/processed/{X,y}.csv
python -X utf8 -m src.train          # fit on train + bitwise check -> models/model.joblib, reports/train_check.json
python -X utf8 -m src.evaluate --multiseed   # 5 bootstrap seeds on VALIDATION -> reports/multiseed_metrics.json
python -X utf8 -m src.gate           # candidate vs production within eps -> reports/gate_decision.json (--promote to update production)
python -X utf8 -m src.evaluate       # score the frozen model on the test split ONCE -> reports/metrics.json,
                                      # reports/slice_metrics.csv, appends reports/test_eval_log.json
pytest tests                         # all unit tests
pytest tests/test_validate.py::test_good_data_passes   # single test
dvc repro                            # full pipeline, end to end (W04)
```
Set `PYTHONHASHSEED=42` before Python starts for reproducible runs (bash: `PYTHONHASHSEED=42 python ...`).
The declared environment is the Docker image (W04). On this Windows host: `.\scripts\run.ps1 test|repro|diagnose|dvc-setup|promote|shell`
builds the image and runs that Makefile target inside it with the repo mounted at /app.

## Architecture

- **`params.yaml` is the single source of configuration.** Code reads it through `src.utils.load_params()`; paths in it are relative to `src.utils.ROOT`. New settings go here, not as constants in code. Each `dvc.yaml` stage declares the `params.yaml` section it depends on.
- **Pipeline** (`dvc.yaml`): `ingest → validate → split → label_audit → features → train → multiseed → gate → evaluate`, one module per stage in `src/`, each with a `main()`. All stages are implemented (baseline, not tuned); only `src/serve/` (FastAPI `/predict`, `/explain` + Dockerfile) and `monitoring/drift.py` remain skeletons. When a stage is implemented, update the "Pipeline Status" table in README.
- **`src/evaluate.py` (W03):** loads the test split via `src.split.time_split` (never recomputed differently from train), scores the frozen `models/model.joblib` once, and reports recall/precision/PR-AUC/ROC-AUC with bootstrap 95% CIs plus per-slice metrics (`grade`, `home_ownership`, `purpose`, `verification_status`, `issue_year`), each with `n`/`n_pos`. Threshold is the sklearn default 0.5 (not tuned; tuning on the validation split is W09). Every run appends `reports/test_eval_log.json` (timestamp + a hash of `model.joblib`) so it stays auditable whether the test set has ever been used to choose between model versions (the "golden rule" — a test set a decision was made from is no longer honest). That log file is committed to git directly and is **not** a `dvc.yaml` output (it must accumulate across runs, not be overwritten).
- **Reproducibility (W04):** Docker (`python:3.12-slim` + `requirements.lock`, hashed, compiled with `make lock`/uv for 3.12 manylinux) is the declared environment; local Python 3.14 and Colab only agree within ε. `src/seed.py` seeds RNGs and checks PYTHONHASHSEED; `src/run_id.py` builds the Run ID (git commit · raw-data md5 · params hash · env hash); `src/tracking.py` logs every run to MLflow (SQLite `mlflow.db`, git-ignored; JSONL fallback in `mlartifacts/` if MLflow isn't installed); `src/tolerance.py` gives mean ± std and ε comparisons; `src/gate.py` decides promote/equivalent/reject vs `reports/production.json` (committed, changed only by `--promote`). ε lives in `params.yaml` `tolerance:` and must be set **before** a run, never after seeing it.
- **Three-way time split (W04):** train (oldest) → validation (`split.validation_quantile`, 70–80% of dates) → test (newest 20%, unchanged since W02). Multi-seed reports, ε, the gate and (later) threshold tuning use **validation only**; test is scored once per model version by `src.evaluate`.
- **Validation is config-driven, except the contract itself:** `src/validate.run_checks(df, params)` returns a list of `{rule, passed, details}`; dataset-level thresholds (row count, expected columns, missing-value ratio) live under `validate:` in `params.yaml`. Types/ranges/categories/row-consistency are a Pandera `DataFrameSchema` in `src/schema.py` (`RAW_SCHEMA`), run via `validate_contract(df)` — deliberately code, not YAML (the lecture's own point: "the contract as code"). A new dataset-level rule needs code in `run_checks` + config in `params.yaml`; a new contract rule is added to `RAW_SCHEMA` directly. Either way, add a failing-case test in `tests/test_validate.py` or `tests/test_schema.py` (tests build a tiny synthetic DataFrame, no download).
- **`validate` accepts known failures (W04):** the contract flags 1,176 known-invalid values (`dti` sentinel, `revol_util` > 100%, one `annual_inc` ≤ 0); `src/features.py` coerces exactly these to `NaN` and imputes them (P5). They are listed with their max row counts in `params.yaml` `validate.accepted_contract_failures`, so `validate` passes on this snapshot and still fails on any new kind of failure or more rows than accepted.
- **`src/features.build_features`** selects `x` by an **allow-list** (`params.yaml`'s `features:` lists), not a drop-list — the safest way to guarantee `address` (target leak, see DATASHEET.md) or any other forbidden column can never reach a model. `build_preprocessor` returns the single `ColumnTransformer` (imputation + encoding + scaling) that `src/train.py` wraps in one `Pipeline` with the classifier (P6 — one definition, training and serving).
- **`src/split.time_split`** splits by time on `issue_d` (no borrower id exists, so the lecture's group split is impossible). **`src/label_audit.audit_labels`** runs cleanlab confident learning; expect a high flagged ratio (~31%) because `loan_status` is a real outcome, not an annotator's opinion — most flags are hard-but-real cases, not label errors (see WORKLOG.md). Its preprocessor is fit **inside** a `Pipeline` passed to `cross_val_predict` (fixed W03 — it used to be fit on the whole dataset first, a contamination bug; see specs/W03.md).
- **Notebook ↔ src coupling:** on Colab the notebook `git clone`s this repo and imports `src`. So notebook cells that use new `src` code only work on Colab **after that code is pushed**. Keep logic in `src/`; the notebook calls it and explains results.
- **Problem framing** (six-field statement) lives in README §1 and is mirrored in the notebook's W01 section; keep both in sync.

## Data facts that matter

- 396,030 rows × 27 columns, no exact or near-duplicates. Target `loan_status`: `Fully Paid` 80.4% / `Charged Off` 19.6% → positive class (y=1) is `Charged Off`. Accuracy is not a valid metric here (majority baseline = 0.804 accuracy, 0 recall).
- **t₀ = loan issuance (`issue_d`)**. `issue_d` is for time-ordered splitting only, not a feature. Excluded from x (`params.yaml`'s `features.forbidden_cols`): `loan_status`, raw `address`, free-text `emp_title`/`title`, `issue_d`, `grade` (redundant with `sub_grade`), `earliest_cr_line`/`emp_length`/`term` (used only to derive `credit_history_months`/`emp_length_years`/`term_months`).
- **`address` leaks the target**: its zip code has only 10 synthetic values; 3 are 100% `Charged Off`, 3 are 0%. Never let it, or anything derived from it, into x — enforced structurally in `build_features`'s allow-list.
- `lending_club_info.csv` must be read with `encoding="latin-1"`. `term` values have a leading space (`" 36 months"`).
- Missing values and why (full audit in `WORKLOG.md`, 2026-11-13): `mort_acc` ~9.5% (100% missing before 2012, ~0% from 2013 — a collection-coverage change, awkward under the time split, open risk); `emp_length` ~4.6% (MNAR-ish: missing rows have lower income); `emp_title` ~5.8% (excluded from x anyway); `revol_util`/`pub_rec_bankruptcies`/`dti`/`annual_inc` near-MCAR once the contract's invalid values are coerced to NaN.
- Invalid values the contract (`src/schema.py`) catches on this snapshot: `dti` sentinel `9999` (8 rows), `revol_util` > 100% (1,167 rows, max 892.3), `annual_inc` ≤ 0 (1 row). `installment` disagrees with the amortisation formula on 1,604 rows — logged as informational only, never coerced (it's the servicer's real figure).
- **Target-leakage check (W03):** `open_acc`/`total_acc`/`revol_bal`/`revol_util`/`pub_rec`/`pub_rec_bankruptcies` are only described as "currently in the borrower's credit file" (no "at application" wording, no credit-pull-date column). Tested whether they could be a later, shared snapshot: if so, older loans should show higher values (more years to accumulate) — the real data shows the opposite (`open_acc`/`total_acc` rise from 2007→2016), consistent with origination-time capture. Kept all six columns; see DATASHEET.md §Leakage check and specs/W03.md.
- **Baseline evaluation result (W03, test split, threshold 0.5, not tuned):** recall 0.79, precision 0.29, PR-AUC 0.38, ROC-AUC 0.72 (95% CIs in `reports/metrics.json`) — beats the W01 initial goal (recall ≥ 0.70) at face value, but **slice-level recall is very uneven by `grade`**: ~0.02 for grade A, ~0.31 for B, rising to ~0.99 for F/G. The model is largely re-deriving Lending Club's own grade rather than adding independent signal within it — a known limitation to revisit at W07 (explainability) / W09 (calibration).

## Environment gotchas (Windows machine)

- Local Python is 3.14: no TensorFlow wheels; deep-learning work runs on Colab.
- Use `python -X utf8` when a script prints non-ASCII (cp1252 console otherwise crashes).
- `C:\Users\hp` itself is an unrelated git repo (remote `auto-parts-store`). This project has its own `.git`; never run git commands against the parent.
- Docker Desktop needs WSL2 (installed). The internet connection is slow/flaky: the Dockerfile's pip step uses a BuildKit cache mount so a failed build resumes; just rerun it. In Git Bash, docker is at `/c/Program Files/Docker/Docker/resources/bin` (add it to PATH); run `scripts/run.ps1` via `powershell.exe -File` (not with `2>&1` inside PowerShell 5.1).
- github.com connectivity is flaky: a push can report a network error and still succeed. Verify with `git ls-remote origin main` against `git rev-parse HEAD` before retrying.
- The notebook is plain `.ipynb` JSON with no generator script in the repo; edit it with the NotebookEdit tool (or a small Python script), then re-run its code cells to check them.

## Weekly lecture workflow

1. Read the lecture (extract slide text with a script; don't dump the raw file into context) and confirm with the user what the lecture's deliverable is.
2. Implement in `src/` + `params.yaml` + tests where it concerns a pipeline stage; add a `# WNN — Title` notebook section and update its TOC.
3. Update README "Lecture Log" (and "Pipeline Status" if a stage changed), the **Current state** section below, and add a dated entry at the top of `WORKLOG.md` (Did / Files / Decisions / Findings / Next). `WORKLOG.md` is updated in **every** working session, not only per lecture.
4. Run `pytest tests` and the touched notebook cells, then commit (one commit per lecture) and push.

## Context preservation rules

Claude cannot read its own context-usage percentage; the user sees it (status line / context indicator). Therefore:

- **One session per lecture.** Each lecture starts in a fresh session; this file plus `git log` carry the state forward.
- **Checkpoint trigger:** when the user says context is around 60%, or when the session has become long (many large tool outputs, several lectures, long debugging), stop and checkpoint **before** continuing:
  1. Update **Current state** below (what is done, what is in progress, open decisions, next step).
  2. Commit and push.
  3. Hand the remaining work to a new session (`hand_off_to_session`), or tell the user to open a new session — the new session only needs this file.
- **Keep context small:** never print whole DataFrames, the notebook JSON, or the full CSV; use `head`, `tail`, column subsets, and test scripts that print only summaries. Delegate large reads/searches to a subagent and keep only its conclusion.
- Durable decisions (metrics, thresholds, excluded columns, user preferences) go in this file, not just in chat.
- **Specs only for big lectures:** no general specs system. If one lecture's work will span more than one session (W02 turned out to be one; likely also W05–W06, W10, W12), write `specs/WNN.md` (goal, requirements, out of scope, acceptance checks, task checklist, decisions log), keep its checklist updated, and mark it `done` when the lecture is finished.

## Current state

_Last updated: W04 done (2026-11-29). Full history in `WORKLOG.md`; spec and decisions logs in `specs/W02.md`, `specs/W03.md`, `specs/W04.md`._

- **Done:** W01 — repo structure, Kaggle ingestion, 8 validation rules, six-field statement.
- **Done:** W02 — Data engineering (datasheet, Pandera contract, time split, cleanlab audit, imputation, one Pipeline).
- **Done:** W03 — Evaluation & leakage (leakage audit, contamination fix, honest test evaluation with CIs and slices).
- **Done:** W04 — Reproducible workflows. The instructor's 20-item outline (official deliverable) mapped onto existing modules (`specs/W04.md`, status done): Docker image + hashed lock, validation split, accepted contract failures, seed/tolerance/run_id/tracking/gate, bitwise check, 5-seed validation report, Makefile, scripts, GitHub Actions CI + CT (green). Verified in Docker on this machine: 48/48 tests in the image, `dvc repro` end to end from a fresh download (4 min), DVC initialised (`dvc.lock` committed, local remote in `.dvc/config.local`), rerun in the image bitwise identical, host result within ε. Production (`reports/production.json`) was produced inside the image.
- **Results (W04):** validation, 5 bootstrap seeds: recall 0.794 ± 0.002, PR-AUC 0.450 ± 0.001 (ε = 0.02 / 0.01, fixed beforehand). Test (model now fit on the smaller train part): recall 0.795, precision 0.286, PR-AUC 0.376, ROC-AUC 0.716 — same as W03 within noise.
- **Initial goal (from W01):** Recall ≥ 0.70 on `Charged Off` while rejecting ≤ 30% of good borrowers; must beat majority and `grade`-rule baselines. Met at face value, but very unevenly across `grade` (see "Data facts that matter").
- **Critical data fact:** `address` zip code leaks the target. Never let `address` or anything derived from it into x.
- **Decided:** t₀ stays loan issuance (see `specs/W02.md`).
- **Open risk carried forward:** `mort_acc`'s missingness tracks a 2012/2013 collection change, awkward under the time split — keep watching.
- **Open finding carried forward:** recall near 0 for grade A and near 1 for grades E–G — revisit at W07/W09.
- **Next:** W05 — Training deep nets (waiting for the lecture). Docker is now set up on this machine (WSL2 + Docker Desktop); the first image build is slow on this connection, later builds use the cache.
