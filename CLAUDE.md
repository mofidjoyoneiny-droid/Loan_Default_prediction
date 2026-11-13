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
python -X utf8 -m src.validate       # run validation rules -> reports/validation_report.json, exits non-zero on failure
pytest tests                         # all unit tests
pytest tests/test_validate.py::test_good_data_passes   # single test
dvc repro                            # full pipeline (stages after validate still raise NotImplementedError)
```

## Architecture

- **`params.yaml` is the single source of configuration.** Code reads it through `src.utils.load_params()`; paths in it are relative to `src.utils.ROOT`. New settings go here, not as constants in code. Each `dvc.yaml` stage declares the `params.yaml` section it depends on.
- **Pipeline** (`dvc.yaml`): `ingest → validate → features → train → evaluate`, one module per stage in `src/`, each with a `main()`. `ingest` and `validate` are implemented; `features`, `train`, `evaluate`, `src/serve/` (FastAPI `/predict`, `/explain` + Dockerfile) and `monitoring/drift.py` are skeletons to be filled lecture by lecture. When a stage is implemented, update the "Pipeline Status" table in README.
- **Validation is config-driven:** `src/validate.run_checks(df, params)` returns a list of `{rule, passed, details}`; thresholds/allowed values live under `validate:` in `params.yaml`. A new rule needs code in `run_checks`, config in `params.yaml`, and a failing-case test in `tests/test_validate.py` (tests build a tiny synthetic DataFrame, no download).
- **Notebook ↔ src coupling:** on Colab the notebook `git clone`s this repo and imports `src`. So notebook cells that use new `src` code only work on Colab **after that code is pushed**. Keep logic in `src/`; the notebook calls it and explains results.
- **Problem framing** (six-field statement) lives in README §1 and is mirrored in the notebook's W01 section; keep both in sync.

## Data facts that matter

- 396,030 rows × 27 columns, no duplicates. Target `loan_status`: `Fully Paid` 80.4% / `Charged Off` 19.6% → positive class (y=1) is `Charged Off`. Accuracy is not a valid metric here (majority baseline = 0.804 accuracy, 0 recall).
- **t₀ = loan issuance (`issue_d`)**. `issue_d` is for time-ordered splitting only, not a feature. Excluded from x: `loan_status`, raw `address` (PII), free-text `emp_title` and `title`.
- `lending_club_info.csv` must be read with `encoding="latin-1"`. `term` values have a leading space (`" 36 months"`). Missing values are mainly in `mort_acc` (~9.5%), `emp_title`, `emp_length`.

## Environment gotchas (Windows machine)

- Local Python is 3.14: no TensorFlow wheels; deep-learning work runs on Colab.
- Use `python -X utf8` when a script prints non-ASCII (cp1252 console otherwise crashes).
- `C:\Users\hp` itself is an unrelated git repo (remote `auto-parts-store`). This project has its own `.git`; never run git commands against the parent.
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
- **Specs only for big lectures:** no general specs system. If one lecture's work will span more than one session (likely W05–W06, W10, W12), write `specs/WNN.md` (goal, requirements, out of scope, acceptance checks, task checklist, decisions log), keep its checklist updated, and mark it `done` when the lecture is finished.

## Current state

_Last updated: W02 kickoff (2026-11-13). Full history in `WORKLOG.md`._

- **Done:** W01 — repo structure, Kaggle ingestion, 8 validation rules (+8 tests), six-field statement in README and notebook.
- **In progress:** W02 — Data engineering. Lecture read; data audited against P1–P6 (findings in `WORKLOG.md`). User is proposing solutions; nothing implemented yet. CP1 deliverable: data inventory + Pandera schema + datasheet + `dvc.yaml` validate → split → train.
- **Initial goal (from W01, to be revisited after baselines):** Recall ≥ 0.70 on `Charged Off` while rejecting ≤ 30% of good borrowers; must beat majority and `grade`-rule baselines.
- **Critical data fact:** `address` zip code leaks the target (10 synthetic zips; 3 are 100% default, 3 are 0%). Never let `address` or anything derived from it into x.
- **Open decisions:** t₀ = application vs. issuance (lecture example uses application); treatment of each P1–P6 finding.
