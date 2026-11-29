#!/usr/bin/env bash
# Run the whole pipeline with one command (W04 pillar 3). Meant to run inside
# the project image (make docker-repro / scripts/run.ps1 repro) or CI.
#   - with DVC initialised: `dvc repro` (re-runs only stages whose inputs changed)
#   - before `make dvc-setup`: every stage in dvc.yaml order
set -euo pipefail
cd "$(dirname "$0")/.."

: "${PYTHONHASHSEED:?PYTHONHASHSEED must be set before Python starts (the image and Makefile set it)}"

if [ -d .dvc ]; then
    dvc repro
else
    echo "DVC not initialised (run: make dvc-setup) - running the stages in order"
    python -m src.ingest
    python -m src.validate
    python -m src.split
    python -m src.label_audit
    python -m src.features
    python -m src.train
    python -m src.evaluate --multiseed
    python -m src.gate
    python -m src.evaluate
fi

echo
echo "== Run ID =="
python -m src.run_id | grep '"run_id"'
echo "== multi-seed (validation) =="
python -c "import json; print(json.dumps(json.load(open('reports/multiseed_metrics.json'))['report'], indent=2))"
echo "== gate =="
python -c "import json; d = json.load(open('reports/gate_decision.json')); print(d['decision'], '-', d['reason'])"
