# One-command entry points (W04). Inside the Docker image or CI these run
# directly; on the Windows host use scripts/run.ps1, which wraps the
# docker-* targets (make is not needed on the host).

IMAGE      ?= loan-default
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
# PYTHONHASHSEED must be set before Python starts (W04 slide 20).
export PYTHONHASHSEED := 42
export PYTHONUTF8 := 1

.PHONY: help lock test repro multiseed gate promote diagnose dvc-setup build docker-test docker-repro docker-shell

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ —/'

# ---- inside the declared environment (image / CI) ----------------------
lock:            ## re-pin every dependency (with hashes) for Python 3.12 Linux
	uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
	  --generate-hashes --quiet -o requirements.lock --custom-compile-command "make lock"

test:            ## unit tests (no data download)
	python -m pytest tests -q

repro:           ## full pipeline: ingest -> ... -> multiseed -> gate -> evaluate
	bash scripts/repro.sh

multiseed:       ## multi-seed report on the validation split only
	python -m src.evaluate --multiseed

gate:            ## candidate vs production decision (no promotion)
	python -m src.gate

promote:         ## gate, and replace reports/production.json if the decision is "promote"
	python -m src.gate --promote

diagnose:        ## environment / data / code fingerprint (W04 slide 33 checks)
	bash scripts/diagnose.sh

dvc-setup:       ## dvc init (once) + local remote + push
	bash scripts/setup_dvc.sh

# ---- on a host with Docker ----------------------------------------------
build:           ## build the project image
	docker build --build-arg GIT_COMMIT=$(GIT_COMMIT) -t $(IMAGE) .

DOCKER_RUN = docker run --rm -v "$(CURDIR)":/app -e IMAGE_ID=$$(docker image inspect --format '{{.Id}}' $(IMAGE)) $(IMAGE)

docker-test: build   ## unit tests inside the image
	$(DOCKER_RUN) make test

docker-repro: build  ## whole pipeline inside the image; outputs land in this folder
	$(DOCKER_RUN) make repro

docker-shell: build  ## interactive shell inside the image
	docker run --rm -it -v "$(CURDIR)":/app $(IMAGE) bash
