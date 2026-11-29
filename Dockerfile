# The declared environment of this project (W04, pillar 1): one image for
# training and serving (golden rule — the serving image in src/serve/
# installs the same lock file). Python and every package version come from
# here, never from the host.
#
#   make build            (or: docker build --build-arg GIT_COMMIT=<short sha> -t loan-default .)
#   make docker-repro     run the whole pipeline in the image, outputs written back to the repo
FROM python:3.12-slim

# PYTHONHASHSEED must be set before Python starts (W04 slide 20); 42 = base.random_state.
ENV PYTHONHASHSEED=42 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git: DVC and the Run ID read the commit; make: the Makefile is the entry point.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git make \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /app

WORKDIR /app

# Dependencies first (cached layer), installed only from the hashed lock file.
COPY requirements.lock .
# Retries/timeout: tolerate slow or flaky connections to PyPI. The pip cache
# is a BuildKit cache mount: downloaded packages survive a failed build, so a
# rebuild resumes instead of starting over, and the cache never enters the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 --timeout 300 --require-hashes -r requirements.lock

COPY . .

# The image has no .git; the commit it was built from is passed in.
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

CMD ["make", "repro"]
