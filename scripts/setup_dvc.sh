#!/usr/bin/env bash
# One-time DVC setup (W04 pillar 2): version the data bytes outside Git.
#   - dvc init (once; .dvc/config is committed)
#   - a local remote in dvc_remote/ (git-ignored) as a stand-in for S3/GCS;
#     set DVC_REMOTE to use another location. Kept in .dvc/config.local,
#     so it is per machine and never committed.
#   - dvc repro + dvc push: dvc.lock (committed) records the md5 of every
#     stage's inputs and outputs, including data/raw.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .dvc ] || dvc init
REMOTE="${DVC_REMOTE:-dvc_remote}"
mkdir -p "$REMOTE"
dvc remote add --local --force -d localstore "$REMOTE"
dvc repro
dvc push
echo "DVC ready: commit .dvc/config, .dvcignore and dvc.lock"
