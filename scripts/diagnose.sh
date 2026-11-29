#!/usr/bin/env bash
# "Why did my teammate get a different number?" (W04 slides 32-33). Prints the
# fingerprint of everything a result depends on, so two machines can be
# compared line by line: environment, data, code, settings, randomness.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== environment =="
python --version
echo "PYTHONHASHSEED=${PYTHONHASHSEED:-<not set>}"
echo "IMAGE_ID=${IMAGE_ID:-<not running in the project image>}"
echo "requirements.lock sha256: $(sha256sum requirements.lock | cut -c1-16)"
# installed versions vs the lock file: any line printed here is a mismatch
python - <<'PY'
import re
from importlib import metadata
locked = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", open("requirements.lock").read(), re.M))
bad = []
for name, ver in locked.items():
    try:
        got = metadata.version(name)
    except metadata.PackageNotFoundError:
        got = None
    if got != ver:
        bad.append(f"  {name}: locked {ver}, installed {got}")
print(f"packages matching the lock: {len(locked) - len(bad)}/{len(locked)}")
print("\n".join(bad[:20]))
PY

echo "== data =="
for f in data/raw/*.csv; do [ -f "$f" ] && echo "$(md5sum "$f")"; done
[ -d .dvc ] && dvc status || echo "(DVC not initialised)"

echo "== code =="
git rev-parse --short HEAD 2>/dev/null || echo "GIT_COMMIT=${GIT_COMMIT:-unknown}"
git status --short --untracked-files=no 2>/dev/null

echo "== Run ID =="
python -m src.run_id
