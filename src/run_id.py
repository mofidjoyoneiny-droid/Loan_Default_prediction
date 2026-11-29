"""run_id.py — one Run ID per result (W04, slide 28).

A Run ID ties a result to the exact code, data, settings and environment
that produced it:

    code      git commit (short), "+dirty" if the working tree had changes
    data      md5 of the raw data file (the same hash DVC records)
    params    sha256 of the parsed params.yaml
    env       sha256 of requirements.lock + Python version; the Docker
              image ID too when the run happens inside the project image

Re-executing the same Run ID must give the same result within eps.
"""
import os
import platform
import subprocess

from src.utils import ROOT, dict_hash, file_hash


def _git_commit() -> str:
    """Short commit of ROOT, "+dirty" if tracked files have uncommitted changes.
    Without a .git folder (the image alone, see .dockerignore) the commit
    passed at build time (GIT_COMMIT) is used instead."""
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GIT_COMMIT", "nogit")[:7]


def environment_fingerprint() -> dict:
    lock = ROOT / "requirements.lock"
    return {
        "python": platform.python_version(),
        "lock_hash": file_hash(lock, "sha256") if lock.exists() else None,
        "image_id": os.environ.get("IMAGE_ID"),          # set by `make` / CI when running in the image
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def build_run_id(params: dict) -> dict:
    """Return the Run ID string and the parts it is built from."""
    raw = ROOT / params["data"]["raw_dir"] / params["data"]["raw_file"]
    env = environment_fingerprint()
    parts = {
        "code": _git_commit(),
        "data": file_hash(raw) if raw.exists() else None,
        "params": dict_hash(params),
        "env": dict_hash({k: env[k] for k in ("python", "lock_hash", "image_id")}),
    }
    run_id = "-".join([parts["code"].replace("+dirty", "d"),
                       (parts["data"] or "nodata")[:8],
                       parts["params"][:8],
                       parts["env"][:8]])
    return {"run_id": run_id, "parts": parts, "environment": env}


if __name__ == "__main__":
    import json

    from src.utils import load_params

    print(json.dumps(build_run_id(load_params()), indent=2))
