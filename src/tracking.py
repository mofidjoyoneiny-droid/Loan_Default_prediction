"""tracking.py — log every run (W04, slides 24-26).

Each run records its parameters, metrics and artifacts, linked to its code,
data and environment through the Run ID (src.run_id). The tracking tool is
MLflow with a local SQLite store (params.yaml `tracking:`); view runs with

    mlflow ui --backend-store-uri sqlite:///mlflow.db

If MLflow is not installed (e.g. a local Python it has no wheels for), the
run is appended to <artifact_dir>/runs.jsonl instead, with a warning, so no
run is ever silently unlogged. The Docker image always has MLflow.
"""
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

from src.utils import ROOT


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def log_run(params: dict, run_name: str, run_info: dict, logged_params: dict,
            metrics: dict, artifacts: list[Path] = ()) -> str:
    """Log one run. Returns where it was logged ("mlflow" or the fallback file path)."""
    cfg = params["tracking"]
    tags = {"run_id": run_info["run_id"], **_flatten(run_info["parts"], "run."),
            **{f"env.{k}": v for k, v in run_info["environment"].items()}}
    tags = {k: str(v) for k, v in tags.items()}
    flat_params = {k: str(v) for k, v in _flatten(logged_params).items()}
    flat_metrics = {k: float(v) for k, v in _flatten(metrics).items() if v is not None}

    try:
        import mlflow
    except ImportError:
        mlflow = None

    if mlflow is None:
        path = ROOT / cfg["artifact_dir"] / "runs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "run_name": run_name, "tags": tags, "params": flat_params,
                  "metrics": flat_metrics, "artifacts": [str(a) for a in artifacts]}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        warnings.warn(f"mlflow not installed; run logged to {path}", stacklevel=2)
        return str(path)

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / cfg['backend_store']).as_posix()}")
    if mlflow.get_experiment_by_name(cfg["experiment_name"]) is None:
        mlflow.create_experiment(cfg["experiment_name"],
                                 artifact_location=(ROOT / cfg["artifact_dir"]).as_uri())
    mlflow.set_experiment(cfg["experiment_name"])
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(tags)
        mlflow.log_params(flat_params)
        mlflow.log_metrics(flat_metrics)
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
    return "mlflow"
