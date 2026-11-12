"""utils.py — shared helpers used by every pipeline stage."""
from pathlib import Path

import yaml

# Project root (the folder that contains params.yaml)
ROOT = Path(__file__).resolve().parents[1]


def load_params(path: Path = ROOT / "params.yaml") -> dict:
    """Read params.yaml and return it as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
