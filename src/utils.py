"""utils.py — shared helpers used by every pipeline stage."""
import hashlib
import json
from pathlib import Path

import yaml

# Project root (the folder that contains params.yaml)
ROOT = Path(__file__).resolve().parents[1]


def load_params(path: Path = ROOT / "params.yaml") -> dict:
    """Read params.yaml and return it as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_hash(path: Path, algo: str = "md5", chunk: int = 1 << 20) -> str:
    """Hex digest of a file's bytes (hashlib, never the built-in hash(),
    which is salted per process — W04 slide 14). md5 matches DVC's hashes."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def dict_hash(obj) -> str:
    """Stable sha256 of a JSON-serialisable object (sorted keys)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def save_json(obj, path: Path) -> None:
    """Write obj as indented UTF-8 JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
