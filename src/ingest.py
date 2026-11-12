"""ingest.py — load one batch of raw data from Kaggle into data/raw.

Run from the project root:
    python -m src.ingest
"""
import shutil
from pathlib import Path

import pandas as pd

from src.utils import ROOT, load_params


def ingest(params: dict | None = None) -> Path:
    """Download the dataset from Kaggle into data/raw. Skips the download if the files already exist."""
    params = params or load_params()
    cfg = params["data"]
    raw_dir = ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = [cfg["raw_file"], cfg["info_file"]]
    if all((raw_dir / name).exists() for name in files):
        print(f"Data already present in {raw_dir}")
        return raw_dir / cfg["raw_file"]

    import kagglehub  # imported here because it is only needed for downloading

    download_dir = Path(kagglehub.dataset_download(cfg["kaggle_dataset"]))
    for name in files:
        shutil.copy2(download_dir / name, raw_dir / name)

    print(f"Data downloaded to {raw_dir}")
    return raw_dir / cfg["raw_file"]


def load_raw(params: dict | None = None) -> pd.DataFrame:
    """Read the raw loan data as a DataFrame."""
    params = params or load_params()
    cfg = params["data"]
    return pd.read_csv(ROOT / cfg["raw_dir"] / cfg["raw_file"], low_memory=False)


def load_feature_info(params: dict | None = None) -> pd.DataFrame:
    """Read the column-description file (it contains non-UTF-8 bytes, hence latin-1)."""
    params = params or load_params()
    cfg = params["data"]
    return pd.read_csv(ROOT / cfg["raw_dir"] / cfg["info_file"],
                       encoding="latin-1", index_col="LoanStatNew")


if __name__ == "__main__":
    ingest()
