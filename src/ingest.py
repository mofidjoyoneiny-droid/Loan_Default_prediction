"""ingest.py — تحميل دفعة البيانات الخام من Kaggle إلى data/raw.

التشغيل من جذر المشروع:
    python -m src.ingest
"""
import shutil
from pathlib import Path

import pandas as pd

from src.utils import ROOT, load_params


def ingest(params: dict | None = None) -> Path:
    """تنزّل البيانات من Kaggle وتنسخها إلى data/raw. إذا كانت موجودة لا تنزّلها مرة ثانية."""
    params = params or load_params()
    cfg = params["data"]
    raw_dir = ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = [cfg["raw_file"], cfg["info_file"]]
    if all((raw_dir / name).exists() for name in files):
        print(f"البيانات موجودة مسبقاً في {raw_dir}")
        return raw_dir / cfg["raw_file"]

    import kagglehub  # نستوردها هنا فقط لأنها مطلوبة عند التنزيل

    download_dir = Path(kagglehub.dataset_download(cfg["kaggle_dataset"]))
    for name in files:
        shutil.copy2(download_dir / name, raw_dir / name)

    print(f"تم تنزيل البيانات إلى {raw_dir}")
    return raw_dir / cfg["raw_file"]


def load_raw(params: dict | None = None) -> pd.DataFrame:
    """تقرأ ملف البيانات الخام كـ DataFrame."""
    params = params or load_params()
    cfg = params["data"]
    return pd.read_csv(ROOT / cfg["raw_dir"] / cfg["raw_file"], low_memory=False)


def load_feature_info(params: dict | None = None) -> pd.DataFrame:
    """تقرأ ملف وصف الأعمدة (فيه رموز غير UTF-8 لذلك نستخدم latin-1)."""
    params = params or load_params()
    cfg = params["data"]
    return pd.read_csv(ROOT / cfg["raw_dir"] / cfg["info_file"],
                       encoding="latin-1", index_col="LoanStatNew")


if __name__ == "__main__":
    ingest()
