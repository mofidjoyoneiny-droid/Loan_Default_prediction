"""utils.py — دوال مساعدة مشتركة بين كل مراحل المشروع."""
from pathlib import Path

import yaml

# جذر المشروع (المجلد الذي فيه params.yaml)
ROOT = Path(__file__).resolve().parents[1]


def load_params(path: Path = ROOT / "params.yaml") -> dict:
    """تقرأ ملف الإعدادات params.yaml وترجعه كقاموس."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
