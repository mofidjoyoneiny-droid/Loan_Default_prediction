"""features.py — بناء المتغيرات x باستخدام بيانات متاحة حتى لحظة t0 فقط.

t0 = لحظة إصدار القرض (issue_d). أي معلومة تُعرف بعد هذه اللحظة ممنوعة
لأنها تسبب تسرّب بيانات (Data Leakage) ونتائج وهمية.

⏳ سيتم تنفيذ هذه المرحلة في المحاضرات القادمة.

التشغيل من جذر المشروع:
    python -m src.features
"""
import pandas as pd

from src.utils import load_params


def build_features(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.Series]:
    """ترجع (X, y) جاهزة للتدريب."""
    raise NotImplementedError("سيتم تنفيذ هذه المرحلة في محاضرة قادمة")


def main() -> None:
    params = load_params()
    raise NotImplementedError("سيتم تنفيذ هذه المرحلة في محاضرة قادمة")


if __name__ == "__main__":
    main()
