"""evaluate.py — تقييم النموذج: المقاييس، المعايرة (Calibration)، والعدالة (Fairness).

بما أن البيانات غير متوازنة (80% / 20%) لن نعتمد على Accuracy وحدها،
بل على ROC-AUC وPR-AUC وRecall للصنف المتعثّر.

⏳ سيتم تنفيذ هذه المرحلة في المحاضرات القادمة.

التشغيل من جذر المشروع:
    python -m src.evaluate
"""
from src.utils import load_params


def evaluate(params: dict) -> dict:
    """تحسب المقاييس وترجعها كقاموس، وتحفظها في reports/metrics.json."""
    raise NotImplementedError("سيتم تنفيذ هذه المرحلة في محاضرة قادمة")


def main() -> None:
    params = load_params()
    evaluate(params)


if __name__ == "__main__":
    main()
