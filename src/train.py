"""train.py — تدريب النموذج وتسجيل التجارب في MLflow.

كل تجربة تُسجَّل مع إعداداتها (params) ونتائجها (metrics) حتى نقدر نقارن بين النماذج.

⏳ سيتم تنفيذ هذه المرحلة في المحاضرات القادمة.

التشغيل من جذر المشروع:
    python -m src.train
"""
from src.utils import load_params


def train(params: dict):
    """تدرّب النموذج وترجعه."""
    raise NotImplementedError("سيتم تنفيذ هذه المرحلة في محاضرة قادمة")


def main() -> None:
    params = load_params()
    train(params)


if __name__ == "__main__":
    main()
