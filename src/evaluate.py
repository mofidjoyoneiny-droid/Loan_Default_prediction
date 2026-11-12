"""evaluate.py — model evaluation: metrics, calibration, fairness.

The data is imbalanced (80% / 20%), so accuracy alone is misleading.
We report Recall and Precision on Charged Off, PR-AUC and ROC-AUC.

⏳ To be implemented in upcoming lectures.

Run from the project root:
    python -m src.evaluate
"""
from src.utils import load_params


def evaluate(params: dict) -> dict:
    """Compute metrics, return them as a dict and save them to reports/metrics.json."""
    raise NotImplementedError("To be implemented in an upcoming lecture")


def main() -> None:
    params = load_params()
    evaluate(params)


if __name__ == "__main__":
    main()
