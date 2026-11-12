"""features.py — compute the inputs x using only data available up to t0.

t0 = the moment the loan is issued (issue_d). Any information created after t0
is data leakage and gives misleadingly good offline scores.

⏳ To be implemented in upcoming lectures.

Run from the project root:
    python -m src.features
"""
import pandas as pd

from src.utils import load_params


def build_features(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) ready for training."""
    raise NotImplementedError("To be implemented in an upcoming lecture")


def main() -> None:
    params = load_params()
    raise NotImplementedError("To be implemented in an upcoming lecture")


if __name__ == "__main__":
    main()
