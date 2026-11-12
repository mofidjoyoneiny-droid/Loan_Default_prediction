"""train.py — train models and log every run to MLflow.

Each run is logged with its settings (params) and results (metrics) so models can be compared.

⏳ To be implemented in upcoming lectures.

Run from the project root:
    python -m src.train
"""
from src.utils import load_params


def train(params: dict):
    """Train the model and return it."""
    raise NotImplementedError("To be implemented in an upcoming lecture")


def main() -> None:
    params = load_params()
    train(params)


if __name__ == "__main__":
    main()
