"""train.py — fit the baseline Pipeline (W02, P6: one Pipeline object for
training and serving — lecture slide 29) on the TRAIN side of the time
split.

This is a baseline only: not hyperparameter-tuned (HPO is W06) and not
evaluated (metrics, calibration and leakage checks are W03/W09). Its only
job this lecture is to prove the pipeline runs end to end —
validate -> split -> features -> train — matching the CP1 deliverable
("... before any model is tuned").

Run from the project root:
    python -X utf8 -m src.train
"""
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import build_features, build_preprocessor
from src.ingest import load_raw
from src.split import time_split
from src.utils import ROOT, load_params


def train(params: dict) -> Pipeline:
    """Fit the Pipeline on the train side of the time split and return it."""
    df = load_raw(params)
    ids, _ = time_split(df, params)
    train_row_ids = ids.loc[ids["split"] == "train", "row_id"]
    train_df = df.loc[train_row_ids]

    X, y = build_features(train_df, params)
    model = Pipeline([
        ("pre", build_preprocessor(params)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                    random_state=params["base"]["random_state"])),
    ])
    model.fit(X, y)
    return model


def main() -> None:
    params = load_params()
    model = train(params)

    model_path = ROOT / params["train"]["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"baseline model fit on the train split -> {model_path}")


if __name__ == "__main__":
    main()
