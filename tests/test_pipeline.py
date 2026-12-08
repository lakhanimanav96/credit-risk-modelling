from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.data import FEATURE_COLUMNS, load_dataset, prepare_features_and_target
from credit_risk.predict import predict_applications
from credit_risk.preprocessing import build_preprocessor


def make_synthetic_dataset(n_rows: int = 60) -> pd.DataFrame:
    """Create deterministic test data so CI does not need the private CSV."""
    index = np.arange(n_rows)
    risk = np.where(index % 2 == 0, "good", "bad")
    return pd.DataFrame(
        {
            "Age": 21 + (index % 40),
            "Sex": np.where(index % 3 == 0, "female", "male"),
            "Job": index % 4,
            "Housing": np.where(index % 2 == 0, "own", "rent"),
            "Saving accounts": np.where(index % 5 == 0, None, "little"),
            "Checking account": np.where(index % 4 == 0, None, "moderate"),
            "Credit amount": 500 + (index * 75),
            "Duration": 6 + (index % 36),
            "Purpose": np.where(index % 2 == 0, "car", "radio/TV"),
            "Risk": risk,
            "Unnamed: 0": index,
        }
    )


def test_dataset_loading_and_target_mapping(tmp_path):
    csv_path = tmp_path / "small_credit.csv"
    make_synthetic_dataset().to_csv(csv_path, index=False)

    df = load_dataset(csv_path)
    X, y, sex = prepare_features_and_target(df)

    assert len(df) == 60
    assert X.shape == (60, len(FEATURE_COLUMNS))
    assert "Sex" not in X.columns
    assert "Unnamed: 0" not in X.columns
    assert y.value_counts().to_dict() == {0: 30, 1: 30}
    assert len(sex) == len(y)


def test_preprocessing_handles_missing_values():
    df = make_synthetic_dataset()
    X, y, _ = prepare_features_and_target(df)
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(X.iloc[:50], y.iloc[:50])
    probabilities = model.predict_proba(X.iloc[50:])

    assert probabilities.shape == (10, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_prediction_does_not_require_sex():
    df = make_synthetic_dataset()
    X, y, _ = prepare_features_and_target(df)
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )
    pipeline.fit(X, y)
    artifact = {
        "pipeline": pipeline,
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
        "target_mapping": {"good": 0, "bad": 1},
    }

    # Intentionally pass only model features. The Sex column is not required.
    result = predict_applications(X.iloc[[0]], artifact)
    assert list(result.columns) == [
        "predicted_risk", "probability_bad", "probability_good", "decision_threshold"
    ]
    assert result.loc[0, "predicted_risk"] in {"good", "bad"}
