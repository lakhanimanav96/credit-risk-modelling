"""Load a saved model artifact and score new credit applications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    artifact = joblib.load(path)
    required = {"pipeline", "threshold", "feature_columns", "target_mapping"}
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Model artifact is missing keys: {sorted(missing)}")
    return artifact


def predict_applications(
    applications: pd.DataFrame,
    artifact: dict[str, Any],
) -> pd.DataFrame:
    """Predict good/bad risk. Sex is deliberately ignored and not required."""
    feature_columns = list(artifact["feature_columns"])
    missing = [column for column in feature_columns if column not in applications.columns]
    if missing:
        raise ValueError(f"Input is missing required features: {missing}")

    X = applications[feature_columns].copy()
    probabilities_bad = artifact["pipeline"].predict_proba(X)[:, 1]
    predictions = (probabilities_bad >= float(artifact["threshold"])).astype(int)
    return pd.DataFrame(
        {
            "predicted_risk": ["bad" if value == 1 else "good" for value in predictions],
            "probability_bad": probabilities_bad,
            "probability_good": 1.0 - probabilities_bad,
            "decision_threshold": float(artifact["threshold"]),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict risk for one application from JSON.")
    parser.add_argument("--model", default="artifacts/best_model.joblib")
    parser.add_argument(
        "--input",
        required=True,
        help="JSON object containing Age, Job, Housing, Saving accounts, Checking account, Credit amount, Duration, Purpose.",
    )
    args = parser.parse_args()
    application = pd.DataFrame([json.loads(args.input)])
    artifact = load_model_artifact(args.model)
    result = predict_applications(application, artifact)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
