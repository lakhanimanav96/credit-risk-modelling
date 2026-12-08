"""Dataset loading, validation, and target preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

TARGET_COLUMN = "Risk"
SENSITIVE_COLUMN = "Sex"
NUMERIC_FEATURES = ["Age", "Credit amount", "Duration"]
CATEGORICAL_FEATURES = [
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = set(FEATURE_COLUMNS + [SENSITIVE_COLUMN, TARGET_COLUMN])


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a local CSV and validate the columns and target labels."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. The dataset is intentionally not included "
            "in this GitHub repository. Place your authorized CSV at "
            "data/german_credit_data.csv (this folder is Git-ignored), or pass "
            "--data with the path to your local CSV file. See the README Dataset section."
        )

    df = pd.read_csv(path)
    # Remove the common CSV index column if present; it is not a predictor.
    unnamed_columns = [
        column for column in df.columns
        if str(column).strip().lower().startswith("unnamed:")
    ]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)

    missing_columns = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    observed_targets = set(df[TARGET_COLUMN].dropna().astype(str).str.lower().unique())
    if observed_targets != {"good", "bad"}:
        raise ValueError(
            "Risk must contain exactly the labels 'good' and 'bad'; "
            f"found {sorted(observed_targets)}."
        )
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'Risk' contains missing values.")
    if df[SENSITIVE_COLUMN].isna().any():
        # The sensitive attribute is retained for the audit. Do not silently
        # impute it or use it as a model feature.
        df[SENSITIVE_COLUMN] = df[SENSITIVE_COLUMN].fillna("Unknown")

    return df


def prepare_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return model features, binary target, and the held-aside Sex attribute.

    Positive class convention: bad risk = 1, good risk = 0.
    Sex is returned separately for the fairness audit and is not in X.
    """
    missing_columns = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Input dataframe is missing columns: {missing_columns}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(str).str.lower().map({"good": 0, "bad": 1})
    if y.isna().any():
        raise ValueError("Unexpected labels found in 'Risk'.")
    y = y.astype("int8")
    sensitive = df[SENSITIVE_COLUMN].astype("string").fillna("Unknown")

    if SENSITIVE_COLUMN in X.columns:
        raise AssertionError("Sensitive feature must not be used for training.")
    return X, y, sensitive
