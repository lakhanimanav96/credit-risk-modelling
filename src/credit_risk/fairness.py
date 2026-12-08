"""Descriptive subgroup evaluation using the held-aside sensitive attribute."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score


def fairness_audit(
    y_true: pd.Series,
    y_pred: np.ndarray,
    sensitive: pd.Series,
) -> pd.DataFrame:
    """Compute descriptive classification metrics for each Sex group.

    This is a diagnostic summary, not a legal or statistical fairness certificate.
    Metrics can be unstable when a subgroup contains few positive or negative cases.
    """
    audit_data = pd.DataFrame(
        {
            "actual": np.asarray(y_true, dtype=int),
            "predicted": np.asarray(y_pred, dtype=int),
            "group": pd.Series(sensitive).astype("string").fillna("Unknown").to_numpy(),
        }
    )

    rows = []
    for group_name, group in audit_data.groupby("group", dropna=False):
        actual = group["actual"].to_numpy()
        predicted = group["predicted"].to_numpy()
        positives = int((actual == 1).sum())
        negatives = int((actual == 0).sum())
        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())

        rows.append(
            {
                "group": str(group_name),
                "n": int(len(group)),
                "actual_bad_rate": float(actual.mean()) if len(actual) else np.nan,
                "predicted_bad_rate": float(predicted.mean()) if len(predicted) else np.nan,
                "accuracy": float(accuracy_score(actual, predicted)),
                "precision_bad": float(precision_score(actual, predicted, zero_division=0)),
                "recall_bad_tpr": float(recall_score(actual, predicted, zero_division=0)),
                "false_positive_rate": float(fp / negatives) if negatives else np.nan,
                "true_negative_rate": float(tn / negatives) if negatives else np.nan,
                "bad_cases": positives,
                "good_cases": negatives,
            }
        )

    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def calculate_group_gaps(audit: pd.DataFrame) -> dict[str, float | None]:
    """Return max-minus-min gaps for selected metrics, when estimable."""
    gaps: dict[str, float | None] = {}
    for column in ["recall_bad_tpr", "false_positive_rate", "predicted_bad_rate"]:
        values = pd.to_numeric(audit[column], errors="coerce").dropna()
        gaps[f"{column}_gap"] = float(values.max() - values.min()) if len(values) >= 2 else None
    return gaps
