"""Model evaluation metrics and plot generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)


def classification_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Calculate binary classification metrics with bad risk as positive class."""
    y_true_array = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_array, predictions, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_array, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, predictions)),
        "precision_bad": float(precision_score(y_true_array, predictions, zero_division=0)),
        "recall_bad": float(recall_score(y_true_array, predictions, zero_division=0)),
        "f1_bad": float(f1_score(y_true_array, predictions, zero_division=0)),
        "f2_bad": float(fbeta_score(y_true_array, predictions, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_array, probabilities)),
        "average_precision": float(average_precision_score(y_true_array, probabilities)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def choose_f2_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    """Tune a probability threshold using training-only out-of-fold predictions."""
    y_true_array = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    thresholds = np.linspace(0.05, 0.95, 181)
    scored = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = fbeta_score(y_true_array, predictions, beta=2, zero_division=0)
        precision = precision_score(y_true_array, predictions, zero_division=0)
        scored.append((float(score), float(precision), float(threshold)))

    # Prefer precision and then the higher threshold in an F2 tie.
    best_f2, _, best_threshold = max(scored, key=lambda item: (item[0], item[1], item[2]))
    return best_threshold, best_f2


def save_evaluation_plots(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: str | Path,
) -> None:
    """Save confusion matrix, ROC, and precision-recall curve figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["Good (0)", "Bad (1)"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(f"Confusion matrix (threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    RocCurveDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title("ROC curve")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title("Precision-recall curve")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)
