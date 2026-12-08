"""Training, cross-validation, threshold tuning, and model persistence."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .data import FEATURE_COLUMNS, load_dataset, prepare_features_and_target
from .evaluation import classification_metrics, choose_f2_threshold, save_evaluation_plots
from .fairness import calculate_group_gaps, fairness_audit
from .preprocessing import build_preprocessor

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
SCORING = "average_precision"


def _model_search_spaces() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return estimator and randomized-search distributions for each model."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [2, 3, 5, 8, None],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__min_samples_leaf": [2, 5, 10, 20],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", 0.8],
                "model__class_weight": ["balanced", "balanced_subsample"],
            },
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", 0.8],
                "model__class_weight": ["balanced", "balanced_subsample"],
            },
        ),
    }


def _save_eda_figures(df: pd.DataFrame, output_dir: Path) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Risk"].value_counts().reindex(["good", "bad"])
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Target distribution")
    ax.set_xlabel("Risk")
    ax.set_ylabel("Number of applications")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(figures_dir / "target_distribution.png", dpi=160)
    plt.close(fig)

    missing_pct = df.isna().mean().mul(100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_pct[missing_pct > 0].sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Missing values by feature")
    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("Column")
    fig.tight_layout()
    fig.savefig(figures_dir / "missing_values.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    df.boxplot(column="Credit amount", by="Risk", ax=ax)
    ax.set_title("Credit amount by observed risk class")
    ax.set_xlabel("Risk")
    ax.set_ylabel("Credit amount")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(figures_dir / "credit_amount_by_risk.png", dpi=160)
    plt.close(fig)


def run_training(
    data_path: str | Path,
    output_dir: str | Path,
    n_iter: int = 10,
    cv_splits: int = CV_SPLITS,
) -> dict[str, Any]:
    """Train and evaluate candidate pipelines, then save the selected artifact.

    The held-out test partition is never used for hyperparameter or threshold
    selection. The final model is selected by mean CV average precision.
    """
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")

    output_dir = Path(output_dir)
    artifact_dir = output_dir / "artifacts"
    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    for directory in [artifact_dir, reports_dir, figures_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    X, y, sex = prepare_features_and_target(df)
    if "Sex" in X.columns:
        raise AssertionError("Sex must be excluded from model features.")

    X_train, X_test, y_train, y_test, sex_train, sex_test = train_test_split(
        X,
        y,
        sex,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    model_spaces = _model_search_spaces()
    comparison_rows: list[dict[str, Any]] = []
    fitted_searches: dict[str, RandomizedSearchCV] = {}

    # A simple majority-prior baseline provides a reference point.
    dummy = DummyClassifier(strategy="prior")
    dummy_oof_probabilities = cross_val_predict(
        dummy, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    dummy_cv_ap = float(average_precision_score(y_train, dummy_oof_probabilities))
    dummy.fit(X_train, y_train)
    dummy_test_probabilities = dummy.predict_proba(X_test)[:, 1]
    dummy_metrics = classification_metrics(y_test, dummy_test_probabilities, threshold=0.5)
    comparison_rows.append(
        {
            "model": "Dummy Baseline (prior)",
            "cv_average_precision": dummy_cv_ap,
            "test_average_precision": dummy_metrics["average_precision"],
            "test_roc_auc": dummy_metrics["roc_auc"],
            "test_precision_at_0_5": dummy_metrics["precision_bad"],
            "test_recall_at_0_5": dummy_metrics["recall_bad"],
            "test_f1_at_0_5": dummy_metrics["f1_bad"],
            "best_params": "No tuning; predicts training-set class prior",
        }
    )

    for model_name, (estimator, distributions) in model_spaces.items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
        )
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=distributions,
            n_iter=n_iter,
            scoring=SCORING,
            cv=cv,
            n_jobs=-1,
            refit=True,
            random_state=RANDOM_STATE,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        fitted_searches[model_name] = search

        test_probabilities = search.best_estimator_.predict_proba(X_test)[:, 1]
        test_metrics = classification_metrics(y_test, test_probabilities, threshold=0.5)
        comparison_rows.append(
            {
                "model": model_name,
                "cv_average_precision": float(search.best_score_),
                "test_average_precision": test_metrics["average_precision"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_precision_at_0_5": test_metrics["precision_bad"],
                "test_recall_at_0_5": test_metrics["recall_bad"],
                "test_f1_at_0_5": test_metrics["f1_bad"],
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )

    # Choose strictly by cross-validation average precision, never by test scores.
    best_name = max(fitted_searches, key=lambda name: fitted_searches[name].best_score_)
    best_search = fitted_searches[best_name]
    best_pipeline = best_search.best_estimator_

    # Threshold selection uses out-of-fold probabilities from training data only.
    oof_probabilities = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold, training_oof_f2 = choose_f2_threshold(y_train, oof_probabilities)

    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, test_probabilities, threshold=threshold)
    test_metrics_default = classification_metrics(y_test, test_probabilities, threshold=0.5)
    test_predictions = (test_probabilities >= threshold).astype(int)

    audit = fairness_audit(y_test, test_predictions, sex_test)
    group_gaps = calculate_group_gaps(audit)

    # Save the full fitted pipeline: imputation, scaling, encoding, and estimator.
    artifact = {
        "pipeline": best_pipeline,
        "threshold": float(threshold),
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "target_mapping": {"good": 0, "bad": 1},
        "positive_class": "bad",
        "sensitive_feature_excluded": "Sex",
        "random_state": RANDOM_STATE,
    }
    model_path = artifact_dir / "best_model.joblib"
    joblib.dump(artifact, model_path)

    metadata = {
        "model_name": best_name,
        "threshold": float(threshold),
        "threshold_objective": "F2 maximized on training-only out-of-fold probabilities",
        "training_oof_f2": float(training_oof_f2),
        "selection_metric": SCORING,
        "cv_splits": int(cv_splits),
        "randomized_search_iterations_per_model": int(n_iter),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "features_used": FEATURE_COLUMNS,
        "features_excluded": ["Sex", "Unnamed: 0"],
        "numeric_features": ["Age", "Credit amount", "Duration"],
        "categorical_features": ["Job", "Housing", "Saving accounts", "Checking account", "Purpose"],
        "target_mapping": {"good": 0, "bad": 1},
        "target_counts": {str(k): int(v) for k, v in df["Risk"].value_counts().items()},
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items() if v > 0},
        "best_parameters": best_search.best_params_,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "test_metrics_at_tuned_threshold": test_metrics,
        "test_metrics_at_0_5": test_metrics_default,
        "fairness_group_gaps": group_gaps,
        "note": "Sex was used only for descriptive subgroup auditing, not as a model input.",
    }

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "cv_average_precision", ascending=False
    )
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    audit.to_csv(reports_dir / "fairness_audit.csv", index=False)
    with (reports_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)
    with (reports_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    _save_eda_figures(df, reports_dir)
    save_evaluation_plots(y_test, test_probabilities, threshold, figures_dir)

    return {
        "model_name": best_name,
        "threshold": float(threshold),
        "training_oof_f2": float(training_oof_f2),
        "test_metrics": test_metrics,
        "test_metrics_default": test_metrics_default,
        "comparison": comparison,
        "fairness_audit": audit,
        "metadata": metadata,
        "model_path": str(model_path),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
