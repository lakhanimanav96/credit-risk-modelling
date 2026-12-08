"""Command-line entry point for model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .modeling import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit risk classifier.")
    parser.add_argument(
        "--data", default="data/german_credit_data.csv", help="Path to the input CSV."
    )
    parser.add_argument(
        "--output", default=".", help="Repository/output directory for artifacts and reports."
    )
    parser.add_argument("--n-iter", type=int, default=10, help="Randomized-search iterations per model.")
    parser.add_argument("--cv", type=int, default=5, help="Number of stratified CV folds.")
    args = parser.parse_args()

    result = run_training(
        data_path=Path(args.data),
        output_dir=Path(args.output),
        n_iter=args.n_iter,
        cv_splits=args.cv,
    )
    print("\nTraining completed.")
    print(f"Selected model: {result['model_name']}")
    print(f"Probability threshold: {result['threshold']:.3f}")
    print(f"Rows: {result['n_rows']} total | {result['n_train']} train | {result['n_test']} test")
    print("Test metrics:")
    print(json.dumps(result["test_metrics"], indent=2))
    print(f"Model saved to: {result['model_path']}")


if __name__ == "__main__":
    main()
