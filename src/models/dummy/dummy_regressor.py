"""Mean and median Dummy Regressor baselines for accessibility loss."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor

from src.models.model_evaluation import load_dataset, evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=PROJECT_ROOT / "data" / "processed" / "ml_dataset",
                        help="Original ML ZIP or extracted ml_dataset directory")
    parser.add_argument("--features", default=PROJECT_ROOT / "data" / "processed" / "features",
                        help="Optional feature ZIP or directory for provenance verification")
    parser.add_argument("--output", default=PROJECT_ROOT / "outputs" / "dummy_regressor")
    parser.add_argument("--strategy", choices=["mean", "median", "both"], default="both")
    parser.add_argument("--cv-only", action="store_true", help="Do not access test scores")
    args = parser.parse_args()

    data = load_dataset(args.dataset, args.features)
    strategies = ["mean", "median"] if args.strategy == "both" else [args.strategy]
    root = Path(args.output)
    summaries, scores = [], []
    print(f"Target: {data.target}; training: {len(data.train)}; test: {len(data.test)}")
    for strategy in strategies:
        name = f"dummy_{strategy}"
        baseline = DummyRegressor(strategy=strategy)
        fold_scores, summary = evaluate_model(baseline, data, name, root / strategy,
                                               evaluate_test=not args.cv_only)
        summaries.append(summary)
        scores.append(fold_scores)
        print(f"\n{name}:\n{summary.to_string(index=False, float_format=lambda x: f'{x:.9f}')}")
    pd.concat(summaries, ignore_index=True).to_csv(root / "metrics_summary.csv", index=False)
    pd.concat(scores, ignore_index=True).to_csv(root / "metrics.csv", index=False)
    print(f"\nSaved evaluation outputs in {root.resolve()}")


if __name__ == "__main__":
    main()
