"""Command-line entry point: run the benchmark and write tables and figures."""

import argparse
from pathlib import Path

from .classical import run_classical
from .data import load_reviews, split_reviews
from .evaluation import mcnemar_tests, sample_errors, summarize
from .plots import plot_comparison, plot_confusion_matrices, plot_roc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="fake-review-detection", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fake_reviews.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--transformers", action="store_true",
                        help="also train DistilBERT, RoBERTa, and Robust RoBERTa (GPU recommended)")
    parser.add_argument("--train-samples", type=int, default=6000,
                        help="reviews used to fine-tune DistilBERT and RoBERTa")
    parser.add_argument("--robust-samples", type=int, default=500,
                        help="reviews paraphrased to train Robust RoBERTa")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    split = split_reviews(load_reviews(args.data))
    print(f"Train {len(split.X_train)}, validation {len(split.X_val)}, test {len(split.X_test)}")

    print("Classical detectors")
    predictions, cv_scores = run_classical(split)
    if args.transformers:
        from .transformers_models import run_transformers

        print("Transformer detectors")
        predictions |= run_transformers(split, args.train_samples, args.robust_samples)

    summary = summarize(split.y_test, predictions, cv_scores)
    significance = mcnemar_tests(split.y_test, predictions)
    best = summary.loc[summary["Test Acc"].idxmax(), "Model"]
    errors = sample_errors(split.X_test, split.y_test, predictions[best])

    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "results_summary.csv", index=False)
    significance.to_csv(args.output_dir / "mcnemar.csv", index=False)
    errors.to_csv(args.output_dir / "error_analysis.csv", index=False)
    plot_comparison(summary, figures / "model_comparison.png")
    plot_roc(split.y_test, predictions, figures / "roc_curves.png")
    plot_confusion_matrices(split.y_test, predictions, figures / "confusion_matrices.png")

    print(f"\n{summary.round(4).to_string(index=False)}")
    print(f"\nMcNemar tests\n{significance.to_string(index=False)}")
    print(f"\nTables and figures written to {args.output_dir}/")
