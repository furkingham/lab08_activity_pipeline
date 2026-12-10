"""Command-line training entry point.

Loads a raw sensor CSV, builds feature windows, reports subject-aware
cross-validation scores with a bootstrap interval, then fits a final model on
all windows and exports it as JSON.

Usage::

    python -m activity.train <csv> [--out model.json] [--step 100]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load
from .evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from .export import export_model
from .windows import FEATURES, make_windows

__all__ = ["main"]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m activity.train",
        description="Train and export the activity classifier.",
    )
    parser.add_argument("csv", help="raw sensor CSV to train on")
    parser.add_argument(
        "--out",
        default="model.json",
        help="where to write the exported model (default: model.json)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=100,
        help="window step in samples; smaller than the window size overlaps (default: 100)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Train, evaluate, export and return the headline metrics.

    Prints the mean and standard deviation of the grouped 5-fold macro-F1 and
    the 95 % bootstrap interval over subjects. The returned dict contains
    ``cv_mean``, ``cv_std`` and ``ci`` as ``(low, high)``.
    """
    args = _parse_args(argv)

    df = load(args.csv)
    windows = make_windows(df, step=args.step)

    model = make_model()
    scores = group_cv_scores(model, windows, n_splits=5)
    cv_mean = float(scores.mean())
    cv_std = float(scores.std())

    predictions = out_of_fold(model, windows, n_splits=5)
    _, low, high = bootstrap_ci(
        windows["activity"],
        predictions,
        windows["subject_id"],
    )

    print(f"group 5-fold macro-F1: {cv_mean:.3f} ± {cv_std:.3f}")
    print(f"95% bootstrap interval: [{low:.3f}, {high:.3f}]")

    model.fit(windows[FEATURES], windows["activity"])
    export_model(model, Path(args.out))
    print(f"wrote model to {args.out}")

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "ci": (low, high),
    }


if __name__ == "__main__":
    main()
