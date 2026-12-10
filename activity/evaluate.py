"""Model definition and subject-aware evaluation.

The scaler lives inside the :class:`~sklearn.pipeline.Pipeline`, so it is fitted
only on the training part of each fold. Folds are grouped by ``subject_id`` with
``GroupKFold``: windows from one subject never appear on both sides of a split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .windows import FEATURES

__all__ = ["make_model", "group_cv_scores", "out_of_fold", "bootstrap_ci"]


def make_model() -> Pipeline:
    """Return an unfitted scaler + logistic-regression pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def group_cv_scores(model: Pipeline, windows: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Return the macro-F1 of every grouped cross-validation fold.

    The split is ``GroupKFold`` grouped by ``subject_id``. ``cross_val_score``
    clones the pipeline for each fold, so the scaler is fitted inside the fold.
    """
    scores = cross_val_score(
        clone(model),
        windows[FEATURES],
        windows["activity"],
        groups=windows["subject_id"],
        cv=GroupKFold(n_splits=n_splits),
        scoring="f1_macro",
    )
    return np.asarray(scores)


def out_of_fold(model: Pipeline, windows: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Return out-of-fold predictions aligned with the rows of ``windows``.

    The folds are exactly the ``GroupKFold`` folds used by
    :func:`group_cv_scores`; a fresh clone of ``model`` is fitted per fold.
    """
    X = windows[FEATURES]
    y = windows["activity"]
    groups = windows["subject_id"]

    predictions = np.empty(len(windows), dtype=object)
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train], y.iloc[train])
        predictions[test] = fold_model.predict(X.iloc[test])
    return predictions


def bootstrap_ci(
    y_true,
    y_pred,
    groups,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap the macro-F1 over subjects.

    Subjects are drawn with replacement and the macro-F1 is recomputed on all
    rows of the drawn subjects. The interval is the percentile interval of the
    bootstrap distribution. ``point`` is the macro-F1 over all rows.

    Returns ``(point, low, high)`` as floats. The same ``seed`` always produces
    the same result.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)

    point = float(f1_score(y_true, y_pred, average="macro"))

    subjects, row_subject = np.unique(groups, return_inverse=True)
    rows_by_subject = [np.flatnonzero(row_subject == i) for i in range(len(subjects))]

    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=float)
    for boot in range(n_boot):
        drawn = rng.integers(0, len(subjects), size=len(subjects))
        rows = np.concatenate([rows_by_subject[i] for i in drawn])
        scores[boot] = f1_score(y_true[rows], y_pred[rows], average="macro")

    tail = (1.0 - level) / 2.0
    low, high = np.percentile(scores, [100.0 * tail, 100.0 * (1.0 - tail)])
    return point, float(low), float(high)
