"""Exporting a fitted pipeline to the Lab 7 JSON model format.

The exported arrays are enough to reproduce the classifier's probabilities
without scikit-learn: standardise the six features, apply the linear model and
take a softmax over the logits.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.pipeline import Pipeline

from .windows import FEATURES

__all__ = ["model_to_dict", "export_model"]


def model_to_dict(pipeline: Pipeline) -> dict:
    """Return the fitted scaler and classifier of ``pipeline`` as a dict.

    The pipeline must be fitted and laid out as ``StandardScaler`` followed by
    a linear classifier. The result contains the feature order, scaler mean and
    scale, class names, coefficients and intercepts.
    """
    scaler = pipeline[0]
    classifier = pipeline[-1]
    return {
        "features": list(FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": classifier.classes_.tolist(),
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
    }


def export_model(pipeline: Pipeline, path: str | Path) -> None:
    """Write ``pipeline`` to ``path`` as a JSON model file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(model_to_dict(pipeline), indent=2) + "\n",
        encoding="utf-8",
    )
