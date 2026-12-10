"""Windowing and per-window feature extraction.

Turns a cleaned recording frame into fixed-size windows and computes the six
features used by the classifier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]

__all__ = ["FEATURES", "window_features", "make_windows"]


def window_features(part: pd.DataFrame) -> dict:
    """Compute the feature dict for one window.

    The window must contain the columns ``recording_id, subject_id, activity,
    t_ms, ax, ay, az``. The acceleration magnitude is computed inside the
    function, so ``acc_mag`` is not required. The standard deviation uses the
    sample definition (n - 1), matching Lab 7 / pandas default.
    """
    ax = part["ax"]
    ay = part["ay"]
    az = part["az"]
    mag = np.sqrt(ax**2 + ay**2 + az**2)
    return {
        "mag_mean": float(mag.mean()),
        "mag_std": float(mag.std()),
        "mag_range": float(mag.max() - mag.min()),
        "ax_mean": float(ax.mean()),
        "ay_mean": float(ay.mean()),
        "az_mean": float(az.mean()),
    }


def make_windows(df: pd.DataFrame, size: int = 100, step: int = 100) -> pd.DataFrame:
    """Split recordings into fixed-size windows and extract features.

    Windows are created per ``recording_id``. Each window contains ``size``
    consecutive samples starting every ``step`` samples within its recording.
    Windows never cross recording boundaries and incomplete trailing windows are
    dropped. ``start`` is the 0-based position of the window's first row within
    its recording (not ``t_ms``). ``activity`` and ``subject_id`` are taken from
    the first row of the window.

    Raises ``ValueError`` if ``size`` or ``step`` is not positive.
    """
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    rows: list[dict] = []
    for rid in sorted(df["recording_id"].unique()):
        g = df[df["recording_id"] == rid].reset_index(drop=True)
        for start in range(0, len(g) - size + 1, step):
            part = g.iloc[start : start + size]
            row = {
                "recording_id": rid,
                "subject_id": part["subject_id"].iloc[0],
                "activity": part["activity"].iloc[0],
                "start": start,
            }
            row.update(window_features(part))
            rows.append(row)

    return pd.DataFrame(rows, columns=["recording_id", "subject_id", "activity", "start", *FEATURES])
