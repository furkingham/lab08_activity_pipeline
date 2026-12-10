"""Loading and cleaning accelerometer recordings.

`prepare` turns a raw sensor frame into the canonical form used by the rest of
the package: one row per sample, sorted by recording and time, with normalised
activity labels, an `acc_mag` column and non-physical samples removed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["sitting", "standing", "walking", "stairs"]

# Short labels that appear in raw exports, mapped to their full names.
_SHORT_FORMS = {"walk": "walking", "sit": "sitting", "stand": "standing", "stair": "stairs"}

# Accelerations above this magnitude are treated as sensor spikes.
_MAX_ACC_MAG = 50.0

_AXES = ["ax", "ay", "az"]

__all__ = ["LABELS", "prepare", "load"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw sensor frame without mutating the caller's frame.

    Drops exact duplicate rows, sorts by recording and time, normalises the
    activity labels, adds `acc_mag`, drops rows with a missing axis or an
    implausible magnitude, and returns a freshly indexed frame.
    """
    out = df.copy(deep=True)
    out = out.drop_duplicates()
    out = out.sort_values(["recording_id", "t_ms"], kind="stable")
    out["activity"] = out["activity"].str.strip().str.lower().replace(_SHORT_FORMS)
    out["acc_mag"] = np.sqrt(out["ax"] ** 2 + out["ay"] ** 2 + out["az"] ** 2)
    out = out.dropna(subset=_AXES)
    out = out[out["acc_mag"] <= _MAX_ACC_MAG]
    return out.reset_index(drop=True)


def load(path: str | Path) -> pd.DataFrame:
    """Read a CSV recording and return its cleaned frame."""
    return prepare(pd.read_csv(path))
