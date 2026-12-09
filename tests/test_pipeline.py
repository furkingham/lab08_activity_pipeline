# Lab 8 - provided tests. Do not change this file: the TAs grade with the original.
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from activity.data import LABELS, prepare
from activity.evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from activity.export import model_to_dict
from activity.train import main
from activity.windows import FEATURES, make_windows

MINI = Path(__file__).parent / "fixtures" / "mini_sensor_SYNTHETIC.csv"


@pytest.fixture(scope="module")
def clean():
    return prepare(pd.read_csv(MINI))


@pytest.fixture(scope="module")
def windows(clean):
    return make_windows(clean)


def rec(rid, subject, activity, n, ax=0.0):
    return pd.DataFrame({"recording_id": rid, "subject_id": subject, "activity": activity, "position": "pocket",
                         "t_ms": np.arange(n) * 20, "ax": ax, "ay": 9.81, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": 0.0})


# ---------------------------------------------------------------- data
def test_prepare_cleans_duplicates_labels_spikes_and_gaps():
    raw = pd.concat([rec("R1", "S01", " Walk", 3), rec("R1", "S01", " Walk", 3)])  # duplicates
    raw = pd.concat([raw, rec("R2", "S01", "SIT", 2)], ignore_index=True)
    raw.loc[len(raw)] = ["R2", "S01", "SIT", "pocket", 60, 60.0, 60.0, 0.0, 0.0, 0.0, 0.0]   # spike
    raw.loc[len(raw)] = ["R2", "S01", "SIT", "pocket", 80, np.nan, 9.81, 0.0, 0.0, 0.0, 0.0]  # missing ax
    out = prepare(raw)
    assert len(out) == 5
    assert set(out["activity"]) == {"walking", "sitting"}
    assert "acc_mag" in out.columns and out["acc_mag"].max() <= 50


def test_prepare_keeps_input_sorts_and_reindexes():
    raw = pd.concat([rec("R2", "S01", "sitting", 2), rec("R1", "S01", "sitting", 2)], ignore_index=True)
    before = raw.copy()
    out = prepare(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert list(out["recording_id"]) == ["R1", "R1", "R2", "R2"]
    assert list(out.index) == [0, 1, 2, 3]


# ---------------------------------------------------------------- windows
def test_windows_without_overlap(clean):
    w = make_windows(clean, size=100, step=100)
    per_rec = clean.groupby("recording_id").size() // 100
    assert len(w) == per_rec.sum()
    assert list(w.columns) == ["recording_id", "subject_id", "activity", "start", *FEATURES]


def test_windows_with_overlap():
    df = rec("R1", "S01", "walking", 250)
    w = make_windows(df, size=100, step=50)
    assert list(w["start"]) == [0, 50, 100, 150]


def test_windows_never_cross_recordings():
    df = pd.concat([rec("R1", "S01", "walking", 150), rec("R2", "S02", "sitting", 150)], ignore_index=True)
    w = make_windows(df, size=100, step=50)
    assert list(w["recording_id"]) == ["R1", "R1", "R2", "R2"]
    assert list(w["activity"]) == ["walking", "walking", "sitting", "sitting"]


def test_window_features_match_lab7():
    df = pd.DataFrame({"recording_id": "R1", "subject_id": "S01", "activity": "walking", "t_ms": [0, 20, 40],
                       "ax": [3.0, 0.0, 0.0], "ay": [4.0, 0.0, 6.0], "az": [0.0, 10.0, 8.0]})
    f = make_windows(df, size=3, step=3).iloc[0]
    assert f["mag_mean"] == pytest.approx(25 / 3)
    assert f["mag_std"] == pytest.approx(2.886751345948129)
    assert f["mag_range"] == pytest.approx(5.0)
    assert (f["ax_mean"], f["ay_mean"], f["az_mean"]) == pytest.approx((1.0, 10 / 3, 6.0))


def test_windows_reject_bad_arguments():
    with pytest.raises(ValueError):
        make_windows(rec("R1", "S01", "walking", 10), size=0)
    with pytest.raises(ValueError):
        make_windows(rec("R1", "S01", "walking", 10), size=5, step=0)


# ---------------------------------------------------------------- evaluation
def test_model_scales_inside_the_pipeline():
    m = make_model()
    assert isinstance(m, Pipeline)
    assert isinstance(m[0], StandardScaler)


def test_group_cv_scores(windows):
    s = group_cv_scores(make_model(), windows, n_splits=3)
    assert len(s) == 3 and np.all((s >= 0) & (s <= 1))


def test_group_cv_really_groups(windows, monkeypatch):
    """Every test fold must contain only subjects that are not in its training part."""
    from sklearn import model_selection
    seen = []
    real = model_selection.GroupKFold.split

    def spy(self, X, y=None, groups=None):
        for train, test in real(self, X, y, groups):
            g = np.asarray(groups)
            seen.append(set(g[train]) & set(g[test]))
            yield train, test

    monkeypatch.setattr(model_selection.GroupKFold, "split", spy)
    group_cv_scores(make_model(), windows, n_splits=3)
    assert seen and all(not overlap for overlap in seen), "use GroupKFold with groups=subject_id"


def test_out_of_fold_predictions(windows):
    pred = out_of_fold(make_model(), windows, n_splits=3)
    assert len(pred) == len(windows)
    assert set(pred) <= set(LABELS)


def test_bootstrap_is_reproducible_and_ordered(windows):
    pred = out_of_fold(make_model(), windows, n_splits=3)
    a = bootstrap_ci(windows["activity"], pred, windows["subject_id"], n_boot=200, seed=1)
    b = bootstrap_ci(windows["activity"], pred, windows["subject_id"], n_boot=200, seed=1)
    assert a == b
    point, low, high = a
    assert 0 <= low <= high <= 1
    assert low - 0.1 <= point <= high + 0.1


def test_bootstrap_of_perfect_predictions():
    y = ["walking", "sitting"] * 10
    groups = [f"S{i % 5}" for i in range(20)]
    assert bootstrap_ci(y, y, groups, n_boot=50, seed=0) == (1.0, 1.0, 1.0)


# ---------------------------------------------------------------- export + CLI
def test_export_reproduces_predict_proba(windows):
    m = make_model().fit(windows[FEATURES], windows["activity"])
    d = model_to_dict(m)
    assert d["features"] == FEATURES and set(d) == {"features", "mean", "scale", "classes", "coef", "intercept"}
    z = (windows[FEATURES].to_numpy() - np.array(d["mean"])) / np.array(d["scale"])
    logits = z @ np.array(d["coef"]).T + np.array(d["intercept"])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert np.allclose(p, m.predict_proba(windows[FEATURES]))


def test_command_line_writes_model(tmp_path):
    out = tmp_path / "model.json"
    result = main([str(MINI), "--out", str(out), "--step", "50"])
    assert out.exists()
    low, high = result["ci"]
    assert 0 <= low <= high <= 1
    assert 0 <= result["cv_mean"] <= 1
