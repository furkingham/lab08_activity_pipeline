# Lab 8 specification — the `activity` package

Turn `messy_pipeline.py` into this package. The provided tests (`tests/test_pipeline.py`, `tests/test_repo.py`)
check exactly these names and behaviours.

## activity/data.py
- `LABELS = ["sitting", "standing", "walking", "stairs"]`
- `prepare(df) -> DataFrame`: drop exact duplicates; sort by `recording_id`, `t_ms`; activity stripped, lower-case,
  short forms mapped (walk, sit, stand, stair); add `acc_mag`; drop rows with a missing ax/ay/az or `acc_mag > 50`;
  fresh index. **The input must not change.**
- `load(path)`: `prepare(pd.read_csv(path))`.

## activity/windows.py
- `FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]`
- `window_features(part) -> dict` (std with n − 1, as in Lab 7). Must work on any frame with
  `recording_id, subject_id, activity, t_ms, ax, ay, az` — compute |a| inside, do not require `acc_mag`.
- `make_windows(df, size=100, step=100) -> DataFrame`: per recording, windows of `size` samples starting every
  `step` samples (step < size = overlap); never across two recordings; incomplete windows dropped; columns
  `recording_id, subject_id, activity, start, *FEATURES` (in this order); `start` = 0-based position of the
  window's first row within its recording (not `t_ms`); `activity`/`subject_id` = value of the first row;
  `ValueError` if size or step ≤ 0.

## activity/evaluate.py
- `make_model()`: a `Pipeline` of `StandardScaler` → `LogisticRegression(max_iter=1000)`.
- `group_cv_scores(model, windows, n_splits=5) -> ndarray`: macro-F1 per fold, **scikit-learn `GroupKFold` by subject_id** (not StratifiedGroupKFold or
  LeaveOneGroupOut — a test checks for GroupKFold).
- `out_of_fold(model, windows, n_splits=5) -> ndarray`: out-of-fold predictions, same folds.
- `bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=0, level=0.95) -> (point, low, high)`:
  percentile bootstrap **over subjects** (draw subjects with replacement, macro-F1 of their rows);
  `point` = macro-F1 of all rows; macro-F1 = `f1_score(..., average="macro")` over the labels present
  (no `labels=`); return a tuple of three floats; same seed → same result.

## activity/export.py
- `model_to_dict(pipeline) -> dict` with `features, mean, scale, classes, coef, intercept` (Lab 7 format).
- `export_model(pipeline, path)`.

## activity/train.py
- `main(argv=None) -> dict` for `python -m activity.train <csv> [--out model.json] [--step 100]`:
  prints the group 5-fold macro-F1 (mean ± std) and the 95 % bootstrap interval, fits on all windows,
  writes the model; returns `{"cv_mean", "cv_std", "ci": (low, high)}`.

## Repository
- `AGENTS.md` with the sections `## Project`, `## Commands` (mention pytest), `## Structure`, `## Rules` (≥ 80 words).
- `.gitignore` keeps `data/` and `model.json` out of git (already there — keep it).
- The work happens on a branch and reaches `main` through a **pull request** with green CI.
