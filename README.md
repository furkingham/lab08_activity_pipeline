# Lab 8 — activity pipeline (green zone)

`messy_pipeline.py` works, but it is one long script with two evaluation mistakes.
Turn it into the tested package described in `SPEC.md`, with a coding agent (OpenCode), on a branch,
and merge it into `main` through a pull request with green CI. See LAB08.pdf.

    pip install -e ".[dev]"
    python -m pytest -q
    python -m activity.train data/class_sensor.csv --out model.json

`data/` and `model.json` are in `.gitignore` — never commit data or models.
