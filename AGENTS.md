## Project
COMP 205 Lab 8. We refactor messy_pipeline.py into a tested Python package called activity, which classifies sitting, standing, walking and stairs from phone accelerometer data. SPEC.md defines the required names and behaviour.

## Commands
- Install: pip install -e ".[dev]"
- Test: python -m pytest -q
- Train: python -m activity.train <csv> --out model.json

## Structure
- activity/: data, windows, evaluate, export, train modules
- tests/: provided tests and my own tests in test_own.py
- docs/adr/: decision records

## Rules
- Work on one module per request.
- Never edit tests/test_pipeline.py, tests/test_repo.py or tests/fixtures/.
- Never read or commit data/ or model.json.
- Fit the scaler inside the Pipeline and split by subject_id with GroupKFold.