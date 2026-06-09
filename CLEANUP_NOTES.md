# Cleanup Notes

This cleaned package is intended to preserve the project's code, saved data, trained artifacts, and analysis outputs while removing obvious local-machine clutter.

## Removed
- bundled virtual environment: `.venv/`
- Python cache folders / bytecode: `__pycache__/`, `*.pyc`, `*.pyo`
- macOS metadata: `.DS_Store`
- CatBoost local log folder: `catboost_info/`
- temporary smoke-test database: `data/smoke_test.db`

## Added
- `.gitignore` for common local clutter
- `requirements.txt` based on the bundled environment versions found in the original package
- `MODEL_VERSION_SUMMARY.md` documenting the action-model and size-model families

## Intentionally preserved
- all model-version code paths (`v1`, `v2`, `v3`, `v4`)
- saved trained artifacts under `data/trained_models*`
- benchmark sets, benchmark runs, benchmark analyses, eval runs, cycle summaries, and version-comparison outputs
- backup databases and historical outputs

## Non-goals
- no code logic was changed
- no saved result files were regenerated
- no model artifacts were retrained or overwritten
