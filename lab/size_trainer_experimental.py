from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.size_model_features import build_size_feature_dict, categorical_columns_for_size_model, feature_columns_for_size_model
from lab.trainer import TrainingRow, load_training_rows

try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, median_absolute_error
    from sklearn.model_selection import KFold
except ImportError as exc:
    raise ImportError("lab/size_trainer_experimental.py requires pandas, numpy, and scikit-learn.") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "trained_models_size_experimental"
SUMMARY_PATH = OUTPUT_DIR / "training_summary_size_experimental.json"
RANDOM_SEED = 42
MIN_SIZE_ROWS = 20

SIZE_MODEL_SPECS = [
    ("open_bet_size_model_experimental", "open_bet_size_model_experimental.pkl", "open_bet", "open_action", "b", "size_pct_pot"),
    ("raise_vs_bet_size_model_experimental", "raise_vs_bet_size_model_experimental.pkl", "raise_vs_bet", "facing_bet", "r", "raise_multiple_vs_facing"),
    ("reraise_vs_raise_size_model_experimental", "reraise_vs_raise_size_model_experimental.pkl", "reraise_vs_raise", "facing_raise", "r", "reraise_multiple_vs_facing"),
]


@dataclass(slots=True)
class SizeTrainingResultExperimental:
    model_name: str
    trained: bool
    rows: int
    cv_folds: int
    cv_mae: float | None
    cv_median_ae: float | None
    target: str
    model_path: str | None
    note: str | None = None



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()



def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)



def _prepare_design_matrices(train_frame: pd.DataFrame, test_frame: pd.DataFrame | None = None, categorical_columns: list[str] | None = None):
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    train_frame = train_frame.copy()
    test_frame = None if test_frame is None else test_frame.copy()
    frames = [train_frame] + ([test_frame] if test_frame is not None else [])

    for frame in frames:
        for col in frame.columns:
            if is_bool_dtype(frame[col]):
                frame[col] = frame[col].astype(int)

    auto_cats = set(categorical_columns or [])
    for frame in frames:
        for col in frame.columns:
            if col in auto_cats:
                continue
            if not is_numeric_dtype(frame[col]):
                auto_cats.add(col)

    categorical_columns = sorted(auto_cats)
    for frame in frames:
        for col in categorical_columns:
            if col in frame.columns:
                frame[col] = frame[col].astype("string").fillna("__MISSING__")

    train_enc = pd.get_dummies(train_frame, columns=categorical_columns, dummy_na=False)
    if test_frame is not None:
        test_enc = pd.get_dummies(test_frame, columns=categorical_columns, dummy_na=False)
        feature_columns = sorted(set(train_enc.columns) | set(test_enc.columns))
        train_enc = train_enc.reindex(columns=feature_columns, fill_value=0.0).fillna(0.0)
        test_enc = test_enc.reindex(columns=feature_columns, fill_value=0.0).fillna(0.0)
        return train_enc.astype(float), test_enc.astype(float), feature_columns

    feature_columns = list(train_enc.columns)
    train_enc = train_enc.reindex(columns=feature_columns, fill_value=0.0).fillna(0.0)
    return train_enc.astype(float), None, feature_columns



def _make_regressor() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        loss="huber",
        learning_rate=0.04,
        n_estimators=250,
        max_depth=3,
        subsample=0.85,
        random_state=RANDOM_SEED,
    )



def _build_dataframe(rows: list[TrainingRow], *, model_kind: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_size_model(model_kind)
    categorical_columns = categorical_columns_for_size_model(model_kind)
    payload = []
    for row in rows:
        source = build_size_feature_dict(row.features, model_kind)
        item = {}
        for col in feature_columns:
            value = source.get(col)
            if isinstance(value, bool):
                value = int(value)
            if col in categorical_columns:
                item[col] = "NA" if value is None else str(value)
            else:
                item[col] = value
        payload.append(item)
    return pd.DataFrame(payload, columns=feature_columns), categorical_columns



def _select_rows(rows: list[TrainingRow], node: str, action: str, target_attr: str) -> list[TrainingRow]:
    return [row for row in rows if row.node == node and row.action == action and getattr(row, target_attr) is not None]



def _train_one(rows: list[TrainingRow], *, model_name: str, artifact_filename: str, model_kind: str, target_attr: str) -> SizeTrainingResultExperimental:
    if len(rows) < MIN_SIZE_ROWS:
        return SizeTrainingResultExperimental(model_name, False, len(rows), 0, None, None, target_attr, None, f"Need at least {MIN_SIZE_ROWS} rows.")

    X_raw, cat_cols = _build_dataframe(rows, model_kind=model_kind)
    y = np.array([float(getattr(r, target_attr)) for r in rows], dtype=float)
    splitter = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=RANDOM_SEED)
    maes: list[float] = []
    medians: list[float] = []
    n_splits = 0
    for train_idx, test_idx in splitter.split(X_raw):
        n_splits += 1
        X_train_raw = X_raw.iloc[train_idx].copy()
        X_test_raw = X_raw.iloc[test_idx].copy()
        X_train, X_test, feature_columns = _prepare_design_matrices(X_train_raw, X_test_raw, categorical_columns=cat_cols)
        model = _make_regressor()
        model.fit(X_train, y[train_idx])
        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        maes.append(float(mean_absolute_error(y[test_idx], preds)))
        medians.append(float(median_absolute_error(y[test_idx], preds)))

    X_full, _, feature_columns = _prepare_design_matrices(X_raw, None, categorical_columns=cat_cols)
    model = _make_regressor()
    model.fit(X_full, y)
    output_path = OUTPUT_DIR / artifact_filename
    raw_importances = getattr(model, "feature_importances_", None)
    feature_importance = None
    if raw_importances is not None:
        feature_importance = {col: float(val) for col, val in zip(feature_columns, raw_importances)}
    _save_pickle(
        output_path,
        {
            "model_type": "size_regressor_experimental",
            "model_name": model_name,
            "trained_at": _utc_now_iso(),
            "feature_columns_raw": list(X_raw.columns),
            "categorical_feature_columns": list(cat_cols),
            "feature_columns_encoded": list(feature_columns),
            "row_count": len(rows),
            "cv_folds": n_splits,
            "cv_mae": float(np.mean(maes)),
            "cv_median_ae": float(np.mean(medians)),
            "target": target_attr,
            "feature_importance": feature_importance,
            "model": model,
        },
    )
    return SizeTrainingResultExperimental(model_name, True, len(rows), n_splits, float(np.mean(maes)), float(np.mean(medians)), target_attr, str(output_path), "Experimental one-hot + huber gradient boosting size model.")



def train_all_size_models_experimental(db: CalibrationDB | None = None) -> dict[str, Any]:
    _ensure_output_dir()
    rows = load_training_rows(db=db or CalibrationDB())
    results: list[dict[str, Any]] = []
    for model_name, artifact_filename, model_kind, node, action, target_attr in SIZE_MODEL_SPECS:
        selected = _select_rows(rows, node, action, target_attr)
        results.append(asdict(_train_one(selected, model_name=model_name, artifact_filename=artifact_filename, model_kind=model_kind, target_attr=target_attr)))
    summary = {
        "trained_at": _utc_now_iso(),
        "size_model_results": results,
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
