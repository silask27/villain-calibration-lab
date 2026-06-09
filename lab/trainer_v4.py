from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.trainer import _categorical_columns_for_node, _feature_columns_for_node
from lab.trainer_v3 import PreparedTrainingRowV3, load_training_rows_v3

try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import KFold
except ImportError as exc:
    raise ImportError(
        "lab/trainer_v4.py requires pandas, scikit-learn, and numpy."
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V4 = PROJECT_ROOT / "data" / "trained_models_v4"
TRAINING_SUMMARY_PATH_V4 = TRAINED_MODELS_DIR_V4 / "training_summary_v4.json"

RANDOM_SEED_V4 = 42
MIN_ACTION_ROWS_V4 = 25

OPEN_ACTION_MODEL_FILE = "open_action_prob_model_v4.pkl"
FACING_BET_CONTINUE_MODEL_FILE = "facing_bet_continue_prob_model_v4.pkl"
FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE = "facing_bet_raise_given_continue_prob_model_v4.pkl"
FACING_RAISE_CONTINUE_MODEL_FILE = "facing_raise_continue_prob_model_v4.pkl"
FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE = "facing_raise_reraise_given_continue_prob_model_v4.pkl"


@dataclass(slots=True)
class SoftActionTrainingRowV4:
    spot_id: str
    node: str
    features: dict[str, object]
    action_distribution: dict[str, float]
    hard_action: str
    villain_type: str
    street: str
    scenario_id: str
    labeling_mode: str
    is_distribution_label: bool
    sample_weight: float


@dataclass(slots=True)
class ActionTrainingResultV4:
    model_name: str
    trained: bool
    rows: int
    cv_folds: int
    cv_mae: float | None
    cv_rmse: float | None
    cv_weighted_mae: float | None
    model_path: str | None
    note: str | None = None


@dataclass(slots=True)
class V4Summary:
    trained_at: str
    action_rows_all_labels: int
    action_rows_distribution_labels: int
    action_rows_hard_labels: int
    node_counts: dict[str, int]
    villain_counts: dict[str, int]
    action_model_results: list[dict[str, Any]]
    target_strategy: str



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()



def _ensure_output_dir() -> None:
    TRAINED_MODELS_DIR_V4.mkdir(parents=True, exist_ok=True)



def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)



def load_action_training_rows_v4(db: CalibrationDB | None = None) -> list[SoftActionTrainingRowV4]:
    rows_v3 = load_training_rows_v3(db=db or CalibrationDB(), distribution_only=False)
    out: list[SoftActionTrainingRowV4] = []
    for row in rows_v3:
        out.append(
            SoftActionTrainingRowV4(
                spot_id=row.spot_id,
                node=row.node,
                features=dict(row.features),
                action_distribution=dict(row.target_distribution),
                hard_action=row.action,
                villain_type=row.villain_type,
                street=row.street,
                scenario_id=row.scenario_id,
                labeling_mode=row.labeling_mode,
                is_distribution_label=row.is_distribution_label,
                sample_weight=float(row.sample_weight),
            )
        )
    return out



def _build_dataframe(rows: list[SoftActionTrainingRowV4], *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = _feature_columns_for_node(node)
    cat_cols = _categorical_columns_for_node(node)
    payloads: list[dict[str, object]] = []
    for row in rows:
        entry: dict[str, object] = {}
        for col in feature_columns:
            value = row.features.get(col)
            if isinstance(value, bool):
                value = int(value)
            if col in cat_cols:
                entry[col] = "NA" if value is None else str(value)
            else:
                entry[col] = 0.0 if value is None else value
        payloads.append(entry)
    frame = pd.DataFrame(payloads, columns=feature_columns)
    return frame, list(cat_cols)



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



def _make_action_regressor() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        loss="huber",
        learning_rate=0.04,
        n_estimators=220,
        max_depth=3,
        subsample=0.85,
        random_state=RANDOM_SEED_V4,
    )



def _regression_oof_splits(n_rows: int) -> KFold:
    n_splits = min(5, n_rows)
    if n_splits < 3:
        raise ValueError("Need at least 3 rows for OOF regression.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED_V4)



def _train_soft_regressor(
    *,
    model_name: str,
    artifact_filename: str,
    node: str,
    rows: list[SoftActionTrainingRowV4],
    target: list[float],
    sample_weight: list[float],
    target_name: str,
    note: str | None = None,
) -> ActionTrainingResultV4:
    if len(rows) < MIN_ACTION_ROWS_V4:
        return ActionTrainingResultV4(model_name, False, len(rows), 0, None, None, None, None, f"Need at least {MIN_ACTION_ROWS_V4} rows to train this V4 model.")

    X_raw, cat_cols = _build_dataframe(rows, node=node)
    y = np.array(target, dtype=float)
    w = np.array(sample_weight, dtype=float)

    maes: list[float] = []
    rmses: list[float] = []
    wmaes: list[float] = []
    splitter = _regression_oof_splits(len(rows))
    n_splits = 0
    for train_idx, test_idx in splitter.split(X_raw):
        n_splits += 1
        X_train_raw = X_raw.iloc[train_idx].copy()
        X_test_raw = X_raw.iloc[test_idx].copy()
        X_train, X_test, feature_columns = _prepare_design_matrices(X_train_raw, X_test_raw, categorical_columns=cat_cols)
        model = _make_action_regressor()
        model.fit(X_train, y[train_idx], sample_weight=w[train_idx])
        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        preds = np.clip(preds, 0.0, 1.0)
        maes.append(float(mean_absolute_error(y[test_idx], preds)))
        rmses.append(float(np.sqrt(mean_squared_error(y[test_idx], preds))))
        wmaes.append(float(np.average(np.abs(y[test_idx] - preds), weights=w[test_idx])))

    X_full, _, feature_columns = _prepare_design_matrices(X_raw, None, categorical_columns=cat_cols)
    model = _make_action_regressor()
    model.fit(X_full, y, sample_weight=w)

    _ensure_output_dir()
    model_path = TRAINED_MODELS_DIR_V4 / artifact_filename
    raw_importances = getattr(model, "feature_importances_", None)
    feature_importance = None
    if raw_importances is not None:
        feature_importance = {col: float(val) for col, val in zip(feature_columns, raw_importances)}
    _save_pickle(
        model_path,
        {
            "model_type": "soft_probability_regressor_v4",
            "model_name": model_name,
            "trained_at": _utc_now_iso(),
            "node": node,
            "target_name": target_name,
            "feature_columns_raw": list(X_raw.columns),
            "categorical_feature_columns": list(cat_cols),
            "feature_columns_encoded": list(feature_columns),
            "row_count": len(rows),
            "distribution_label_rows": int(sum(1 for r in rows if r.is_distribution_label)),
            "hard_label_rows": int(sum(1 for r in rows if not r.is_distribution_label)),
            "predictor_framework": "lab/features.py flattened predictor set (same framework as v1)",
            "cv_folds": n_splits,
            "cv_mae": float(np.mean(maes)),
            "cv_rmse": float(np.mean(rmses)),
            "cv_weighted_mae": float(np.mean(wmaes)),
            "note": note,
            "feature_importance": feature_importance,
            "model": model,
        },
    )

    return ActionTrainingResultV4(
        model_name=model_name,
        trained=True,
        rows=len(rows),
        cv_folds=n_splits,
        cv_mae=float(np.mean(maes)),
        cv_rmse=float(np.mean(rmses)),
        cv_weighted_mae=float(np.mean(wmaes)),
        model_path=str(model_path),
        note=note,
    )



def train_all_models_v4(db: CalibrationDB | None = None) -> dict[str, Any]:
    _ensure_output_dir()
    rows = load_action_training_rows_v4(db=db)

    open_rows = [r for r in rows if r.node == "open_action"]
    fb_rows = [r for r in rows if r.node == "facing_bet"]
    fr_rows = [r for r in rows if r.node == "facing_raise"]

    action_results = [
        _train_soft_regressor(
            model_name="open_action_prob_model_v4",
            artifact_filename=OPEN_ACTION_MODEL_FILE,
            node="open_action",
            rows=open_rows,
            target=[r.action_distribution.get("b", 0.0) for r in open_rows],
            sample_weight=[r.sample_weight for r in open_rows],
            target_name="p_bet",
            note="V4 uses one-hot encoded gradient boosting, all labels, and the same flattened predictor framework as v1.",
        ),
        _train_soft_regressor(
            model_name="facing_bet_continue_prob_model_v4",
            artifact_filename=FACING_BET_CONTINUE_MODEL_FILE,
            node="facing_bet",
            rows=fb_rows,
            target=[r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0) for r in fb_rows],
            sample_weight=[r.sample_weight for r in fb_rows],
            target_name="p_continue",
            note="V4 stage 1 continue probability using all labels and the v1 predictor framework.",
        ),
        _train_soft_regressor(
            model_name="facing_bet_raise_given_continue_prob_model_v4",
            artifact_filename=FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE,
            node="facing_bet",
            rows=[r for r in fb_rows if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9],
            target=[
                0.0 if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) <= 1e-9
                else r.action_distribution.get("r", 0.0) / (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0))
                for r in fb_rows
                if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9
            ],
            sample_weight=[r.sample_weight for r in fb_rows if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9],
            target_name="p_raise_given_continue",
            note="V4 stage 2 raise-given-continue using all labels and the v1 predictor framework.",
        ),
        _train_soft_regressor(
            model_name="facing_raise_continue_prob_model_v4",
            artifact_filename=FACING_RAISE_CONTINUE_MODEL_FILE,
            node="facing_raise",
            rows=fr_rows,
            target=[r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0) for r in fr_rows],
            sample_weight=[r.sample_weight for r in fr_rows],
            target_name="p_continue",
            note="V4 stage 1 continue probability using all labels and the v1 predictor framework.",
        ),
        _train_soft_regressor(
            model_name="facing_raise_reraise_given_continue_prob_model_v4",
            artifact_filename=FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE,
            node="facing_raise",
            rows=[r for r in fr_rows if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9],
            target=[
                0.0 if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) <= 1e-9
                else r.action_distribution.get("r", 0.0) / (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0))
                for r in fr_rows
                if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9
            ],
            sample_weight=[r.sample_weight for r in fr_rows if (r.action_distribution.get("c", 0.0) + r.action_distribution.get("r", 0.0)) > 1e-9],
            target_name="p_reraise_given_continue",
            note="V4 stage 2 reraise-given-continue using all labels and the v1 predictor framework.",
        ),
    ]

    summary = V4Summary(
        trained_at=_utc_now_iso(),
        action_rows_all_labels=len(rows),
        action_rows_distribution_labels=int(sum(1 for r in rows if r.is_distribution_label)),
        action_rows_hard_labels=int(sum(1 for r in rows if not r.is_distribution_label)),
        node_counts=dict(Counter(r.node for r in rows)),
        villain_counts=dict(Counter(r.villain_type for r in rows)),
        action_model_results=[asdict(r) for r in action_results],
        target_strategy="All labels. V4 keeps the same one-hot gradient boosting architecture, but predictors now use the v1 flattened framework from lab/features.py and training rows now include both distribution and hard labels.",
    )

    TRAINING_SUMMARY_PATH_V4.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return asdict(summary)
