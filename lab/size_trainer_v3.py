from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.model_inference import clip_open_bet_pct_pot, clip_raise_multiple, clip_reraise_multiple
from lab.size_model_features_v3 import (
    build_size_feature_dict_by_space,
    categorical_columns_by_space,
    feature_columns_by_space,
)
from lab.trainer import TrainingRow, load_training_rows

try:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostRegressor
    from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
    from sklearn.model_selection import KFold
except ImportError as exc:
    raise ImportError("lab/size_trainer_v3.py requires pandas, numpy, scikit-learn, and catboost.") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "trained_models_size_v3"
SUMMARY_PATH = OUTPUT_DIR / "training_summary_size_v3.json"
RANDOM_SEED = 42
MIN_SIZE_ROWS = 20

SIZE_MODEL_SPECS_V3 = [
    {
        "model_name": "open_bet_size_model_v3",
        "artifact_filename": "open_bet_size_model_v3.pkl",
        "model_kind": "open_bet",
        "node": "open_action",
        "action": "b",
        "target_attr": "size_pct_pot",
        "target_name": "size_pct_pot",
    },
    {
        "model_name": "raise_vs_bet_size_model_v3",
        "artifact_filename": "raise_vs_bet_size_model_v3.pkl",
        "model_kind": "raise_vs_bet",
        "node": "facing_bet",
        "action": "r",
        "target_attr": "raise_multiple_vs_facing",
        "target_name": "raise_multiple_vs_facing",
    },
    {
        "model_name": "reraise_vs_raise_size_model_v3",
        "artifact_filename": "reraise_vs_raise_size_model_v3.pkl",
        "model_kind": "reraise_vs_raise",
        "node": "facing_raise",
        "action": "r",
        "target_attr": "reraise_multiple_vs_facing",
        "target_name": "reraise_multiple_vs_facing",
    },
]


@dataclass(slots=True)
class CandidateResultV3:
    candidate_name: str
    feature_space: str
    transform: str
    loss_function: str
    rows: int
    cv_folds: int
    cv_mae: float
    cv_median_ae: float
    cv_rmse: float
    params: dict[str, Any]


@dataclass(slots=True)
class SizeTrainingResultV3:
    model_name: str
    trained: bool
    rows: int
    cv_folds: int
    cv_mae: float | None
    cv_median_ae: float | None
    cv_rmse: float | None
    target: str
    model_path: str | None
    selected_candidate: str | None
    note: str | None = None
    candidate_results: list[dict[str, Any]] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def _select_rows(rows: list[TrainingRow], spec: dict[str, str]) -> list[TrainingRow]:
    target_attr = spec["target_attr"]
    return [
        row
        for row in rows
        if row.node == spec["node"]
        and row.action == spec["action"]
        and getattr(row, target_attr) is not None
    ]


def _candidate_defs_for_model_kind(model_kind: str) -> list[dict[str, Any]]:
    base = [
        {"candidate_name": "v2_context_mae", "feature_space": "context_v2", "transform": "none", "loss_function": "MAE", "iterations": 420, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 8.0},
        {"candidate_name": "v3_villain_mae_depth4", "feature_space": "villain_context_v3", "transform": "none", "loss_function": "MAE", "iterations": 420, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 12.0},
        {"candidate_name": "v3_villain_mae_depth5", "feature_space": "villain_context_v3", "transform": "none", "loss_function": "MAE", "iterations": 480, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 16.0},
        {"candidate_name": "v3_villain_huber_depth4", "feature_space": "villain_context_v3", "transform": "none", "loss_function": "Huber:delta=0.18", "iterations": 480, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 14.0},
    ]
    if model_kind == "open_bet":
        return base + [
            {"candidate_name": "v3_villain_huber_tight", "feature_space": "villain_context_v3", "transform": "none", "loss_function": "Huber:delta=0.12", "iterations": 420, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 18.0},
        ]
    return base + [
        {"candidate_name": "v2_context_log_huber", "feature_space": "context_v2", "transform": "log", "loss_function": "Huber:delta=0.18", "iterations": 450, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 8.0},
        {"candidate_name": "v3_villain_log_mae", "feature_space": "villain_context_v3", "transform": "log", "loss_function": "MAE", "iterations": 480, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 14.0},
        {"candidate_name": "v3_villain_log_huber", "feature_space": "villain_context_v3", "transform": "log", "loss_function": "Huber:delta=0.18", "iterations": 520, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 18.0},
    ]


def _build_dataframe(rows: list[TrainingRow], *, model_kind: str, feature_space: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_by_space(model_kind, feature_space)
    categorical_columns = categorical_columns_by_space(model_kind, feature_space)
    payloads: list[dict[str, object]] = []
    for row in rows:
        raw = build_size_feature_dict_by_space(row.features, model_kind, feature_space)
        payloads.append({
            col: ("NA" if raw.get(col) is None else str(raw.get(col))) if col in categorical_columns else raw.get(col)
            for col in feature_columns
        })
    return pd.DataFrame(payloads, columns=feature_columns), list(categorical_columns)


def _clip_prediction(value: float, *, model_kind: str) -> float:
    if model_kind == "open_bet":
        return clip_open_bet_pct_pot(value)
    if model_kind == "raise_vs_bet":
        return clip_raise_multiple(value)
    if model_kind == "reraise_vs_raise":
        return clip_reraise_multiple(value)
    return float(value)


def _transform_target(y: np.ndarray, transform: str) -> np.ndarray:
    if transform == "none":
        return y.copy()
    if transform == "log":
        return np.log(np.maximum(y, 1e-6))
    raise ValueError(f"Unknown transform: {transform}")


def _inverse_transform_target(y_hat: np.ndarray, transform: str) -> np.ndarray:
    if transform == "none":
        return y_hat.copy()
    if transform == "log":
        return np.exp(y_hat)
    raise ValueError(f"Unknown transform: {transform}")


def _make_regressor(candidate: dict[str, Any]) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=int(candidate["iterations"]),
        depth=int(candidate["depth"]),
        learning_rate=float(candidate["learning_rate"]),
        l2_leaf_reg=float(candidate["l2_leaf_reg"]),
        loss_function=str(candidate["loss_function"]),
        eval_metric="MAE",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )


def _evaluate_candidate(rows: list[TrainingRow], spec: dict[str, str], candidate: dict[str, Any]) -> CandidateResultV3:
    X, cat_cols = _build_dataframe(rows, model_kind=spec["model_kind"], feature_space=str(candidate["feature_space"]))
    y_raw = np.asarray([float(getattr(row, spec["target_attr"])) for row in rows], dtype=float)
    y_trainable = _transform_target(y_raw, str(candidate["transform"]))
    splitter = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=RANDOM_SEED)
    maes: list[float] = []
    medians: list[float] = []
    rmses: list[float] = []
    n_splits = 0
    for train_idx, test_idx in splitter.split(X):
        n_splits += 1
        model = _make_regressor(candidate)
        model.fit(X.iloc[train_idx], y_trainable[train_idx], cat_features=cat_cols)
        pred_transformed = np.asarray(model.predict(X.iloc[test_idx]), dtype=float).reshape(-1)
        pred = _inverse_transform_target(pred_transformed, str(candidate["transform"]))
        pred = np.asarray([_clip_prediction(float(value), model_kind=spec["model_kind"]) for value in pred], dtype=float)
        truth = y_raw[test_idx]
        maes.append(float(mean_absolute_error(truth, pred)))
        medians.append(float(median_absolute_error(truth, pred)))
        rmses.append(float(np.sqrt(mean_squared_error(truth, pred))))
    return CandidateResultV3(
        candidate_name=str(candidate["candidate_name"]),
        feature_space=str(candidate["feature_space"]),
        transform=str(candidate["transform"]),
        loss_function=str(candidate["loss_function"]),
        rows=len(rows),
        cv_folds=n_splits,
        cv_mae=float(np.mean(maes)),
        cv_median_ae=float(np.mean(medians)),
        cv_rmse=float(np.mean(rmses)),
        params=dict(candidate),
    )


def _train_selected_candidate(rows: list[TrainingRow], spec: dict[str, str], candidate: dict[str, Any], candidate_results: list[CandidateResultV3]) -> SizeTrainingResultV3:
    X, cat_cols = _build_dataframe(rows, model_kind=spec["model_kind"], feature_space=str(candidate["feature_space"]))
    y_raw = np.asarray([float(getattr(row, spec["target_attr"])) for row in rows], dtype=float)
    y_trainable = _transform_target(y_raw, str(candidate["transform"]))
    model = _make_regressor(candidate)
    model.fit(X, y_trainable, cat_features=cat_cols)
    _ensure_output_dir()
    output_path = OUTPUT_DIR / spec["artifact_filename"]
    _save_pickle(
        output_path,
        {
            "model_type": "size_regressor_v3",
            "model_name": spec["model_name"],
            "trained_at": _utc_now_iso(),
            "model_kind": spec["model_kind"],
            "target": spec["target_name"],
            "target_attr": spec["target_attr"],
            "feature_space": candidate["feature_space"],
            "feature_columns": list(X.columns),
            "categorical_feature_columns": list(cat_cols),
            "target_transform": candidate["transform"],
            "loss_function": candidate["loss_function"],
            "row_count": len(rows),
            "selected_candidate": candidate["candidate_name"],
            "candidate_results": [asdict(result) for result in candidate_results],
            "villain_priority_design": "villain_context_v3 feature space includes many villain_type interaction categoricals",
            "model": model,
        },
    )
    best = min(candidate_results, key=lambda result: (result.cv_mae, result.cv_median_ae, result.cv_rmse))
    return SizeTrainingResultV3(
        model_name=spec["model_name"],
        trained=True,
        rows=len(rows),
        cv_folds=best.cv_folds,
        cv_mae=best.cv_mae,
        cv_median_ae=best.cv_median_ae,
        cv_rmse=best.cv_rmse,
        target=spec["target_name"],
        model_path=str(output_path),
        selected_candidate=str(candidate["candidate_name"]),
        note="V3 size model selected by OOF MAE across v2 and villain-prioritized v3 feature spaces.",
        candidate_results=[asdict(result) for result in candidate_results],
    )


def _train_one(rows: list[TrainingRow], spec: dict[str, str]) -> SizeTrainingResultV3:
    if len(rows) < MIN_SIZE_ROWS:
        return SizeTrainingResultV3(spec["model_name"], False, len(rows), 0, None, None, None, spec["target_name"], None, None, f"Need at least {MIN_SIZE_ROWS} rows.", [])
    candidates = _candidate_defs_for_model_kind(spec["model_kind"])
    candidate_results = [_evaluate_candidate(rows, spec, candidate) for candidate in candidates]
    best_result = min(candidate_results, key=lambda result: (result.cv_mae, result.cv_median_ae, result.cv_rmse))
    selected_candidate = next(candidate for candidate in candidates if candidate["candidate_name"] == best_result.candidate_name)
    return _train_selected_candidate(rows, spec, selected_candidate, candidate_results)


def train_all_size_models_v3(db: CalibrationDB | None = None) -> dict[str, Any]:
    _ensure_output_dir()
    rows = load_training_rows(db=db or CalibrationDB())
    results: list[dict[str, Any]] = []
    for spec in SIZE_MODEL_SPECS_V3:
        selected = _select_rows(rows, spec)
        results.append(asdict(_train_one(selected, spec)))
    summary = {
        "trained_at": _utc_now_iso(),
        "size_model_results": results,
        "selection_rule": "Choose candidate with lowest mean OOF MAE; tie-break by median AE then RMSE.",
        "notes": "V3 size models test v2 feature spaces against villain-prioritized v3 interaction feature spaces.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
