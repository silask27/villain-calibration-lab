from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.model_inference import clip_open_bet_pct_pot, clip_raise_multiple, clip_reraise_multiple
from lab.size_model_features_v4 import (
    PRIOR_SIZE_CATEGORICAL,
    PRIOR_SIZE_NUMERIC,
    build_size_feature_dict_v4,
    categorical_columns_for_size_model_v4,
    feature_columns_for_size_model_v4,
)
from lab.size_model_features_v3 import (
    build_size_feature_dict_by_space,
    categorical_columns_by_space,
    feature_columns_by_space,
)
from lab.training_data_v7 import SizeTrainingRowV4, load_size_training_rows_v4

try:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostRegressor
    from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
    from sklearn.model_selection import KFold
except ImportError as exc:
    raise ImportError("lab/size_trainer_v4.py requires pandas, numpy, scikit-learn, and catboost.") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "trained_models_size_v4"
SUMMARY_PATH = OUTPUT_DIR / "training_summary_size_v4.json"
RANDOM_SEED = 42
MIN_SIZE_ROWS = 20

SIZE_MODEL_SPECS_V4 = [
    {"model_name": "open_bet_size_model_v4", "artifact_filename": "open_bet_size_model_v4.pkl", "model_kind": "open_bet", "node": "open_action", "action": "b", "target_attr": "size_pct_pot", "target_name": "size_pct_pot"},
    {"model_name": "raise_vs_bet_size_model_v4", "artifact_filename": "raise_vs_bet_size_model_v4.pkl", "model_kind": "raise_vs_bet", "node": "facing_bet", "action": "r", "target_attr": "raise_multiple_vs_facing", "target_name": "raise_multiple_vs_facing"},
    {"model_name": "reraise_vs_raise_size_model_v4", "artifact_filename": "reraise_vs_raise_size_model_v4.pkl", "model_kind": "reraise_vs_raise", "node": "facing_raise", "action": "r", "target_attr": "reraise_multiple_vs_facing", "target_name": "reraise_multiple_vs_facing"},
]


@dataclass(slots=True)
class CandidateResultV4:
    candidate_name: str
    feature_profile: str
    transform: str
    loss_function: str
    rows: int
    cv_folds: int
    cv_mae: float
    cv_median_ae: float
    cv_rmse: float
    params: dict[str, Any]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _candidate_defs_for_model_kind(model_kind: str) -> list[dict[str, Any]]:
    if model_kind == "open_bet":
        return [
            {"candidate_name": "open_v3_exact_mae_depth4", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 420, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 12.0},
            {"candidate_name": "open_v3_exact_mae_depth5", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 480, "depth": 5, "learning_rate": 0.030, "l2_leaf_reg": 16.0},
            {"candidate_name": "open_v3_exact_huber_depth4", "feature_profile": "v3_only", "transform": "none", "loss_function": "Huber:delta=0.18", "iterations": 480, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 14.0},
            {"candidate_name": "open_v3_exact_huber_tight", "feature_profile": "v3_only", "transform": "none", "loss_function": "Huber:delta=0.12", "iterations": 420, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 18.0},
            {"candidate_name": "open_v3_mae_depth3", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 480, "depth": 3, "learning_rate": 0.034, "l2_leaf_reg": 18.0},
            {"candidate_name": "open_v3_mae_depth4", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 560, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 22.0},
            {"candidate_name": "open_v3_huber_tight", "feature_profile": "v3_only", "transform": "none", "loss_function": "Huber:delta=0.10", "iterations": 560, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 26.0},
            {"candidate_name": "open_v3_rmse_regularized", "feature_profile": "v3_only", "transform": "none", "loss_function": "RMSE", "iterations": 520, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 32.0},
            {"candidate_name": "open_semantic_mae_depth3", "feature_profile": "semantic", "transform": "none", "loss_function": "MAE", "iterations": 520, "depth": 3, "learning_rate": 0.032, "l2_leaf_reg": 18.0},
            {"candidate_name": "open_semantic_mae_depth4", "feature_profile": "semantic", "transform": "none", "loss_function": "MAE", "iterations": 560, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 22.0},
            {"candidate_name": "open_semantic_huber_tight", "feature_profile": "semantic", "transform": "none", "loss_function": "Huber:delta=0.10", "iterations": 560, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 26.0},
            {"candidate_name": "open_semantic_huber_smooth", "feature_profile": "semantic", "transform": "none", "loss_function": "Huber:delta=0.16", "iterations": 620, "depth": 3, "learning_rate": 0.026, "l2_leaf_reg": 30.0},
            {"candidate_name": "open_semantic_rmse_regularized", "feature_profile": "semantic", "transform": "none", "loss_function": "RMSE", "iterations": 520, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 32.0},
            {"candidate_name": "open_semantic_prior_mae_depth3", "feature_profile": "semantic_prior", "transform": "none", "loss_function": "MAE", "iterations": 520, "depth": 3, "learning_rate": 0.030, "l2_leaf_reg": 24.0},
            {"candidate_name": "open_semantic_prior_huber", "feature_profile": "semantic_prior", "transform": "none", "loss_function": "Huber:delta=0.12", "iterations": 600, "depth": 3, "learning_rate": 0.026, "l2_leaf_reg": 32.0},
        ]
    return [
        {"candidate_name": "facing_v3_exact_log_mae", "feature_profile": "v3_only", "transform": "log", "loss_function": "MAE", "iterations": 480, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 14.0},
        {"candidate_name": "facing_v3_exact_log_huber", "feature_profile": "v3_only", "transform": "log", "loss_function": "Huber:delta=0.18", "iterations": 520, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 18.0},
        {"candidate_name": "facing_v3_exact_mae_depth4", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 420, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 12.0},
        {"candidate_name": "facing_v3_exact_mae_depth5", "feature_profile": "v3_only", "transform": "none", "loss_function": "MAE", "iterations": 480, "depth": 5, "learning_rate": 0.030, "l2_leaf_reg": 16.0},
        {"candidate_name": "facing_v3_log_mae_depth3", "feature_profile": "v3_only", "transform": "log", "loss_function": "MAE", "iterations": 520, "depth": 3, "learning_rate": 0.032, "l2_leaf_reg": 20.0},
        {"candidate_name": "facing_v3_log_mae_depth4", "feature_profile": "v3_only", "transform": "log", "loss_function": "MAE", "iterations": 600, "depth": 4, "learning_rate": 0.028, "l2_leaf_reg": 22.0},
        {"candidate_name": "facing_v3_log_huber", "feature_profile": "v3_only", "transform": "log", "loss_function": "Huber:delta=0.18", "iterations": 640, "depth": 4, "learning_rate": 0.026, "l2_leaf_reg": 30.0},
        {"candidate_name": "facing_semantic_mae_depth3", "feature_profile": "semantic", "transform": "none", "loss_function": "MAE", "iterations": 520, "depth": 3, "learning_rate": 0.032, "l2_leaf_reg": 18.0},
        {"candidate_name": "facing_semantic_mae_depth4", "feature_profile": "semantic", "transform": "none", "loss_function": "MAE", "iterations": 580, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 22.0},
        {"candidate_name": "facing_semantic_huber", "feature_profile": "semantic", "transform": "none", "loss_function": "Huber:delta=0.18", "iterations": 580, "depth": 4, "learning_rate": 0.028, "l2_leaf_reg": 26.0},
        {"candidate_name": "facing_semantic_log_mae", "feature_profile": "semantic", "transform": "log", "loss_function": "MAE", "iterations": 600, "depth": 4, "learning_rate": 0.028, "l2_leaf_reg": 22.0},
        {"candidate_name": "facing_semantic_log_huber", "feature_profile": "semantic", "transform": "log", "loss_function": "Huber:delta=0.18", "iterations": 640, "depth": 4, "learning_rate": 0.026, "l2_leaf_reg": 30.0},
        {"candidate_name": "facing_semantic_log_depth3", "feature_profile": "semantic", "transform": "log", "loss_function": "MAE", "iterations": 560, "depth": 3, "learning_rate": 0.030, "l2_leaf_reg": 24.0},
        {"candidate_name": "facing_semantic_prior_log_depth3", "feature_profile": "semantic_prior", "transform": "log", "loss_function": "MAE", "iterations": 560, "depth": 3, "learning_rate": 0.030, "l2_leaf_reg": 28.0},
        {"candidate_name": "facing_semantic_prior_log_depth4", "feature_profile": "semantic_prior", "transform": "log", "loss_function": "MAE", "iterations": 620, "depth": 4, "learning_rate": 0.026, "l2_leaf_reg": 32.0},
        {"candidate_name": "facing_semantic_prior_huber", "feature_profile": "semantic_prior", "transform": "none", "loss_function": "Huber:delta=0.18", "iterations": 600, "depth": 4, "learning_rate": 0.026, "l2_leaf_reg": 34.0},
    ]


def _select_rows(rows: list[SizeTrainingRowV4], spec: dict[str, str]) -> list[SizeTrainingRowV4]:
    return [
        row
        for row in rows
        if row.spot.node == spec["node"]
        and row.action == spec["action"]
        and getattr(row, spec["target_attr"]) is not None
    ]


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _feature_columns_for_profile(model_kind: str, feature_profile: str) -> list[str]:
    if feature_profile == "v3_only":
        return feature_columns_by_space(model_kind, "villain_context_v3")
    if feature_profile == "semantic":
        return feature_columns_for_size_model_v4(model_kind)
    if feature_profile == "semantic_prior":
        return _unique(feature_columns_for_size_model_v4(model_kind) + PRIOR_SIZE_NUMERIC + PRIOR_SIZE_CATEGORICAL)
    raise ValueError(f"Unknown v4 size feature profile: {feature_profile}")


def _categorical_columns_for_profile(model_kind: str, feature_profile: str) -> list[str]:
    if feature_profile == "v3_only":
        return categorical_columns_by_space(model_kind, "villain_context_v3")
    if feature_profile == "semantic":
        return categorical_columns_for_size_model_v4(model_kind)
    if feature_profile == "semantic_prior":
        return _unique(categorical_columns_for_size_model_v4(model_kind) + PRIOR_SIZE_CATEGORICAL)
    raise ValueError(f"Unknown v4 size feature profile: {feature_profile}")


def _build_feature_dict(row: SizeTrainingRowV4, *, model_kind: str, feature_profile: str) -> dict[str, object]:
    if feature_profile == "v3_only":
        return build_size_feature_dict_by_space(row.raw_features, model_kind, "villain_context_v3")
    if feature_profile in {"semantic", "semantic_prior"}:
        return build_size_feature_dict_v4(row.raw_features, model_kind, row.spot)
    raise ValueError(f"Unknown v4 size feature profile: {feature_profile}")


def _build_dataframe(rows: list[SizeTrainingRowV4], *, model_kind: str, feature_profile: str = "semantic") -> tuple[pd.DataFrame, list[str]]:
    feature_columns = _feature_columns_for_profile(model_kind, feature_profile)
    categorical_columns = set(_categorical_columns_for_profile(model_kind, feature_profile))
    payloads: list[dict[str, object]] = []
    for row in rows:
        raw = _build_feature_dict(row, model_kind=model_kind, feature_profile=feature_profile)
        payloads.append({
            col: ("NA" if raw.get(col) is None else str(raw.get(col))) if col in categorical_columns else (0.0 if raw.get(col) is None else raw.get(col))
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


def _evaluate_candidate(rows: list[SizeTrainingRowV4], spec: dict[str, str], candidate: dict[str, Any]) -> CandidateResultV4:
    X, cat_cols = _build_dataframe(rows, model_kind=spec["model_kind"], feature_profile=str(candidate.get("feature_profile", "semantic")))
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
    return CandidateResultV4(str(candidate["candidate_name"]), str(candidate.get("feature_profile", "semantic")), str(candidate["transform"]), str(candidate["loss_function"]), len(rows), n_splits, float(np.mean(maes)), float(np.mean(medians)), float(np.mean(rmses)), dict(candidate))


def _train_one(rows: list[SizeTrainingRowV4], spec: dict[str, str]) -> dict[str, Any]:
    if len(rows) < MIN_SIZE_ROWS:
        return {"model_name": spec["model_name"], "trained": False, "rows": len(rows), "note": f"Need at least {MIN_SIZE_ROWS} rows."}
    candidates = _candidate_defs_for_model_kind(spec["model_kind"])
    candidate_results = [_evaluate_candidate(rows, spec, candidate) for candidate in candidates]
    best = min(candidate_results, key=lambda result: (result.cv_mae, result.cv_median_ae, result.cv_rmse))
    selected_candidate = next(candidate for candidate in candidates if candidate["candidate_name"] == best.candidate_name)
    X, cat_cols = _build_dataframe(rows, model_kind=spec["model_kind"], feature_profile=str(selected_candidate.get("feature_profile", "semantic")))
    y_raw = np.asarray([float(getattr(row, spec["target_attr"])) for row in rows], dtype=float)
    y_trainable = _transform_target(y_raw, str(selected_candidate["transform"]))
    model = _make_regressor(selected_candidate)
    model.fit(X, y_trainable, cat_features=cat_cols)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / spec["artifact_filename"]
    with output_path.open("wb") as handle:
        pickle.dump(
            {
                "model_type": "size_regressor_v4",
                "model_name": spec["model_name"],
                "trained_at": _utc_now_iso(),
                "model_kind": spec["model_kind"],
                "target": spec["target_name"],
                "target_attr": spec["target_attr"],
                "feature_columns": list(X.columns),
                "categorical_feature_columns": list(cat_cols),
                "target_transform": selected_candidate["transform"],
                "loss_function": selected_candidate["loss_function"],
                "feature_profile": selected_candidate.get("feature_profile", "semantic"),
                "row_count": len(rows),
                "selected_candidate": selected_candidate["candidate_name"],
                "candidate_results": [asdict(result) for result in candidate_results],
                "semantic_design": "v4 production search compares v3 villain-context sizing, v4 semantic villain-interaction sizing, and semantic+prior profiles; each node keeps the highest-accuracy deployable profile.",
                "model": model,
            },
            handle,
        )
    return {
        "model_name": spec["model_name"],
        "trained": True,
        "rows": len(rows),
        "cv_folds": best.cv_folds,
        "cv_mae": best.cv_mae,
        "cv_median_ae": best.cv_median_ae,
        "cv_rmse": best.cv_rmse,
        "target": spec["target_name"],
        "model_path": str(output_path),
        "selected_candidate": selected_candidate["candidate_name"],
        "feature_profile": selected_candidate.get("feature_profile", "semantic"),
        "candidate_results": [asdict(result) for result in candidate_results],
    }


def train_all_size_models_v4(db: CalibrationDB | None = None) -> dict[str, Any]:
    rows = load_size_training_rows_v4(db=db or CalibrationDB())
    results = []
    for spec in SIZE_MODEL_SPECS_V4:
        results.append(_train_one(_select_rows(rows, spec), spec))
    summary = {
        "trained_at": _utc_now_iso(),
        "size_model_results": results,
        "selection_rule": "Choose deployable v4 size candidate with lowest OOF MAE; tie-break by median AE then RMSE.",
        "notes": "V4 size production search emphasizes villain-specific sizing plus interaction effects, while letting each action node choose between compact v3 context, v4 semantics, and v3-prior-enhanced semantics.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
