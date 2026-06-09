from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from lab.action_model_features_v7 import (
    ACTIONS_BY_NODE_V7,
    build_action_features_v7,
    categorical_columns_for_action_v7,
    feature_columns_for_action_v7,
)
from lab.training_data_v7 import ActionTrainingRowV7, load_action_training_rows_v7

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V4 = PROJECT_ROOT / "data" / "trained_models_v4"
TRAINING_SUMMARY_PATH_V4 = TRAINED_MODELS_DIR_V4 / "training_summary_v4.json"
PRIOR_CACHE_PATH_V4 = PROJECT_ROOT / "data" / "v4_prior_predictions.csv"
RANDOM_SEED_V4 = 42

MODEL_FILE_BY_NODE_V4 = {
    "open_action": "open_action_prob_model_v4.pkl",
    "facing_bet": "facing_bet_continue_prob_model_v4.pkl",
    "facing_raise": "facing_raise_continue_prob_model_v4.pkl",
}
LEGACY_STAGE2_FILES_BY_NODE_V4 = {
    "facing_bet": "facing_bet_raise_given_continue_prob_model_v4.pkl",
    "facing_raise": "facing_raise_reraise_given_continue_prob_model_v4.pkl",
}


@dataclass(slots=True)
class CandidateResultV4:
    candidate_name: str
    node: str
    rows: int
    cv_folds: int
    cv_mae: float
    cv_brier: float
    cv_rmse: float
    cv_top_action_acc: float
    prior_blend_alpha: float
    distribution_weight: float
    hard_weight: float
    params: dict[str, Any]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _candidate_defs(node: str) -> list[dict[str, Any]]:
    if node == "open_action":
        return [
            {"candidate_name": "open_semantic_prior_d4_wbalanced", "iterations": 360, "depth": 4, "learning_rate": 0.040, "l2_leaf_reg": 18.0, "loss_function": "MultiRMSE", "distribution_weight": 1.45, "hard_weight": 0.80},
            {"candidate_name": "open_semantic_prior_d5_regular", "iterations": 440, "depth": 5, "learning_rate": 0.034, "l2_leaf_reg": 24.0, "loss_function": "MultiRMSE", "distribution_weight": 1.55, "hard_weight": 0.75},
            {"candidate_name": "open_semantic_prior_d6_soft", "iterations": 420, "depth": 6, "learning_rate": 0.030, "l2_leaf_reg": 32.0, "loss_function": "MultiRMSE", "distribution_weight": 1.75, "hard_weight": 0.65},
            {"candidate_name": "open_semantic_prior_d4_distheavy", "iterations": 500, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 30.0, "loss_function": "MultiRMSE", "distribution_weight": 2.00, "hard_weight": 0.55},
        ]
    return [
        {"candidate_name": "facing_semantic_prior_d4_wbalanced", "iterations": 340, "depth": 4, "learning_rate": 0.042, "l2_leaf_reg": 16.0, "loss_function": "MultiRMSE", "distribution_weight": 1.40, "hard_weight": 0.85},
        {"candidate_name": "facing_semantic_prior_d5_regular", "iterations": 420, "depth": 5, "learning_rate": 0.034, "l2_leaf_reg": 22.0, "loss_function": "MultiRMSE", "distribution_weight": 1.50, "hard_weight": 0.78},
        {"candidate_name": "facing_semantic_prior_d6_soft", "iterations": 400, "depth": 6, "learning_rate": 0.030, "l2_leaf_reg": 30.0, "loss_function": "MultiRMSE", "distribution_weight": 1.70, "hard_weight": 0.68},
        {"candidate_name": "facing_semantic_prior_d4_distheavy", "iterations": 480, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 28.0, "loss_function": "MultiRMSE", "distribution_weight": 1.90, "hard_weight": 0.58},
    ]


def _load_v4_prior_cache() -> dict[str, dict[str, object]]:
    if not PRIOR_CACHE_PATH_V4.exists():
        return {}
    df = pd.read_csv(PRIOR_CACHE_PATH_V4)
    if "spot_id" not in df.columns:
        return {}
    out: dict[str, dict[str, object]] = {}
    for _, row in df.iterrows():
        out[str(row["spot_id"])] = {
            col: row[col]
            for col in df.columns
            if col not in {"spot_id", "node"} and not pd.isna(row[col])
        }
    return out


def _apply_v4_prior_cache(rows: list[ActionTrainingRowV7]) -> list[ActionTrainingRowV7]:
    cache = _load_v4_prior_cache()
    if not cache:
        return rows
    out: list[ActionTrainingRowV7] = []
    for row in rows:
        raw = dict(row.raw_features)
        prior = cache.get(str(row.spot.spot_id), {})
        for action in ["x", "b", "f", "c", "r"]:
            key = f"v4_prior_p_{action}"
            if key in prior:
                raw[f"v6_prior_p_{action}"] = prior[key]
        raw["v6_prior_top_action"] = prior.get("v4_prior_top_action")
        out.append(replace(row, raw_features=raw))
    return out


def _build_frame(rows: list[ActionTrainingRowV7], *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_action_v7(node)
    categorical_columns = set(categorical_columns_for_action_v7(node))
    payloads: list[dict[str, object]] = []
    for row in rows:
        features = build_action_features_v7(spot=row.spot, raw_context=row.raw_features)
        payloads.append(
            {
                col: ("NA" if features.get(col) is None else str(features.get(col)))
                if col in categorical_columns
                else (0.0 if features.get(col) is None else features.get(col))
                for col in feature_columns
            }
        )
    return pd.DataFrame(payloads, columns=feature_columns), list(categorical_columns)


def _target_matrix(rows: list[ActionTrainingRowV7], *, node: str) -> np.ndarray:
    actions = ACTIONS_BY_NODE_V7[node]
    y = np.asarray([[float(row.target_distribution.get(action, 0.0)) for action in actions] for row in rows], dtype=float)
    sums = y.sum(axis=1, keepdims=True)
    default = np.full_like(y, 1.0 / len(actions))
    return np.divide(y, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _prior_matrix(rows: list[ActionTrainingRowV7], *, node: str) -> np.ndarray:
    actions = ACTIONS_BY_NODE_V7[node]
    matrix = np.asarray(
        [[float(row.raw_features.get(f"v6_prior_p_{action}") or 0.0) for action in actions] for row in rows],
        dtype=float,
    )
    sums = matrix.sum(axis=1, keepdims=True)
    default = np.full_like(matrix, 1.0 / len(actions))
    return np.divide(matrix, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _normalize_pred(pred: np.ndarray) -> np.ndarray:
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
    sums = pred.sum(axis=1, keepdims=True)
    default = np.full_like(pred, 1.0 / pred.shape[1])
    return np.divide(pred, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _sample_weights(rows: list[ActionTrainingRowV7], candidate: dict[str, Any]) -> np.ndarray:
    distribution_weight = float(candidate["distribution_weight"])
    hard_weight = float(candidate["hard_weight"])
    weights = []
    for row in rows:
        target = row.target_distribution
        ordered = sorted((float(v) for v in target.values()), reverse=True)
        gap = ordered[0] - ordered[1] if len(ordered) > 1 else 1.0
        base = distribution_weight if row.is_distribution_label else hard_weight
        weights.append(base * (1.0 + 0.20 * max(0.0, gap)))
    return np.asarray(weights, dtype=float)


def _make_model(candidate: dict[str, Any]) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=int(candidate["iterations"]),
        depth=int(candidate["depth"]),
        learning_rate=float(candidate["learning_rate"]),
        l2_leaf_reg=float(candidate["l2_leaf_reg"]),
        loss_function=str(candidate["loss_function"]),
        eval_metric="MultiRMSE",
        random_seed=RANDOM_SEED_V4,
        verbose=False,
        allow_writing_files=False,
    )


def _metrics(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float]:
    mae = float(np.mean(np.abs(y - pred)))
    brier = float(np.mean((y - pred) ** 2))
    rmse = float(np.sqrt(mean_squared_error(y.reshape(-1), pred.reshape(-1))))
    top = float(np.mean(np.argmax(y, axis=1) == np.argmax(pred, axis=1)))
    return mae, brier, rmse, top


def _evaluate_candidate(
    rows: list[ActionTrainingRowV7],
    *,
    node: str,
    candidate: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    priors: np.ndarray,
    cat_cols: list[str],
) -> CandidateResultV4:
    splitter = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=RANDOM_SEED_V4)
    raw_preds = np.zeros_like(y)
    weights = _sample_weights(rows, candidate)
    n_folds = 0
    for train_idx, test_idx in splitter.split(X):
        n_folds += 1
        model = _make_model(candidate)
        model.fit(X.iloc[train_idx], y[train_idx], sample_weight=weights[train_idx], cat_features=cat_cols)
        raw_preds[test_idx] = _normalize_pred(model.predict(X.iloc[test_idx]))
    best_alpha = 0.0
    best_values: tuple[float, float, float, float] | None = None
    for alpha in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        blended = _normalize_pred((1.0 - alpha) * raw_preds + alpha * priors)
        values = _metrics(y, blended)
        if best_values is None or (values[0] + 0.25 * values[1], -values[3], values[2]) < (best_values[0] + 0.25 * best_values[1], -best_values[3], best_values[2]):
            best_values = values
            best_alpha = alpha
    assert best_values is not None
    return CandidateResultV4(
        candidate_name=str(candidate["candidate_name"]),
        node=node,
        rows=len(rows),
        cv_folds=n_folds,
        cv_mae=best_values[0],
        cv_brier=best_values[1],
        cv_rmse=best_values[2],
        cv_top_action_acc=best_values[3],
        prior_blend_alpha=float(best_alpha),
        distribution_weight=float(candidate["distribution_weight"]),
        hard_weight=float(candidate["hard_weight"]),
        params=dict(candidate),
    )


def _train_node(rows: list[ActionTrainingRowV7], *, node: str) -> dict[str, Any]:
    node_rows = [row for row in rows if row.spot.node == node]
    X, cat_cols = _build_frame(node_rows, node=node)
    y = _target_matrix(node_rows, node=node)
    priors = _prior_matrix(node_rows, node=node)
    candidate_results = [
        _evaluate_candidate(node_rows, node=node, candidate=candidate, X=X, y=y, priors=priors, cat_cols=cat_cols)
        for candidate in _candidate_defs(node)
    ]
    best = min(candidate_results, key=lambda result: (result.cv_mae + 0.25 * result.cv_brier, -result.cv_top_action_acc, result.cv_rmse))
    selected_candidate = next(candidate for candidate in _candidate_defs(node) if candidate["candidate_name"] == best.candidate_name)
    model = _make_model(selected_candidate)
    weights = _sample_weights(node_rows, selected_candidate)
    model.fit(X, y, sample_weight=weights, cat_features=cat_cols)
    TRAINED_MODELS_DIR_V4.mkdir(parents=True, exist_ok=True)
    model_path = TRAINED_MODELS_DIR_V4 / MODEL_FILE_BY_NODE_V4[node]
    artifact = {
        "model_type": "direct_action_distribution_v4_optimized",
        "model_name": f"{node}_optimized_v4",
        "trained_at": _utc_now_iso(),
        "node": node,
        "actions": ACTIONS_BY_NODE_V7[node],
        "feature_columns": list(X.columns),
        "categorical_feature_columns": list(cat_cols),
        "selected_candidate": dict(selected_candidate),
        "prior_blend_alpha": float(best.prior_blend_alpha),
        "candidate_results": [asdict(result) for result in candidate_results],
        "row_count": len(node_rows),
        "distribution_label_rows": int(sum(row.is_distribution_label for row in node_rows)),
        "hard_label_rows": int(sum(not row.is_distribution_label for row in node_rows)),
        "semantic_design": "V4 optimized rewrite: v7 semantic/range/board/stack/villain interaction features plus v6 prior-probability correction.",
        "model": model,
    }
    with model_path.open("wb") as handle:
        pickle.dump(artifact, handle)
    if node in LEGACY_STAGE2_FILES_BY_NODE_V4:
        stage2_path = TRAINED_MODELS_DIR_V4 / LEGACY_STAGE2_FILES_BY_NODE_V4[node]
        with stage2_path.open("wb") as handle:
            pickle.dump({"model_type": "direct_action_distribution_v4_optimized_stage2_placeholder", "node": node, "primary_artifact": str(model_path)}, handle)
    return {
        "node": node,
        "model_path": str(model_path),
        "selected_candidate": best.candidate_name,
        "selected_metrics": asdict(best),
        "candidate_results": [asdict(result) for result in candidate_results],
    }


def train_all_models_v4(db: Any | None = None) -> dict[str, Any]:
    rows = _apply_v4_prior_cache(load_action_training_rows_v7())
    results = [_train_node(rows, node=node) for node in ACTIONS_BY_NODE_V7]
    summary = {
        "trained_at": _utc_now_iso(),
        "model_family": "v4_optimized_semantic_direct",
        "action_rows_all_labels": int(len(rows)),
        "action_rows_distribution_labels": int(sum(row.is_distribution_label for row in rows)),
        "action_rows_hard_labels": int(sum(not row.is_distribution_label for row in rows)),
        "node_counts": {node: int(sum(row.spot.node == node for row in rows)) for node in ACTIONS_BY_NODE_V7},
        "selection_rule": "Per-node candidate search by OOF MAE + 0.25*Brier, tie-breaking toward top-action accuracy and RMSE.",
        "target_strategy": "Soft action distributions with distribution labels weighted above hard labels; direct per-node probability regression. Prior columns use a non-recursive v3 action prior when data/v4_prior_predictions.csv exists.",
        "action_model_results": results,
    }
    TRAINED_MODELS_DIR_V4.mkdir(parents=True, exist_ok=True)
    TRAINING_SUMMARY_PATH_V4.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
