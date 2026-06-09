from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

OUTPUT_DIR = PROJECT_ROOT / "data" / "trained_models_v7"
SUMMARY_PATH = OUTPUT_DIR / "training_summary_v7.json"
MODEL_FILE_BY_NODE = {
    "open_action": "open_action_model_v7.pkl",
    "facing_bet": "facing_bet_model_v7.pkl",
    "facing_raise": "facing_raise_model_v7.pkl",
}
RANDOM_SEED = 42


@dataclass(slots=True)
class CandidateResult:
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
    params: dict[str, object]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _candidate_defs(node: str) -> list[dict[str, object]]:
    if node == "open_action":
        return [
            {"candidate_name": "open_v7_d4_balanced", "iterations": 360, "depth": 4, "learning_rate": 0.040, "l2_leaf_reg": 18.0, "loss_function": "MultiRMSE", "distribution_weight": 1.45, "hard_weight": 0.80},
            {"candidate_name": "open_v7_d5_regularized", "iterations": 440, "depth": 5, "learning_rate": 0.034, "l2_leaf_reg": 24.0, "loss_function": "MultiRMSE", "distribution_weight": 1.55, "hard_weight": 0.75},
            {"candidate_name": "open_v7_d4_distheavy", "iterations": 500, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 30.0, "loss_function": "MultiRMSE", "distribution_weight": 2.00, "hard_weight": 0.55},
            {"candidate_name": "open_v7_d6_soft", "iterations": 420, "depth": 6, "learning_rate": 0.030, "l2_leaf_reg": 34.0, "loss_function": "MultiRMSE", "distribution_weight": 1.70, "hard_weight": 0.65},
        ]
    return [
        {"candidate_name": "facing_v7_d4_balanced", "iterations": 340, "depth": 4, "learning_rate": 0.042, "l2_leaf_reg": 16.0, "loss_function": "MultiRMSE", "distribution_weight": 1.40, "hard_weight": 0.85},
        {"candidate_name": "facing_v7_d5_regularized", "iterations": 420, "depth": 5, "learning_rate": 0.034, "l2_leaf_reg": 22.0, "loss_function": "MultiRMSE", "distribution_weight": 1.50, "hard_weight": 0.78},
        {"candidate_name": "facing_v7_d4_distheavy", "iterations": 480, "depth": 4, "learning_rate": 0.030, "l2_leaf_reg": 28.0, "loss_function": "MultiRMSE", "distribution_weight": 1.90, "hard_weight": 0.58},
        {"candidate_name": "facing_v7_d6_soft", "iterations": 400, "depth": 6, "learning_rate": 0.030, "l2_leaf_reg": 30.0, "loss_function": "MultiRMSE", "distribution_weight": 1.70, "hard_weight": 0.68},
    ]


def _build_frame(rows: list[ActionTrainingRowV7], *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_action_v7(node)
    categorical_columns = set(categorical_columns_for_action_v7(node))
    payloads: list[dict[str, object]] = []
    for row in rows:
        features = build_action_features_v7(spot=row.spot, raw_context=row.raw_features)
        payloads.append({
            col: ("NA" if features.get(col) is None else str(features.get(col))) if col in categorical_columns else features.get(col, 0.0)
            for col in feature_columns
        })
    return pd.DataFrame(payloads, columns=feature_columns), list(categorical_columns)


def _target_matrix(rows: list[ActionTrainingRowV7], *, node: str) -> np.ndarray:
    actions = ACTIONS_BY_NODE_V7[node]
    y = np.asarray(
        [[float(row.target_distribution.get(action, 0.0)) for action in actions] for row in rows],
        dtype=float,
    )
    sums = y.sum(axis=1, keepdims=True)
    default = np.full_like(y, 1.0 / len(actions))
    return np.divide(y, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _normalize_pred(pred: np.ndarray) -> np.ndarray:
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
    sums = pred.sum(axis=1, keepdims=True)
    default = np.full_like(pred, 1.0 / pred.shape[1])
    return np.divide(pred, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _prior_matrix(rows: list[ActionTrainingRowV7], *, node: str) -> np.ndarray:
    actions = ACTIONS_BY_NODE_V7[node]
    matrix = np.asarray(
        [[float(row.raw_features.get(f"v6_prior_p_{action}") or 0.0) for action in actions] for row in rows],
        dtype=float,
    )
    return _normalize_pred(matrix)


def _sample_weights(rows: list[ActionTrainingRowV7], candidate: dict[str, object]) -> np.ndarray:
    distribution_weight = float(candidate.get("distribution_weight", 1.35))
    hard_weight = float(candidate.get("hard_weight", 0.90))
    weights: list[float] = []
    for row in rows:
        values = sorted((float(v) for v in row.target_distribution.values()), reverse=True)
        gap = values[0] - values[1] if len(values) > 1 else 1.0
        base = distribution_weight if row.is_distribution_label else hard_weight
        weights.append(base * (1.0 + 0.20 * max(0.0, gap)))
    return np.asarray(weights, dtype=float)


def _make_model(candidate: dict[str, object]) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=int(candidate["iterations"]),
        depth=int(candidate["depth"]),
        learning_rate=float(candidate["learning_rate"]),
        l2_leaf_reg=float(candidate["l2_leaf_reg"]),
        loss_function=str(candidate["loss_function"]),
        eval_metric="MultiRMSE",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )


def _evaluate_candidate(
    rows: list[ActionTrainingRowV7],
    *,
    node: str,
    candidate: dict[str, object],
    X: pd.DataFrame,
    y: np.ndarray,
    priors: np.ndarray,
    cat_cols: list[str],
) -> CandidateResult:
    splitter = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=RANDOM_SEED)
    preds = np.zeros_like(y)
    w = _sample_weights(rows, candidate)
    n_folds = 0
    for train_idx, test_idx in splitter.split(X):
        n_folds += 1
        model = _make_model(candidate)
        model.fit(X.iloc[train_idx], y[train_idx], sample_weight=w[train_idx], cat_features=cat_cols)
        preds[test_idx] = _normalize_pred(model.predict(X.iloc[test_idx]))
    best_alpha = 0.0
    best_values: tuple[float, float, float, float] | None = None
    for alpha in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        blended = _normalize_pred((1.0 - alpha) * preds + alpha * priors)
        values = (
            float(np.mean(np.abs(y - blended))),
            float(np.mean((y - blended) ** 2)),
            float(np.sqrt(mean_squared_error(y.reshape(-1), blended.reshape(-1)))),
            float(np.mean(np.argmax(y, axis=1) == np.argmax(blended, axis=1))),
        )
        if best_values is None or (values[0] + 0.25 * values[1], -values[3], values[2]) < (best_values[0] + 0.25 * best_values[1], -best_values[3], best_values[2]):
            best_values = values
            best_alpha = alpha
    assert best_values is not None
    return CandidateResult(
        str(candidate["candidate_name"]),
        node,
        len(rows),
        n_folds,
        best_values[0],
        best_values[1],
        best_values[2],
        best_values[3],
        float(best_alpha),
        float(candidate.get("distribution_weight", 1.35)),
        float(candidate.get("hard_weight", 0.90)),
        dict(candidate),
    )


def _train_node(rows: list[ActionTrainingRowV7], *, node: str) -> dict[str, Any]:
    node_rows = [row for row in rows if row.spot.node == node]
    candidates = _candidate_defs(node)
    X, cat_cols = _build_frame(node_rows, node=node)
    y = _target_matrix(node_rows, node=node)
    priors = _prior_matrix(node_rows, node=node)
    candidate_results = [
        _evaluate_candidate(node_rows, node=node, candidate=candidate, X=X, y=y, priors=priors, cat_cols=cat_cols)
        for candidate in candidates
    ]
    best = min(candidate_results, key=lambda result: (result.cv_mae + 0.25 * result.cv_brier, -result.cv_top_action_acc, result.cv_rmse))
    best_candidate = next(candidate for candidate in candidates if candidate["candidate_name"] == best.candidate_name)
    model = _make_model(best_candidate)
    w = _sample_weights(node_rows, best_candidate)
    model.fit(X, y, sample_weight=w, cat_features=cat_cols)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / MODEL_FILE_BY_NODE[node]
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model_type": "action_semantic_direct_v7",
                "model_name": f"{node}_model_v7",
                "trained_at": _utc_now_iso(),
                "node": node,
                "actions": ACTIONS_BY_NODE_V7[node],
                "feature_columns": list(X.columns),
                "categorical_feature_columns": list(cat_cols),
                "candidate": dict(best_candidate),
                "prior_blend_alpha": float(best.prior_blend_alpha),
                "candidate_results": [asdict(result) for result in candidate_results],
                "row_count": len(node_rows),
                "distribution_label_rows": int(sum(row.is_distribution_label for row in node_rows)),
                "hard_label_rows": int(sum(not row.is_distribution_label for row in node_rows)),
                "model": model,
            },
            handle,
        )
    return {
        "node": node,
        "model_path": str(model_path),
        "selected_candidate": best.candidate_name,
        "selected_metrics": asdict(best),
        "candidate_results": [asdict(result) for result in candidate_results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v7 semantic direct action models.")
    parser.parse_args()
    rows = load_action_training_rows_v7()
    results = [_train_node(rows, node=node) for node in ACTIONS_BY_NODE_V7]
    summary = {
        "trained_at": _utc_now_iso(),
        "model_family": "v7_semantic_direct_context",
        "rows_total": int(len(rows)),
        "rows_by_node": {node: int(sum(1 for row in rows if row.spot.node == node)) for node in ACTIONS_BY_NODE_V7},
        "distribution_rows_total": int(sum(row.is_distribution_label for row in rows)),
        "hard_rows_total": int(sum(not row.is_distribution_label for row in rows)),
        "selection_rule": "Per-node candidate search by OOF MAE + 0.25*Brier; guarded sampler at inference; training targets are soft action distributions",
        "semantic_design": [
            "scenario/default hero-range split from bucketizer v7 hero_mix",
            "range and nut advantage are hero-perspective scores derived from scenario-vs-fixed current strength deltas weighted by villain scenario awareness",
            "theory checkback pressure, value/bluff/protection incentives, board-made-hand exceptions, and stack-pressure features",
            "optimized-v4 OOF prior-probability features are available during training/evaluation; runtime v7 computes optimized-v4 priors directly",
        ],
        "node_results": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 72)
    print("Training Action Models V7")
    print("=" * 72)
    print(f"Rows: {len(rows)}")
    for result in results:
        metrics = result["selected_metrics"]
        print(f"{result['node']}: {result['selected_candidate']} mae={metrics['cv_mae']:.4f} brier={metrics['cv_brier']:.4f} top_acc={metrics['cv_top_action_acc']:.4f}")


if __name__ == "__main__":
    main()
