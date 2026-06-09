from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from lab.action_model_features_v7 import ACTIONS_BY_NODE_V7
from lab.trainer_v4_optimized import (
    RANDOM_SEED_V4,
    TRAINING_SUMMARY_PATH_V4,
    _apply_v4_prior_cache,
    _build_frame,
    _make_model,
    _normalize_pred,
    _prior_matrix,
    _sample_weights,
    _target_matrix,
)
from lab.training_data_v7 import load_action_training_rows_v7

OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v4.csv"


def _metrics(true: dict[str, float], pred: dict[str, float], actions: list[str]) -> tuple[float, float, float]:
    t = np.array([float(true.get(action, 0.0)) for action in actions], dtype=float)
    p = np.array([float(pred.get(action, 0.0)) for action in actions], dtype=float)
    return (
        float(np.mean(np.abs(t - p))),
        float(np.mean((t - p) ** 2)),
        float(-np.sum(t * np.log(np.clip(p, 1e-9, 1.0))) / len(actions)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OOF predictions for optimized v4 action models.")
    parser.parse_args()
    if not TRAINING_SUMMARY_PATH_V4.exists():
        raise SystemExit("Missing v4 summary. Run scripts/train_models_v4.py first.")
    summary = json.loads(TRAINING_SUMMARY_PATH_V4.read_text(encoding="utf-8"))
    candidate_by_node = {row["node"]: row["selected_metrics"]["params"] for row in summary["action_model_results"]}
    alpha_by_node = {row["node"]: float(row["selected_metrics"].get("prior_blend_alpha", 0.0)) for row in summary["action_model_results"]}
    rows = _apply_v4_prior_cache(load_action_training_rows_v7())
    records: list[dict[str, object]] = []
    for node, actions in ACTIONS_BY_NODE_V7.items():
        node_rows = [row for row in rows if row.spot.node == node]
        if len(node_rows) < 3:
            continue
        X, cat_cols = _build_frame(node_rows, node=node)
        y = _target_matrix(node_rows, node=node)
        priors = _prior_matrix(node_rows, node=node)
        candidate = candidate_by_node[node]
        weights = _sample_weights(node_rows, candidate)
        alpha = alpha_by_node[node]
        splitter = KFold(n_splits=min(5, len(node_rows)), shuffle=True, random_state=RANDOM_SEED_V4)
        pred_matrix = np.zeros_like(y)
        for train_idx, test_idx in splitter.split(X):
            model = _make_model(candidate)
            model.fit(X.iloc[train_idx], y[train_idx], sample_weight=weights[train_idx], cat_features=cat_cols)
            raw_pred = _normalize_pred(model.predict(X.iloc[test_idx]))
            pred_matrix[test_idx] = _normalize_pred((1.0 - alpha) * raw_pred + alpha * priors[test_idx])
        for idx, row in enumerate(node_rows):
            pred = {action: float(pred_matrix[idx, action_idx]) for action_idx, action in enumerate(actions)}
            true = {action: float(y[idx, action_idx]) for action_idx, action in enumerate(actions)}
            mae, brier, cross_entropy = _metrics(true, pred, actions)
            pred_top = max(actions, key=lambda action: pred[action])
            true_top = max(actions, key=lambda action: true[action])
            records.append(
                {
                    "spot_id": row.spot.spot_id,
                    "node": node,
                    "villain_type": row.spot.villain_type,
                    "street": row.spot.street,
                    "scenario_id": row.spot.scenario_id,
                    "labeling_mode": row.labeling_mode,
                    "pred_top_action": pred_top,
                    "pred_action": pred_top,
                    "selection_mode": "deterministic_top_action",
                    "avg_prob_abs_error": mae,
                    "soft_brier": brier,
                    "soft_cross_entropy": cross_entropy,
                    "top_action_match": pred_top == true_top,
                    **{f"true_p_{action}": true.get(action) for action in ["x", "b", "f", "c", "r"]},
                    **{f"pred_p_{action}": pred.get(action) for action in ["x", "b", "f", "c", "r"]},
                }
            )
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)
    print("=" * 72)
    print("Generating OOF Predictions For Optimized V4")
    print("=" * 72)
    print(f"Output CSV:   {OUTPUT_PATH}")
    print(f"Rows written: {len(df)}")
    if not df.empty:
        print(f"Overall MAE:    {df['avg_prob_abs_error'].mean():.4f}")
        print(f"Overall brier:  {df['soft_brier'].mean():.4f}")
        print(f"Top action acc: {df['top_action_match'].mean():.4f}")


if __name__ == "__main__":
    main()
