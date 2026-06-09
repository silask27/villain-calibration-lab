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

from lab.action_model_features_v6 import ACTIONS_BY_NODE_V6
from scripts.train_models_v6 import (
    OUTPUT_DIR,
    SUMMARY_PATH,
    _build_frame,
    _latest_benchmark_long_csv,
    _load_benchmark_rows,
    _load_oof_rows,
    _make_model,
    _normalize_pred,
    _target_matrix,
)

OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v6_oof.csv"
RANDOM_SEED = 42


def _metrics(true: dict[str, float], pred: dict[str, float], actions: list[str]) -> tuple[float, float, float]:
    t = np.array([float(true.get(action, 0.0)) for action in actions], dtype=float)
    p = np.array([float(pred.get(action, 0.0)) for action in actions], dtype=float)
    return (
        float(np.mean(np.abs(t - p))),
        float(np.mean((t - p) ** 2)),
        float(-np.sum(t * np.log(np.clip(p, 1e-9, 1.0))) / len(actions)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate honest-ish OOF predictions for v6 action stacker.")
    parser.add_argument("--benchmark-long-csv", default="", help="Optional benchmark long CSV to include in every training fold.")
    args = parser.parse_args()

    if not SUMMARY_PATH.exists():
        raise SystemExit("Missing v6 summary. Run scripts/train_models_v6.py first.")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    candidate_by_node = {
        item["node"]: item["selected_metrics"]["params"]
        for item in summary["node_results"]
    }

    benchmark_path = Path(args.benchmark_long_csv) if args.benchmark_long_csv else _latest_benchmark_long_csv()
    oof_rows = _load_oof_rows()
    benchmark_rows = _load_benchmark_rows(benchmark_path)
    benchmark_rows["dataset_weight"] = 0.45 / float(max(1, len(benchmark_rows)))
    oof_rows["dataset_weight"] = 0.55 / float(max(1, len(oof_rows)))

    records: list[dict[str, object]] = []
    for node, actions in ACTIONS_BY_NODE_V6.items():
        node_oof = oof_rows[oof_rows["node"] == node].copy().reset_index(drop=True)
        node_bench = benchmark_rows[benchmark_rows["node"] == node].copy().reset_index(drop=True)
        splitter = KFold(n_splits=min(5, len(node_oof)), shuffle=True, random_state=RANDOM_SEED)
        pred_matrix = np.zeros((len(node_oof), len(actions)), dtype=float)

        for train_idx, test_idx in splitter.split(node_oof):
            train_rows = pd.concat([node_oof.iloc[train_idx], node_bench], ignore_index=True, sort=False)
            X_train, cat_cols = _build_frame(train_rows, node=node)
            y_train = _target_matrix(train_rows, node=node)
            w_train = train_rows["dataset_weight"].to_numpy(dtype=float)
            X_test, _ = _build_frame(node_oof.iloc[test_idx], node=node)
            model = _make_model(candidate_by_node[node])
            model.fit(X_train, y_train, sample_weight=w_train, cat_features=cat_cols)
            pred_matrix[test_idx] = _normalize_pred(model.predict(X_test))

        true_matrix = _target_matrix(node_oof, node=node)
        for idx, row in node_oof.iterrows():
            pred = {action: float(pred_matrix[idx, action_idx]) for action_idx, action in enumerate(actions)}
            true = {action: float(true_matrix[idx, action_idx]) for action_idx, action in enumerate(actions)}
            mae, brier, cross_entropy = _metrics(true, pred, actions)
            pred_top = max(actions, key=lambda action: pred[action])
            records.append({
                "spot_id": row["spot_id"],
                "node": node,
                "villain_type": row["villain_type"],
                "street": row["street"],
                "scenario_id": row["scenario_id"],
                "labeling_mode": row.get("labeling_mode"),
                "pred_top_action": pred_top,
                "pred_action": pred_top,
                "selection_mode": "deterministic_top_action",
                "avg_prob_abs_error": mae,
                "soft_brier": brier,
                "soft_cross_entropy": cross_entropy,
                **{f"true_p_{action}": true.get(action) for action in ["x", "b", "f", "c", "r"]},
                **{f"pred_p_{action}": pred.get(action) for action in ["x", "b", "f", "c", "r"]},
            })

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)
    print("=" * 72)
    print("Generating Honest OOF Predictions For V6")
    print("=" * 72)
    print(f"Benchmark support CSV: {benchmark_path}")
    print(f"Output CSV:            {OUTPUT_PATH}")
    print(f"Rows written:          {len(df)}")
    if not df.empty:
        print(f"Overall MAE:           {df['avg_prob_abs_error'].mean():.4f}")
        print(f"Overall brier:         {df['soft_brier'].mean():.4f}")
        print(f"Top action acc:        {(df['pred_top_action'] == df[[c for c in df.columns if c.startswith('true_p_')]].idxmax(axis=1).str.replace('true_p_', '')).mean():.4f}")


if __name__ == "__main__":
    main()
