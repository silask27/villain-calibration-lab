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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from lab.db import CalibrationDB
from lab.action_model_features_v6 import (
    ACTIONS_BY_NODE_V6,
    MODEL_ORDER_V6,
    build_action_meta_features_v6_from_training_row,
    categorical_columns_for_action_v6,
    feature_columns_for_action_v6,
)

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "trained_models_v6"
SUMMARY_PATH = OUTPUT_DIR / "training_summary_v6.json"
MODEL_FILE_BY_NODE = {
    "open_action": "open_action_meta_model_v6.pkl",
    "facing_bet": "facing_bet_meta_model_v6.pkl",
    "facing_raise": "facing_raise_meta_model_v6.pkl",
}
RANDOM_SEED = 42


CONTEXT_COLS = [
    "spot_id", "feature_version", "open_action_type", "villain_is_ip", "pot_size",
    "street_start_pot", "facing_pot_before_action", "effective_stack_size", "spr",
    "facing_size_raw", "facing_size_pct_pot", "facing_size_pct_stack",
    "facing_previous_bet_raw", "facing_raise_multiple",
    "hand_equity", "current_strength", "hand_subgroup",
    "previous_action_summary", "current_aggressor", "previous_street_villain_last_action",
    "hero_prev_street_last_action_type", "hero_prev_street_last_aggressive_size_pct_pot",
    "hero_prev_street_total_investment_pct_pot", "hero_prev_street_called_raise",
    "previous_street_ended_aggressive", "opponent_perceived_strength",
    "board_high_card_bucket", "board_paired", "board_rainbow", "board_monotone",
    "board_two_tone", "board_flush_completed", "board_straight_completed",
    "board_connected", "vulnerability_score",
]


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
    params: dict[str, object]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _latest_benchmark_long_csv() -> Path:
    candidates = sorted((DATA_DIR / "benchmark_runs").glob("*__manual_compare__*_long.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("No benchmark long CSV found under data/benchmark_runs.")
    return candidates[-1]


def _load_predictor_context() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    with CalibrationDB().connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id, feature_version, predictors_json
            FROM spots
            WHERE predictors_json IS NOT NULL
            """
        ).fetchall()
    for row in rows:
        payload = json.loads(row["predictors_json"])
        payload["spot_id"] = row["spot_id"]
        payload["feature_version"] = row["feature_version"] or payload.get("feature_version")
        records.append({col: payload.get(col) for col in CONTEXT_COLS})
    return pd.DataFrame(records, columns=CONTEXT_COLS).drop_duplicates("spot_id")


def _rename_v1(df: pd.DataFrame, version: str) -> pd.DataFrame:
    out = df[["spot_id", "node", "p_x", "p_b", "p_f", "p_c", "p_r"]].copy()
    return out.rename(columns={col: f"{col}_{version}" for col in ["p_x", "p_b", "p_f", "p_c", "p_r"]})


def _rename_soft(df: pd.DataFrame, version: str) -> pd.DataFrame:
    out = df[["spot_id", "node", "pred_p_x", "pred_p_b", "pred_p_f", "pred_p_c", "pred_p_r"]].copy()
    return out.rename(columns={
        "pred_p_x": f"p_x_{version}",
        "pred_p_b": f"p_b_{version}",
        "pred_p_f": f"p_f_{version}",
        "pred_p_c": f"p_c_{version}",
        "pred_p_r": f"p_r_{version}",
    })


def _load_oof_rows() -> pd.DataFrame:
    v1 = pd.read_csv(DATA_DIR / "model_eval_predictions.csv")
    v2 = pd.read_csv(DATA_DIR / "model_eval_predictions_v2.csv")
    v3 = pd.read_csv(DATA_DIR / "model_eval_predictions_v3.csv")
    v4 = pd.read_csv(DATA_DIR / "model_eval_predictions_v4.csv")
    v5 = pd.read_csv(DATA_DIR / "model_eval_predictions_v5_oof.csv")

    truth = v3[[
        "spot_id", "node", "villain_type", "street", "scenario_id", "labeling_mode",
        "true_p_x", "true_p_b", "true_p_f", "true_p_c", "true_p_r",
    ]].copy()
    context = _load_predictor_context()
    combined = truth.merge(context, on="spot_id", how="left")
    combined = combined.merge(_rename_v1(v1, "v1"), on=["spot_id", "node"], how="inner")
    combined = combined.merge(_rename_v1(v2, "v2"), on=["spot_id", "node"], how="inner")
    combined = combined.merge(_rename_soft(v3, "v3"), on=["spot_id", "node"], how="inner")
    combined = combined.merge(_rename_soft(v4, "v4"), on=["spot_id", "node"], how="inner")
    combined = combined.merge(_rename_soft(v5, "v5"), on=["spot_id", "node"], how="inner")
    combined["dataset"] = "oof"
    return combined


def _load_benchmark_rows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    id_cols = ["benchmark_source", "spot_id", "scenario_id", "villain_type", "street", "node"]
    truth = (
        df.groupby(id_cols)
        .agg({"user_p_x": "first", "user_p_b": "first", "user_p_f": "first", "user_p_c": "first", "user_p_r": "first"})
        .reset_index()
        .rename(columns=lambda c: c.replace("user_", "true_") if c.startswith("user_") else c)
    )
    combined = truth.copy()
    for version in MODEL_ORDER_V6:
        sub = df[df["version"] == version][id_cols + ["pred_p_x", "pred_p_b", "pred_p_f", "pred_p_c", "pred_p_r"]].copy()
        if sub.empty:
            continue
        sub = sub.rename(columns={
            "pred_p_x": f"p_x_{version}",
            "pred_p_b": f"p_b_{version}",
            "pred_p_f": f"p_f_{version}",
            "pred_p_c": f"p_c_{version}",
            "pred_p_r": f"p_r_{version}",
        })
        combined = combined.merge(sub, on=id_cols, how="inner")
    context = _load_predictor_context()
    combined = combined.merge(context, on="spot_id", how="left")
    combined["labeling_mode"] = "benchmark"
    combined["dataset"] = "benchmark"
    return combined


def load_v6_training_frame(benchmark_long_csv: Path) -> pd.DataFrame:
    oof = _load_oof_rows()
    benchmark = _load_benchmark_rows(benchmark_long_csv)
    combined = pd.concat([oof.assign(benchmark_source=np.nan), benchmark], ignore_index=True, sort=False)
    combined["dataset_weight"] = combined["dataset"].map({
        "oof": 0.55 / float(max(1, len(oof))),
        "benchmark": 0.45 / float(max(1, len(benchmark))),
    })
    return combined


def _candidate_defs() -> list[dict[str, object]]:
    return [
        {"candidate_name": "villain_depth3_balanced", "iterations": 260, "depth": 3, "learning_rate": 0.045, "l2_leaf_reg": 12.0, "loss_function": "MultiRMSE"},
        {"candidate_name": "villain_depth4_regularized", "iterations": 360, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 16.0, "loss_function": "MultiRMSE"},
        {"candidate_name": "villain_depth5_expressive", "iterations": 420, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 20.0, "loss_function": "MultiRMSE"},
        {"candidate_name": "villain_mae_depth4", "iterations": 380, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 14.0, "loss_function": "MultiRMSE"},
    ]


def _build_frame(rows: pd.DataFrame, *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_action_v6(node)
    categorical_columns = categorical_columns_for_action_v6(node)
    payloads = []
    for _, row in rows.iterrows():
        raw = build_action_meta_features_v6_from_training_row(row.to_dict())
        payloads.append({
            col: ("NA" if raw.get(col) is None else str(raw.get(col))) if col in categorical_columns else raw.get(col, 0.0)
            for col in feature_columns
        })
    return pd.DataFrame(payloads, columns=feature_columns), categorical_columns


def _target_matrix(rows: pd.DataFrame, *, node: str) -> np.ndarray:
    actions = ACTIONS_BY_NODE_V6[node]
    y = rows[[f"true_p_{action}" for action in actions]].fillna(0.0).to_numpy(dtype=float)
    sums = y.sum(axis=1, keepdims=True)
    default = np.full_like(y, 1.0 / len(actions))
    return np.divide(y, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


def _normalize_pred(pred: np.ndarray) -> np.ndarray:
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
    sums = pred.sum(axis=1, keepdims=True)
    default = np.full_like(pred, 1.0 / pred.shape[1])
    return np.divide(pred, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)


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


def _evaluate_candidate(rows: pd.DataFrame, *, node: str, candidate: dict[str, object]) -> CandidateResult:
    X, cat_cols = _build_frame(rows, node=node)
    y = _target_matrix(rows, node=node)
    w = rows["dataset_weight"].to_numpy(dtype=float)
    splitter = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=RANDOM_SEED)
    preds = np.zeros_like(y)
    n_folds = 0
    for train_idx, test_idx in splitter.split(X):
        n_folds += 1
        model = _make_model(candidate)
        model.fit(X.iloc[train_idx], y[train_idx], sample_weight=w[train_idx], cat_features=cat_cols)
        preds[test_idx] = _normalize_pred(model.predict(X.iloc[test_idx]))
    mae = float(np.mean(np.abs(y - preds)))
    brier = float(np.mean((y - preds) ** 2))
    rmse = float(np.sqrt(mean_squared_error(y.reshape(-1), preds.reshape(-1))))
    top = float(np.mean(np.argmax(y, axis=1) == np.argmax(preds, axis=1)))
    return CandidateResult(
        candidate_name=str(candidate["candidate_name"]),
        node=node,
        rows=len(rows),
        cv_folds=n_folds,
        cv_mae=mae,
        cv_brier=brier,
        cv_rmse=rmse,
        cv_top_action_acc=top,
        params=dict(candidate),
    )


def _train_node(rows: pd.DataFrame, *, node: str) -> dict[str, Any]:
    node_rows = rows[rows["node"] == node].copy()
    candidate_results = [_evaluate_candidate(node_rows, node=node, candidate=candidate) for candidate in _candidate_defs()]
    best = min(candidate_results, key=lambda r: (r.cv_mae + 0.25 * r.cv_brier, -r.cv_top_action_acc, r.cv_rmse))
    best_candidate = next(candidate for candidate in _candidate_defs() if candidate["candidate_name"] == best.candidate_name)
    X, cat_cols = _build_frame(node_rows, node=node)
    y = _target_matrix(node_rows, node=node)
    w = node_rows["dataset_weight"].to_numpy(dtype=float)
    model = _make_model(best_candidate)
    model.fit(X, y, sample_weight=w, cat_features=cat_cols)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / MODEL_FILE_BY_NODE[node]
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model_type": "action_meta_stacker_v6",
                "model_name": f"{node}_meta_model_v6",
                "trained_at": _utc_now_iso(),
                "node": node,
                "actions": ACTIONS_BY_NODE_V6[node],
                "feature_columns": list(X.columns),
                "categorical_feature_columns": list(cat_cols),
                "candidate": dict(best_candidate),
                "candidate_results": [asdict(result) for result in candidate_results],
                "row_count": len(node_rows),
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
    parser = argparse.ArgumentParser(description="Train v6 action meta-stack models.")
    parser.add_argument("--benchmark-long-csv", default="", help="Optional benchmark *_long.csv. Defaults to latest.")
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark_long_csv) if args.benchmark_long_csv else _latest_benchmark_long_csv()
    frame = load_v6_training_frame(benchmark_path)
    results = [_train_node(frame, node=node) for node in ACTIONS_BY_NODE_V6]
    summary = {
        "trained_at": _utc_now_iso(),
        "model_family": "v6_villain_priority_meta_stacker",
        "benchmark_long_csv": str(benchmark_path),
        "rows_total": int(len(frame)),
        "rows_by_dataset": frame["dataset"].value_counts().to_dict(),
        "rows_by_node": frame["node"].value_counts().to_dict(),
        "expert_model_order": list(MODEL_ORDER_V6),
        "selection_rule": "final action is always argmax of predicted action probabilities",
        "villain_priority_design": [
            "villain_type as raw categorical",
            "villain_type x node/street/scenario/subgroup/current-strength/equity/SPR/board interactions",
            "expert top-action consensus and expert disagreement features",
        ],
        "node_results": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 72)
    print("Training Action Models V6")
    print("=" * 72)
    print(f"Benchmark CSV: {benchmark_path}")
    print(f"Rows:          {len(frame)}")
    for result in results:
        metrics = result["selected_metrics"]
        print(f"{result['node']}: {result['selected_candidate']} mae={metrics['cv_mae']:.4f} brier={metrics['cv_brier']:.4f} top_acc={metrics['cv_top_action_acc']:.4f}")


if __name__ == "__main__":
    main()
