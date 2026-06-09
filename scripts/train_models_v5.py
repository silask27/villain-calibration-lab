from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.model_inference_v5 import ensure_required_action_artifacts_exist_v5
from lab.v5_blend_config import MODEL_ORDER_V5, V5_SIZE_STACK, TRAINED_V5_DIR, TRAINED_V5_CONFIG_PATH

DATA_DIR = PROJECT_ROOT / "data"
SUMMARY_PATH = TRAINED_V5_DIR / "training_summary_v5.json"

OOF_PATHS = {
    "v1": DATA_DIR / "model_eval_predictions.csv",
    "v2": DATA_DIR / "model_eval_predictions_v2.csv",
    "v3": DATA_DIR / "model_eval_predictions_v3.csv",
    "v4": DATA_DIR / "model_eval_predictions_v4.csv",
}


def _latest_benchmark_long_csv() -> Path:
    candidates = sorted((DATA_DIR / "benchmark_runs").glob("*__manual_compare__*_long.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("No benchmark long CSV found under data/benchmark_runs.")
    return candidates[-1]


def _generate_simplex_grid(step: float) -> list[np.ndarray]:
    denom = int(round(1.0 / step))
    grid: list[np.ndarray] = []
    for a in range(denom + 1):
        for b in range(denom + 1 - a):
            for c in range(denom + 1 - a - b):
                d = denom - a - b - c
                grid.append(np.array([a, b, c, d], dtype=float) / float(denom))
    return grid


def _load_oof_distribution_rows() -> pd.DataFrame:
    missing = [str(path) for path in OOF_PATHS.values() if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing required OOF CSVs for v5 training. Run the evaluate_models_oof*.py scripts first. Missing: "
            + ", ".join(missing)
        )

    v1 = pd.read_csv(OOF_PATHS["v1"])
    v2 = pd.read_csv(OOF_PATHS["v2"])
    v3 = pd.read_csv(OOF_PATHS["v3"])
    v4 = pd.read_csv(OOF_PATHS["v4"])

    truth = v3[[
        "spot_id",
        "node",
        "villain_type",
        "street",
        "scenario_id",
        "true_p_x",
        "true_p_b",
        "true_p_f",
        "true_p_c",
        "true_p_r",
    ]].copy()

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

    combined = truth.merge(_rename_v1(v1, "v1"), on=["spot_id", "node"])
    combined = combined.merge(_rename_v1(v2, "v2"), on=["spot_id", "node"])
    combined = combined.merge(_rename_soft(v3, "v3"), on=["spot_id", "node"])
    combined = combined.merge(_rename_soft(v4, "v4"), on=["spot_id", "node"])
    combined["dataset"] = "oof"
    return combined


def _load_benchmark_rows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed_versions = set(MODEL_ORDER_V5)
    available = set(df["version"].astype(str).unique())
    missing = sorted(list(needed_versions - available))
    if missing:
        raise SystemExit(
            f"Benchmark long CSV {path} is missing versions needed for expert blending: {missing}."
        )

    df = df[df["version"].isin(MODEL_ORDER_V5)].copy()
    id_cols = ["benchmark_source", "spot_id", "scenario_id", "villain_type", "street", "node"]
    truth = (
        df.groupby(id_cols)
        .agg({"user_p_x": "first", "user_p_b": "first", "user_p_f": "first", "user_p_c": "first", "user_p_r": "first"})
        .reset_index()
        .rename(columns=lambda c: c.replace("user_", "true_") if c.startswith("user_") else c)
    )

    combined = truth.copy()
    for version in MODEL_ORDER_V5:
        sub = df[df["version"] == version][id_cols + ["pred_p_x", "pred_p_b", "pred_p_f", "pred_p_c", "pred_p_r"]].copy()
        sub = sub.rename(columns={
            "pred_p_x": f"p_x_{version}",
            "pred_p_b": f"p_b_{version}",
            "pred_p_f": f"p_f_{version}",
            "pred_p_c": f"p_c_{version}",
            "pred_p_r": f"p_r_{version}",
        })
        combined = combined.merge(sub, on=id_cols)
    combined["dataset"] = "benchmark"
    return combined


def _build_training_frame(benchmark_long_csv: Path) -> pd.DataFrame:
    oof = _load_oof_distribution_rows()
    benchmark = _load_benchmark_rows(benchmark_long_csv)
    combined = pd.concat([oof.assign(benchmark_source=np.nan), benchmark], ignore_index=True, sort=False)
    combined["dataset_weight"] = combined["dataset"].map({
        "oof": 0.5 / float(len(oof)),
        "benchmark": 0.5 / float(len(benchmark)),
    })
    return combined


def _prep_group(df: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    if df.empty:
        raise ValueError("Cannot prepare an empty group for v5 training.")
    node = str(df["node"].iloc[0])
    actions = ["x", "b"] if node == "open_action" else ["f", "c", "r"]
    true = np.nan_to_num(df[[f"true_p_{a}" for a in actions]].to_numpy(dtype=float), nan=0.0)
    preds: list[np.ndarray] = []
    for version in MODEL_ORDER_V5:
        arr = np.nan_to_num(df[[f"p_{a}_{version}" for a in actions]].to_numpy(dtype=float), nan=0.0)
        sums = arr.sum(axis=1, keepdims=True)
        default = np.full_like(arr, 1.0 / len(actions))
        arr = np.divide(arr, np.where(sums <= 0.0, 1.0, sums), out=default, where=sums > 0.0)
        preds.append(arr)
    row_weights = df["dataset_weight"].to_numpy(dtype=float)
    return true, preds, row_weights


def _evaluate_weights(true: np.ndarray, preds: list[np.ndarray], row_weights: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    blended = sum(float(weights[i]) * preds[i] for i in range(len(MODEL_ORDER_V5)))
    blended = blended / blended.sum(axis=1, keepdims=True)
    mae = np.mean(np.abs(true - blended), axis=1)
    brier = np.mean((true - blended) ** 2, axis=1)
    top = (blended.argmax(axis=1) == true.argmax(axis=1)).astype(float)
    mae_w = float(np.sum(row_weights * mae) / np.sum(row_weights))
    brier_w = float(np.sum(row_weights * brier) / np.sum(row_weights))
    top_w = float(np.sum(row_weights * top) / np.sum(row_weights))
    score = float(mae_w + 0.25 * brier_w)
    return {
        "score": score,
        "mae": mae_w,
        "brier": brier_w,
        "top_action_acc": top_w,
    }


def _best_weights_for_df(df: pd.DataFrame, grid: list[np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
    true, preds, row_weights = _prep_group(df)
    best_weights = None
    best_metrics = None
    best_key = None
    for weights in grid:
        metrics = _evaluate_weights(true, preds, row_weights, weights)
        key = (metrics["score"], metrics["mae"], metrics["brier"], -metrics["top_action_acc"])
        if best_key is None or key < best_key:
            best_key = key
            best_weights = weights
            best_metrics = metrics
    assert best_weights is not None and best_metrics is not None
    return best_weights, best_metrics


def _weight_map(weights: np.ndarray) -> dict[str, float]:
    return {version: round(float(weights[idx]), 6) for idx, version in enumerate(MODEL_ORDER_V5)}


def _find_node_global_weights(combined: pd.DataFrame, grid: list[np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    weights_by_node: dict[str, np.ndarray] = {}
    metrics_by_node: dict[str, dict[str, float]] = {}
    for node, df in combined.groupby("node"):
        weights, metrics = _best_weights_for_df(df.copy(), grid)
        weights_by_node[str(node)] = weights
        metrics_by_node[str(node)] = metrics
    return weights_by_node, metrics_by_node


def _find_villain_node_overrides(
    combined: pd.DataFrame,
    grid: list[np.ndarray],
    parent_weights_by_node: dict[str, np.ndarray],
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, object]]]:
    overrides: dict[tuple[str, str], np.ndarray] = {}
    records: list[dict[str, object]] = []
    for (villain_type, node), df in combined.groupby(["villain_type", "node"]):
        best_weights, best_metrics = _best_weights_for_df(df.copy(), grid)
        parent_weights = parent_weights_by_node[str(node)]
        parent_metrics = _evaluate_weights(*_prep_group(df.copy()), parent_weights)
        overrides[(str(villain_type), str(node))] = best_weights
        records.append({
            "villain_type": str(villain_type),
            "node": str(node),
            "rows": int(len(df)),
            "benchmark_rows": int((df["dataset"] == "benchmark").sum()),
            "oof_rows": int((df["dataset"] == "oof").sum()),
            "parent_weights": _weight_map(parent_weights),
            "best_weights": _weight_map(best_weights),
            "gain_vs_node_parent": float(parent_metrics["score"] - best_metrics["score"]),
            "best_metrics": best_metrics,
        })
    return overrides, records


def _find_street_overrides(
    combined: pd.DataFrame,
    grid: list[np.ndarray],
    villain_node_weights: dict[tuple[str, str], np.ndarray],
    min_rows: int,
    min_gain: float,
) -> tuple[dict[tuple[str, str, str], np.ndarray], list[dict[str, object]]]:
    overrides: dict[tuple[str, str, str], np.ndarray] = {}
    records: list[dict[str, object]] = []
    for (villain_type, node, street), df in combined.groupby(["villain_type", "node", "street"]):
        parent_weights = villain_node_weights[(str(villain_type), str(node))]
        parent_metrics = _evaluate_weights(*_prep_group(df.copy()), parent_weights)
        best_weights, best_metrics = _best_weights_for_df(df.copy(), grid)
        gain = float(parent_metrics["score"] - best_metrics["score"])
        row_count = int(len(df))
        if row_count >= min_rows and gain >= min_gain:
            overrides[(str(villain_type), str(node), str(street))] = best_weights
        records.append({
            "villain_type": str(villain_type),
            "node": str(node),
            "street": str(street),
            "rows": row_count,
            "benchmark_rows": int((df["dataset"] == "benchmark").sum()),
            "oof_rows": int((df["dataset"] == "oof").sum()),
            "parent_weights": _weight_map(parent_weights),
            "best_weights": _weight_map(best_weights),
            "gain_vs_villain_node_parent": gain,
            "best_metrics": best_metrics,
            "selected_as_override": bool(row_count >= min_rows and gain >= min_gain),
        })
    return overrides, records


def _weights_for_row(
    row: pd.Series,
    node_weights: dict[str, np.ndarray],
    villain_node_weights: dict[tuple[str, str], np.ndarray],
    street_overrides: dict[tuple[str, str, str], np.ndarray],
) -> np.ndarray:
    key_street = (str(row["villain_type"]), str(row["node"]), str(row["street"]))
    if key_street in street_overrides:
        return street_overrides[key_street]
    key_vn = (str(row["villain_type"]), str(row["node"]))
    if key_vn in villain_node_weights:
        return villain_node_weights[key_vn]
    return node_weights[str(row["node"])]


def _evaluate_hierarchy(
    combined: pd.DataFrame,
    node_weights: dict[str, np.ndarray],
    villain_node_weights: dict[tuple[str, str], np.ndarray],
    street_overrides: dict[tuple[str, str, str], np.ndarray],
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for _, row in combined.iterrows():
        actions = ["x", "b"] if str(row["node"]) == "open_action" else ["f", "c", "r"]
        true = np.array([0.0 if pd.isna(row[f"true_p_{a}"]) else float(row[f"true_p_{a}"]) for a in actions], dtype=float)
        weights = _weights_for_row(row, node_weights, villain_node_weights, street_overrides)
        blended = np.zeros(len(actions), dtype=float)
        for idx, version in enumerate(MODEL_ORDER_V5):
            arr = np.array([0.0 if pd.isna(row[f"p_{a}_{version}"]) else float(row[f"p_{a}_{version}"]) for a in actions], dtype=float)
            s = float(arr.sum())
            if s <= 0.0:
                arr = np.full(len(actions), 1.0 / len(actions), dtype=float)
            else:
                arr = arr / s
            blended += float(weights[idx]) * arr
        blended = blended / blended.sum()
        rows.append({
            "dataset": str(row["dataset"]),
            "dataset_weight": float(row["dataset_weight"]),
            "mae": float(np.mean(np.abs(true - blended))),
            "brier": float(np.mean((true - blended) ** 2)),
            "top": float(np.argmax(blended) == np.argmax(true)),
        })

    metrics_df = pd.DataFrame(rows)
    w = metrics_df["dataset_weight"].to_numpy(dtype=float)
    overall = {
        "mae": float(np.sum(w * metrics_df["mae"].to_numpy(dtype=float)) / np.sum(w)),
        "brier": float(np.sum(w * metrics_df["brier"].to_numpy(dtype=float)) / np.sum(w)),
        "top_action_acc": float(np.sum(w * metrics_df["top"].to_numpy(dtype=float)) / np.sum(w)),
    }
    overall["score"] = float(overall["mae"] + 0.25 * overall["brier"])

    per_dataset: dict[str, dict[str, float]] = {}
    for dataset_name, sub in metrics_df.groupby("dataset"):
        per_dataset[str(dataset_name)] = {
            "mae": float(sub["mae"].mean()),
            "brier": float(sub["brier"].mean()),
            "top_action_acc": float(sub["top"].mean()),
            "rows": int(len(sub)),
        }
        per_dataset[str(dataset_name)]["score"] = float(
            per_dataset[str(dataset_name)]["mae"] + 0.25 * per_dataset[str(dataset_name)]["brier"]
        )

    return {"overall": overall, "by_dataset": per_dataset}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the finalized dual-target V5 blend configuration.")
    parser.add_argument("--benchmark-long-csv", type=str, default="", help="Optional explicit benchmark long CSV path.")
    parser.add_argument("--grid-step", type=float, default=0.05, help="Simplex grid step for expert weights.")
    parser.add_argument("--street-min-rows", type=int, default=8, help="Minimum combined rows to allow a street-level override.")
    parser.add_argument("--street-min-gain", type=float, default=0.01, help="Minimum score gain vs villain-node parent to keep a street override.")
    args = parser.parse_args()

    ensure_required_action_artifacts_exist_v5()
    TRAINED_V5_DIR.mkdir(parents=True, exist_ok=True)

    benchmark_long_csv = Path(args.benchmark_long_csv) if args.benchmark_long_csv else _latest_benchmark_long_csv()
    if not benchmark_long_csv.exists():
        raise SystemExit(f"Benchmark long CSV not found: {benchmark_long_csv}")

    combined = _build_training_frame(benchmark_long_csv)
    grid = _generate_simplex_grid(float(args.grid_step))

    node_weights, node_metrics = _find_node_global_weights(combined, grid)
    villain_node_weights, villain_node_records = _find_villain_node_overrides(combined, grid, node_weights)
    street_overrides, street_records = _find_street_overrides(
        combined,
        grid,
        villain_node_weights,
        min_rows=int(args.street_min_rows),
        min_gain=float(args.street_min_gain),
    )

    final_eval = _evaluate_hierarchy(combined, node_weights, villain_node_weights, street_overrides)

    best_singles = {}
    for version in MODEL_ORDER_V5:
        df = combined.copy()
        # Build one-hot weight array
        weights = np.array([1.0 if version == v else 0.0 for v in MODEL_ORDER_V5], dtype=float)
        eval_single = _evaluate_hierarchy(
            df,
            node_weights={node: weights for node in combined["node"].unique()},
            villain_node_weights={},
            street_overrides={},
        )
        best_singles[version] = eval_single["overall"]

    config = {
        "model_name": "v5",
        "model_family": "dual_target_villain_street_blend",
        "config_version": "v5_dual_target_villain_street_blend_v1",
        "config_source": f"equal-weight OOF+benchmark tuning using {benchmark_long_csv.name}",
        "target_priority": "equal-weight OOF distribution rows + benchmark rows; avg_prob_abs_error first, soft_brier second",
        "size_model_stack": V5_SIZE_STACK,
        "expert_model_order": list(MODEL_ORDER_V5),
        "training_context": {
            "benchmark_long_csv": str(benchmark_long_csv),
            "oof_rows": int((combined["dataset"] == "oof").sum()),
            "benchmark_rows": int((combined["dataset"] == "benchmark").sum()),
            "group_weighting": {"oof_total": 0.5, "benchmark_total": 0.5},
        },
        "selection_thresholds": {
            "grid_step": float(args.grid_step),
            "street_min_rows": int(args.street_min_rows),
            "street_min_gain": float(args.street_min_gain),
        },
        "node_global_blend_weights": {node: _weight_map(weights) for node, weights in node_weights.items()},
        "villain_node_blend_weights": {
            f"{villain}__{node}": _weight_map(weights)
            for (villain, node), weights in sorted(villain_node_weights.items())
        },
        "villain_node_street_blend_weights": {
            f"{villain}__{node}__{street}": _weight_map(weights)
            for (villain, node, street), weights in sorted(street_overrides.items())
        },
        "design_reference": {
            "best_single_experts_overall": best_singles,
            "node_global_blend_metrics": node_metrics,
            "final_hierarchy_metrics": final_eval,
        },
        "notes": [
            "V5 remains a blend of v1/v2/v3/v4 raw action probabilities rather than a standalone learner.",
            "This revision is tuned against both the full honest OOF distribution-labeled universe and the benchmark library, weighted equally at the dataset level.",
            "Villain_type remains the main routing variable, with optional street overrides where the combined data strongly supports them.",
            "Final action selection continues to sample from the blended distribution.",
            "Sizing is delegated to size-model v2.",
        ],
    }

    TRAINED_V5_CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

    villain_counts = Counter(villain for villain, _ in villain_node_weights.keys())
    node_counts = Counter(node for _, node in villain_node_weights.keys())
    summary = {
        **config,
        "villain_override_count": int(len(villain_counts)),
        "villain_node_override_count": int(len(villain_node_weights)),
        "villain_node_street_override_count": int(len(street_overrides)),
        "override_counts_by_villain": dict(villain_counts),
        "override_counts_by_node": dict(node_counts),
        "villain_node_records": villain_node_records,
        "street_override_records": street_records,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 72)
    print("Preparing Villain Calibration Model V5")
    print("=" * 72)
    print(f"Config path:            {TRAINED_V5_CONFIG_PATH}")
    print(f"Summary path:           {SUMMARY_PATH}")
    print(f"Config version:         {config['config_version']}")
    print(f"Config source:          {config['config_source']}")
    print(f"Expert models:          {MODEL_ORDER_V5}")
    print(f"Size stack:             {V5_SIZE_STACK}")
    print(f"Node fallbacks:         {config['node_global_blend_weights']}")
    print(f"Villain×node overrides: {len(villain_node_weights)}")
    print(f"Street overrides:       {len(street_overrides)}")
    print()
    print("Final dual-target metrics:")
    print(json.dumps(final_eval, indent=2))


if __name__ == "__main__":
    main()
