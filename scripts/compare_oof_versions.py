from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError("scripts/compare_oof_versions.py requires numpy and pandas.") from exc

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "version_comparisons"

OOF_PATHS = {
    "v1": DATA_DIR / "model_eval_predictions.csv",
    "v2": DATA_DIR / "model_eval_predictions_v2.csv",
    "v3": DATA_DIR / "model_eval_predictions_v3.csv",
    "v4": DATA_DIR / "model_eval_predictions_v4.csv",
    "v5": DATA_DIR / "model_eval_predictions_v5_oof.csv",
}


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number):
        return "NA"
    return f"{number:.{digits}f}"


def _safe_mean(series: pd.Series) -> float | None:
    series = pd.to_numeric(series, errors="coerce")
    if series.notna().sum() == 0:
        return None
    return float(series.mean())


def _top_action_acc(true_actions: pd.Series, pred_actions: pd.Series) -> float | None:
    mask = true_actions.notna() & pred_actions.notna()
    if mask.sum() == 0:
        return None
    return float((true_actions[mask] == pred_actions[mask]).mean())


def _standardize_v1(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["version"] = "v1"
    out["label_type"] = "hard_label"
    out["pred_top_action"] = out.get("pred_top_action")
    if out["pred_top_action"].isna().any():
        out["pred_top_action"] = out.get("pred_action")
    out["soft_brier"] = pd.NA
    out["avg_prob_abs_error"] = pd.NA
    return out[[
        "version", "label_type", "spot_id", "node", "villain_type", "street", "scenario_id",
        "true_action", "pred_top_action", "soft_brier", "avg_prob_abs_error",
    ]]


def _standardize_v2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["version"] = "v2"
    out["label_type"] = "distribution_label"
    out["pred_top_action"] = out.get("pred_top_action")
    if out["pred_top_action"].isna().any():
        out["pred_top_action"] = out.get("pred_action")
    return out[[
        "version", "label_type", "spot_id", "node", "villain_type", "street", "scenario_id",
        "true_action", "pred_top_action", "soft_brier", "avg_prob_abs_error",
    ]]


def _standardize_soft_version(df: pd.DataFrame, version: str) -> pd.DataFrame:
    out = df.copy()
    out["version"] = version
    out["label_type"] = "distribution_label"
    # derive hard true action + top action from probability columns
    true_cols = [c for c in ["true_p_x", "true_p_b", "true_p_f", "true_p_c", "true_p_r"] if c in out.columns]
    pred_cols = [c for c in ["pred_p_x", "pred_p_b", "pred_p_f", "pred_p_c", "pred_p_r"] if c in out.columns]

    def _argmax_action(row: pd.Series, columns: list[str]) -> str | None:
        available = {c.split("_")[-1]: float(row[c]) for c in columns if pd.notna(row[c])}
        if not available:
            return None
        return max(available, key=available.get)

    out["true_action"] = out.apply(lambda row: _argmax_action(row, true_cols), axis=1)
    out["pred_top_action"] = out.get("pred_top_action")
    if out["pred_top_action"].isna().any():
        out["pred_top_action"] = out.apply(lambda row: _argmax_action(row, pred_cols), axis=1)

    def _soft_metrics(row: pd.Series) -> tuple[float | None, float | None]:
        if not true_cols or not pred_cols:
            return None, None
        pairs = []
        for suffix in ["x", "b", "f", "c", "r"]:
            tcol = f"true_p_{suffix}"
            pcol = f"pred_p_{suffix}"
            if tcol in row.index and pcol in row.index and pd.notna(row[tcol]) and pd.notna(row[pcol]):
                pairs.append((float(row[tcol]), float(row[pcol])))
        if not pairs:
            return None, None
        true = np.array([t for t, _ in pairs], dtype=float)
        pred = np.array([p for _, p in pairs], dtype=float)
        pred = pred / pred.sum() if pred.sum() > 0 else np.full(len(pred), 1.0 / len(pred))
        brier = float(np.mean((true - pred) ** 2))
        mae = float(np.mean(np.abs(true - pred)))
        return brier, mae

    metrics = out.apply(_soft_metrics, axis=1)
    out["soft_brier"] = [m[0] for m in metrics]
    out["avg_prob_abs_error"] = [m[1] for m in metrics]
    return out[[
        "version", "label_type", "spot_id", "node", "villain_type", "street", "scenario_id",
        "true_action", "pred_top_action", "soft_brier", "avg_prob_abs_error",
    ]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OOF evaluation outputs across v1/v2/v3/v4/v5.")
    parser.add_argument("--output-prefix", type=str, default="oof_compare", help="Output file prefix.")
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []
    missing = []
    for version, path in OOF_PATHS.items():
        if not path.exists():
            missing.append(f"{version}:{path}")
            continue
        df = pd.read_csv(path)
        if version == "v1":
            frames.append(_standardize_v1(df))
        elif version == "v2":
            frames.append(_standardize_v2(df))
        else:
            frames.append(_standardize_soft_version(df, version))

    if not frames:
        raise SystemExit("No OOF evaluation CSVs found. Run evaluate_models_oof*.py first.")

    combined = pd.concat(frames, ignore_index=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_path = OUTPUT_DIR / f"{args.output_prefix}_combined.csv"
    combined.to_csv(combined_path, index=False)

    overall_rows = []
    for version, g in combined.groupby("version"):
        overall_rows.append({
            "version": version,
            "label_type": g["label_type"].iloc[0],
            "rows": int(len(g)),
            "top_action_acc": _top_action_acc(g["true_action"], g["pred_top_action"]),
            "soft_brier": _safe_mean(g["soft_brier"]),
            "avg_prob_abs_error": _safe_mean(g["avg_prob_abs_error"]),
        })
    overall = pd.DataFrame(overall_rows).sort_values(by="version").reset_index(drop=True)
    overall_path = OUTPUT_DIR / f"{args.output_prefix}_overall.csv"
    overall.to_csv(overall_path, index=False)

    node_rows = []
    for (version, node), g in combined.groupby(["version", "node"]):
        node_rows.append({
            "version": version,
            "node": node,
            "rows": int(len(g)),
            "top_action_acc": _top_action_acc(g["true_action"], g["pred_top_action"]),
            "soft_brier": _safe_mean(g["soft_brier"]),
            "avg_prob_abs_error": _safe_mean(g["avg_prob_abs_error"]),
        })
    by_node = pd.DataFrame(node_rows).sort_values(by=["node", "version"]).reset_index(drop=True)
    by_node_path = OUTPUT_DIR / f"{args.output_prefix}_by_node.csv"
    by_node.to_csv(by_node_path, index=False)

    _print_header("OOF Comparison Across Versions")
    print(f"Combined CSV:          {combined_path}")
    print(f"Overall CSV:           {overall_path}")
    print(f"By-node CSV:           {by_node_path}")
    if missing:
        print(f"Missing inputs:        {missing}")
    print()
    print("Important: OOF comparison is most useful WITHIN a version over time.")
    print("Because v1, v2, v3, and v4 do not use identical label sets, the benchmark quiz is the primary apples-to-apples cross-version test.")
    print()
    print("Overall:")
    for _, row in overall.iterrows():
        print(
            f"  {row['version']}: rows={int(row['rows'])} label_type={row['label_type']} "
            f"top_acc={_fmt(row['top_action_acc'])} brier={_fmt(row['soft_brier'])} mae={_fmt(row['avg_prob_abs_error'])}"
        )
    print()
    print("By node:")
    for _, row in by_node.iterrows():
        print(
            f"  {row['version']} | {row['node']}: rows={int(row['rows'])} "
            f"top_acc={_fmt(row['top_action_acc'])} brier={_fmt(row['soft_brier'])} mae={_fmt(row['avg_prob_abs_error'])}"
        )


if __name__ == "__main__":
    main()
