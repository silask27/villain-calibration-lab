from __future__ import annotations

import argparse
import json
import sqlite3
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
    raise ImportError("scripts/analyze_benchmark_run.py requires numpy and pandas.") from exc

BENCHMARK_RUNS_DIR = PROJECT_ROOT / "data" / "benchmark_runs"
OUTPUT_DIR = PROJECT_ROOT / "data" / "benchmark_analysis"
DB_PATH = PROJECT_ROOT / "data" / "calibration.db"
VERSIONS = ["v1", "v2", "v3", "v4"]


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


def _load_latest_long_csv() -> Path | None:
    files = sorted(BENCHMARK_RUNS_DIR.glob("*_long.csv"))
    return files[-1] if files else None


def _load_distribution_coverage() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["node", "villain_type", "distribution_rows"])
    con = sqlite3.connect(DB_PATH)
    try:
        rows = con.execute(
            """
            SELECT s.node, s.villain_type, l.label_json
            FROM labels l
            JOIN spots s ON s.spot_id = l.spot_id
            """
        ).fetchall()
    finally:
        con.close()
    counts: dict[tuple[str, str], int] = {}
    for node, villain_type, label_json in rows:
        try:
            payload = json.loads(label_json)
        except Exception:
            continue
        if payload.get("labeling_mode") != "distribution":
            continue
        key = (str(node), str(villain_type))
        counts[key] = counts.get(key, 0) + 1
    out_rows = [
        {"node": node, "villain_type": villain, "distribution_rows": count}
        for (node, villain), count in counts.items()
    ]
    return pd.DataFrame(out_rows)


def _pairwise_disagreement_for_spot(group: pd.DataFrame) -> float | None:
    available = group[group["status"] == "ok"].copy()
    if len(available) < 2:
        return None
    vecs = []
    for _, row in available.iterrows():
        legal = []
        for suffix in ["x", "b", "f", "c", "r"]:
            value = row.get(f"pred_p_{suffix}")
            if pd.notna(value):
                legal.append((suffix, float(value)))
        if not legal:
            continue
        vecs.append(np.array([v for _, v in legal], dtype=float))
    if len(vecs) < 2:
        return None
    distances = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            a = vecs[i] / vecs[i].sum() if vecs[i].sum() > 0 else np.full(len(vecs[i]), 1.0 / len(vecs[i]))
            b = vecs[j] / vecs[j].sum() if vecs[j].sum() > 0 else np.full(len(vecs[j]), 1.0 / len(vecs[j]))
            distances.append(float(np.abs(a - b).sum()))
    if not distances:
        return None
    return float(np.mean(distances))


def _version_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for version, g in long_df.groupby("version"):
        rows.append({
            "version": version,
            "rows": int(len(g)),
            "available_rows": int((g["status"] == "ok").sum()),
            "unavailable_rows": int((g["status"] != "ok").sum()),
            "avg_prob_abs_error": float(pd.to_numeric(g["avg_prob_abs_error"], errors="coerce").dropna().mean()) if g["avg_prob_abs_error"].notna().any() else np.nan,
            "soft_brier": float(pd.to_numeric(g["soft_brier"], errors="coerce").dropna().mean()) if g["soft_brier"].notna().any() else np.nan,
            "soft_cross_entropy": float(pd.to_numeric(g["soft_cross_entropy"], errors="coerce").dropna().mean()) if g["soft_cross_entropy"].notna().any() else np.nan,
            "top_action_acc": float(pd.to_numeric(g["top_action_match"], errors="coerce").dropna().mean()) if g["top_action_match"].notna().any() else np.nan,
            "selected_action_acc": float(pd.to_numeric(g["selected_action_match"], errors="coerce").dropna().mean()) if g["selected_action_match"].notna().any() else np.nan,
            "size_mae_raw": float(pd.to_numeric(g["size_abs_error_raw"], errors="coerce").dropna().mean()) if g["size_abs_error_raw"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values(by="version").reset_index(drop=True)


def _slice_summary(long_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in long_df.groupby(group_cols + ["version"]):
        key_values = list(keys) if isinstance(keys, tuple) else [keys]
        record = {col: key_values[idx] for idx, col in enumerate(group_cols + ["version"])}
        record.update({
            "rows": int(len(g)),
            "available_rows": int((g["status"] == "ok").sum()),
            "avg_prob_abs_error": float(pd.to_numeric(g["avg_prob_abs_error"], errors="coerce").dropna().mean()) if g["avg_prob_abs_error"].notna().any() else np.nan,
            "soft_brier": float(pd.to_numeric(g["soft_brier"], errors="coerce").dropna().mean()) if g["soft_brier"].notna().any() else np.nan,
            "top_action_acc": float(pd.to_numeric(g["top_action_match"], errors="coerce").dropna().mean()) if g["top_action_match"].notna().any() else np.nan,
            "selected_action_acc": float(pd.to_numeric(g["selected_action_match"], errors="coerce").dropna().mean()) if g["selected_action_match"].notna().any() else np.nan,
        })
        rows.append(record)
    return pd.DataFrame(rows).sort_values(by=group_cols + ["version"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a manual benchmark run across v1/v2/v3/v4 and suggest next-cycle targets.")
    parser.add_argument("--long-csv", type=str, default=None, help="Path to *_long.csv from run_benchmark_quiz_all_versions.py")
    parser.add_argument("--top-n", type=int, default=10, help="How many priority rows to print/save.")
    args = parser.parse_args()

    long_csv = Path(args.long_csv) if args.long_csv else _load_latest_long_csv()
    if long_csv is None or not long_csv.exists():
        raise SystemExit("No benchmark run CSV found. Run scripts/run_benchmark_quiz_all_versions.py first or pass --long-csv.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    long_df = pd.read_csv(long_csv)
    if long_df.empty:
        raise SystemExit(f"Benchmark run CSV is empty: {long_csv}")

    overall = _version_summary(long_df)
    by_node = _slice_summary(long_df, ["node"])
    by_villain = _slice_summary(long_df, ["villain_type"])
    by_benchmark_source = _slice_summary(long_df, ["benchmark_source"]) if "benchmark_source" in long_df.columns else pd.DataFrame()

    wide_spot = (
        long_df.pivot_table(
            index=["spot_id", "scenario_id", "villain_type", "street", "node", "user_top_action"],
            columns="version",
            values=["avg_prob_abs_error", "top_action_match", "selected_action_match"],
            aggfunc="first",
        )
        .reset_index()
    )
    wide_spot.columns = ["__".join([str(part) for part in col if str(part) != ""]).strip("_") for col in wide_spot.columns.to_flat_index()]

    # attach disagreement per spot from long-form predictions
    disagreement_rows = []
    for spot_id, g in long_df.groupby("spot_id"):
        disagreement_rows.append({
            "spot_id": spot_id,
            "version_disagreement_l1": _pairwise_disagreement_for_spot(g),
        })
    disagreement_df = pd.DataFrame(disagreement_rows)
    wide_spot = wide_spot.merge(disagreement_df, on="spot_id", how="left")

    err_cols = [c for c in wide_spot.columns if c.startswith("avg_prob_abs_error__")]
    if err_cols:
        wide_spot["mean_avg_prob_abs_error"] = pd.to_numeric(wide_spot[err_cols].stack(), errors="coerce").groupby(level=0).mean().values
    else:
        wide_spot["mean_avg_prob_abs_error"] = np.nan

    coverage = _load_distribution_coverage()
    if not coverage.empty:
        slice_priority = (
            long_df[long_df["status"] == "ok"]
            .groupby(["node", "villain_type"], as_index=False)
            .agg(
                benchmark_rows=("spot_id", "nunique"),
                mean_avg_prob_abs_error=("avg_prob_abs_error", "mean"),
                mean_soft_brier=("soft_brier", "mean"),
            )
        )
        disagreement_by_slice = []
        for (node, villain), g in long_df.groupby(["node", "villain_type"]):
            per_spot = []
            for _, spot_g in g.groupby("spot_id"):
                value = _pairwise_disagreement_for_spot(spot_g)
                if value is not None:
                    per_spot.append(value)
            disagreement_by_slice.append({
                "node": node,
                "villain_type": villain,
                "mean_version_disagreement_l1": float(np.mean(per_spot)) if per_spot else np.nan,
            })
        disagreement_by_slice_df = pd.DataFrame(disagreement_by_slice)
        slice_priority = slice_priority.merge(disagreement_by_slice_df, on=["node", "villain_type"], how="left")
        slice_priority = slice_priority.merge(coverage, on=["node", "villain_type"], how="left")
        slice_priority["distribution_rows"] = slice_priority["distribution_rows"].fillna(0)
        slice_priority = slice_priority.sort_values(
            by=["mean_avg_prob_abs_error", "mean_version_disagreement_l1", "distribution_rows"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    else:
        slice_priority = pd.DataFrame()

    spot_priority = wide_spot.sort_values(
        by=["mean_avg_prob_abs_error", "version_disagreement_l1"],
        ascending=[False, False],
    ).reset_index(drop=True)

    overall_path = OUTPUT_DIR / f"{long_csv.stem}_overall.csv"
    node_path = OUTPUT_DIR / f"{long_csv.stem}_by_node.csv"
    villain_path = OUTPUT_DIR / f"{long_csv.stem}_by_villain.csv"
    benchmark_source_path = OUTPUT_DIR / f"{long_csv.stem}_by_benchmark_source.csv"
    slice_priority_path = OUTPUT_DIR / f"{long_csv.stem}_priority_slices.csv"
    spot_priority_path = OUTPUT_DIR / f"{long_csv.stem}_priority_spots.csv"

    overall.to_csv(overall_path, index=False)
    by_node.to_csv(node_path, index=False)
    by_villain.to_csv(villain_path, index=False)
    if not by_benchmark_source.empty:
        by_benchmark_source.to_csv(benchmark_source_path, index=False)
    if not slice_priority.empty:
        slice_priority.to_csv(slice_priority_path, index=False)
    spot_priority.to_csv(spot_priority_path, index=False)

    _print_header("Benchmark Comparison Across Versions")
    print(f"Input long CSV:        {long_csv}")
    print(f"Overall summary:       {overall_path}")
    print(f"By-node summary:       {node_path}")
    print(f"By-villain summary:    {villain_path}")
    if not by_benchmark_source.empty:
        print(f"By-benchmark-source:   {benchmark_source_path}")
    if not slice_priority.empty:
        print(f"Priority slices:       {slice_priority_path}")
    print(f"Priority spots:        {spot_priority_path}")
    print()
    print("Overall version summary:")
    for _, row in overall.iterrows():
        print(
            f"  {row['version']}: rows={int(row['rows'])} available={int(row['available_rows'])} unavailable={int(row['unavailable_rows'])} "
            f"avg_prob_abs_error={_fmt(row['avg_prob_abs_error'])} soft_brier={_fmt(row['soft_brier'])} "
            f"top_acc={_fmt(row['top_action_acc'])} selected_acc={_fmt(row['selected_action_acc'])}"
        )
    print()

    print("Highest-priority node x villain targets for next cycle:")
    if slice_priority.empty:
        print("  No slice priority table available.")
    else:
        for _, row in slice_priority.head(args.top_n).iterrows():
            print(
                f"  {row['node']} | {row['villain_type']}: benchmark_rows={int(row['benchmark_rows'])} "
                f"mean_error={_fmt(row['mean_avg_prob_abs_error'])} disagreement={_fmt(row['mean_version_disagreement_l1'])} "
                f"distribution_rows={int(row['distribution_rows'])}"
            )
    print()

    print("Top individual benchmark spots to revisit / target next:")
    for _, row in spot_priority.head(args.top_n).iterrows():
        print(
            f"  {row['spot_id']} | {row['node']} | {row['villain_type']} | {row['street']} | {row['scenario_id']} "
            f"mean_error={_fmt(row.get('mean_avg_prob_abs_error'))} disagreement={_fmt(row.get('version_disagreement_l1'))}"
        )
    print()
    print("Use the priority slices to choose next-cycle TRAINING targets.")
    print("Use the priority spots to choose next-cycle BENCHMARK or manual review targets.")


if __name__ == "__main__":
    main()
