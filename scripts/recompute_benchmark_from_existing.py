
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from run_benchmark_quiz_all_versions import (
    BENCHMARK_RUNS_DIR,
    VERSIONS,
    _avg_prob_abs_error,
    _load_all_benchmark_files,
    _load_benchmark_entries,
    _normalize_probs,
    _size_abs_error,
    _soft_brier,
    _soft_cross_entropy,
    _version_result,
)

def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)

def _load_user_answers(existing_long_csv: Path) -> dict[tuple[str, str], dict[str, object]]:
    df = pd.read_csv(existing_long_csv)
    if df.empty:
        raise SystemExit(f"No rows found in {existing_long_csv}")
    # One canonical human answer per benchmark_source + spot_id
    answer_rows = (
        df.sort_values(["benchmark_source", "spot_id", "version"])
          .groupby(["benchmark_source", "spot_id"], as_index=False)
          .first()
    )
    out: dict[tuple[str, str], dict[str, object]] = {}
    for _, row in answer_rows.iterrows():
        key = (str(row["benchmark_source"]), str(row["spot_id"]))
        user_distribution: dict[str, float] = {}
        for action in ["x", "b", "f", "c", "r"]:
            value = row.get(f"user_p_{action}")
            if pd.notna(value):
                user_distribution[action] = float(value)
        user_size = None if pd.isna(row.get("user_size")) else float(row.get("user_size"))
        out[key] = {
            "user_top_action": None if pd.isna(row.get("user_top_action")) else str(row.get("user_top_action")),
            "user_size": user_size,
            "user_distribution": user_distribution,
        }
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score all benchmark spots using an existing benchmark long CSV as the source of human answers.")
    parser.add_argument("--existing-long-csv", required=True, help="Existing benchmark long CSV with the manual answers already recorded.")
    parser.add_argument("--output-prefix", required=True, help="Prefix for the recomputed run, e.g. cycle_2_v3redesign.")
    parser.add_argument("--no-temperature-v3", action="store_true", help="Disable temperature for legacy V3 paths. Redesigned V3 ignores temperature anyway.")
    args = parser.parse_args()

    existing_long_csv = Path(args.existing_long_csv)
    if not existing_long_csv.exists():
        raise SystemExit(f"Missing existing long CSV: {existing_long_csv}")

    benchmark_files = _load_all_benchmark_files()
    if not benchmark_files:
        raise SystemExit("No benchmark JSONL files found under data/benchmark_sets/.")

    entries = _load_benchmark_entries(benchmark_files)
    if not entries:
        raise SystemExit("Selected benchmark inputs were empty.")

    answers = _load_user_answers(existing_long_csv)

    BENCHMARK_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"{args.output_prefix}__manual_compare__{_utc_now_compact()}"
    wide_csv = BENCHMARK_RUNS_DIR / f"{run_id}_wide.csv"
    long_csv = BENCHMARK_RUNS_DIR / f"{run_id}_long.csv"

    _print_header("Recompute Benchmark Comparison From Existing Answers")
    print(f"Existing answers CSV:   {existing_long_csv}")
    print(f"Benchmark files:       {len(benchmark_files)}")
    print(f"Wide output CSV:       {wide_csv}")
    print(f"Long output CSV:       {long_csv}")
    print(f"Spot count:            {len(entries)}")
    print()

    wide_rows: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []

    for idx, (benchmark_source, spot) in enumerate(entries, start=1):
        key = (benchmark_source, spot.spot_id)
        answer = answers.get(key)
        if not answer:
            raise SystemExit(f"No saved manual answer found for benchmark_source={benchmark_source} spot_id={spot.spot_id}")

        user_distribution = dict(answer["user_distribution"])
        user_top_action = answer["user_top_action"]
        user_size = answer["user_size"]

        row: dict[str, object] = {
            "benchmark_source": benchmark_source,
            "spot_id": spot.spot_id,
            "scenario_id": spot.scenario_id,
            "villain_type": spot.villain_type,
            "street": spot.street,
            "node": spot.node,
            "user_top_action": user_top_action,
            "user_size": user_size,
        }
        for action in ["x", "b", "f", "c", "r"]:
            row[f"user_p_{action}"] = user_distribution.get(action)

        for version in VERSIONS:
            result, raw_probs, top_action, selected_action, selection_probs, selection_mode, temperature = _version_result(
                version, spot, use_temperature_v3=not args.no_temperature_v3
            )
            status = result.get("status", "ok") if isinstance(result, dict) else "ok"
            if version in {"v1", "v2", "v4", "v5"} and raw_probs is None:
                status = "unavailable"

            row[f"{version}_status"] = status
            row[f"{version}_unavailable_reason"] = result.get("unavailable_reason") if isinstance(result, dict) else None
            row[f"{version}_top_action"] = top_action
            row[f"{version}_selected_action"] = selected_action
            row[f"{version}_selection_mode"] = selection_mode
            row[f"{version}_temperature"] = temperature

            normalized_raw = _normalize_probs(raw_probs) if raw_probs else None
            normalized_selection = _normalize_probs(selection_probs) if selection_probs else None
            for action in ["x", "b", "f", "c", "r"]:
                row[f"{version}_p_{action}"] = normalized_raw.get(action) if normalized_raw else None
                row[f"{version}_selection_p_{action}"] = normalized_selection.get(action) if normalized_selection else None

            row[f"{version}_avg_prob_abs_error"] = _avg_prob_abs_error(user_distribution, normalized_raw, spot.legal_actions)
            row[f"{version}_soft_brier"] = _soft_brier(user_distribution, normalized_raw, spot.legal_actions)
            row[f"{version}_soft_cross_entropy"] = _soft_cross_entropy(user_distribution, normalized_raw, spot.legal_actions)
            row[f"{version}_top_action_match"] = (user_top_action == top_action) if top_action is not None else None
            row[f"{version}_selected_action_match"] = (user_top_action == selected_action) if selected_action is not None else None
            row[f"{version}_size_abs_error_raw"] = _size_abs_error(user_top_action, user_size, result)
            row[f"{version}_pred_open_bet_size_raw"] = result.get("pred_open_bet_size_raw") if isinstance(result, dict) else None
            row[f"{version}_pred_raise_to_raw"] = result.get("pred_raise_to_raw") if isinstance(result, dict) else None

            long_rows.append({
                "version": version,
                "benchmark_source": benchmark_source,
                "spot_id": spot.spot_id,
                "scenario_id": spot.scenario_id,
                "villain_type": spot.villain_type,
                "street": spot.street,
                "node": spot.node,
                "user_top_action": user_top_action,
                "user_size": user_size,
                "status": status,
                "unavailable_reason": row[f"{version}_unavailable_reason"],
                "top_action": top_action,
                "selected_action": selected_action,
                "selection_mode": selection_mode,
                "temperature": temperature,
                "avg_prob_abs_error": row[f"{version}_avg_prob_abs_error"],
                "soft_brier": row[f"{version}_soft_brier"],
                "soft_cross_entropy": row[f"{version}_soft_cross_entropy"],
                "top_action_match": row[f"{version}_top_action_match"],
                "selected_action_match": row[f"{version}_selected_action_match"],
                "size_abs_error_raw": row[f"{version}_size_abs_error_raw"],
                **{f"user_p_{a}": row[f"user_p_{a}"] for a in ["x","b","f","c","r"]},
                **{f"pred_p_{a}": row[f"{version}_p_{a}"] for a in ["x","b","f","c","r"]},
                **{f"selection_p_{a}": row[f"{version}_selection_p_{a}"] for a in ["x","b","f","c","r"]},
            })
        wide_rows.append(row)

    pd.DataFrame(wide_rows).to_csv(wide_csv, index=False)
    pd.DataFrame(long_rows).to_csv(long_csv, index=False)

    print("=" * 72)
    print("Benchmark Recompute Saved")
    print("=" * 72)
    print(f"Rows saved:            {len(wide_rows)} spots")
    print(f"Wide CSV:              {wide_csv}")
    print(f"Long CSV:              {long_csv}")
    print()
    print(f"Benchmark sources:     {dict(Counter([r['benchmark_source'] for r in wide_rows]))}")
    print(f"Villain coverage:      {dict(Counter([r['villain_type'] for r in wide_rows]))}")
    print(f"Street coverage:       {dict(Counter([r['street'] for r in wide_rows]))}")
    print(f"Node coverage:         {dict(Counter([r['node'] for r in wide_rows]))}")

if __name__ == "__main__":
    main()
