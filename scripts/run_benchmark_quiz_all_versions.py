from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.features import derive_predictors, flatten_predictors_for_model
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.labeling import format_distribution_for_cli, prompt_action_distribution, prompt_size_if_needed
from lab.model_inference import predict_for_spot as predict_for_spot_v1
from lab.model_inference_v2 import predict_for_spot_v2
from lab.model_inference_v3 import predict_for_spot_v3
from lab.model_inference_v4 import predict_for_spot_v4
from lab.model_inference_v5 import predict_for_spot_v5
from lab.model_inference_v6 import predict_for_spot_v6
from lab.schemas import FacingAction, GeneratedSpot, PriorActionEvent
from lab.ui import format_action_events_for_villain_ui, format_spot_for_cli

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError("scripts/run_benchmark_quiz_all_versions.py requires numpy and pandas.") from exc

BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark_sets"
BENCHMARK_RUNS_DIR = PROJECT_ROOT / "data" / "benchmark_runs"
VERSIONS = ["v1", "v2", "v3", "v4", "v5", "v6"]


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")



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



def _load_all_benchmark_files() -> list[Path]:
    return sorted(path for path in BENCHMARK_DIR.glob("*.jsonl") if path.is_file())



def _rehydrate_spot(data: dict[str, Any]) -> GeneratedSpot:
    prior_actions = [PriorActionEvent(**event) for event in data["prior_actions"]]
    facing_action = FacingAction(**data["facing_action"])
    return GeneratedSpot(
        spot_id=data["spot_id"],
        created_at=data["created_at"],
        villain_type=data["villain_type"],
        scenario_id=data["scenario_id"],
        scenario_name=data["scenario_name"],
        hero_position=data["hero_position"],
        villain_position=data["villain_position"],
        villain_is_ip=data["villain_is_ip"],
        hero_is_aggressor_preflop=data["hero_is_aggressor_preflop"],
        street=data["street"],
        node=data["node"],
        open_action_type=data.get("open_action_type"),
        pot_size=data["pot_size"],
        effective_stack_size=data["effective_stack_size"],
        board=list(data["board"]),
        villain_hand=list(data["villain_hand"]),
        prior_actions=prior_actions,
        facing_action=facing_action,
        legal_actions=list(data["legal_actions"]),
    )



def _load_benchmark_entries(paths: list[Path]) -> list[tuple[str, GeneratedSpot]]:
    seen: set[str] = set()
    out: list[tuple[str, GeneratedSpot]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                spot = _rehydrate_spot(json.loads(line))
                if spot.spot_id in seen:
                    continue
                seen.add(spot.spot_id)
                out.append((path.stem, spot))
    return out



def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(v)) for v in probs.values()))
    if total <= 0.0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: max(0.0, float(v)) / total for k, v in probs.items()}



def _extract_probs_for_spot(spot: GeneratedSpot, result: dict[str, object]) -> dict[str, float] | None:
    if result.get("status") == "unavailable":
        return None
    if spot.node == "open_action":
        px = result.get("p_x")
        pb = result.get("p_b")
        if px is None or pb is None:
            return None
        return {"x": float(px), "b": float(pb)}
    pf = result.get("p_f")
    pc = result.get("p_c")
    pr = result.get("p_r")
    if pf is None or pc is None or pr is None:
        return None
    return {"f": float(pf), "c": float(pc), "r": float(pr)}



def _top_action(probs: dict[str, float] | None) -> str | None:
    if not probs:
        return None
    norm = _normalize_probs(probs)
    return max(norm, key=norm.get)



def _avg_prob_abs_error(user_distribution: dict[str, float], model_probs: dict[str, float] | None, legal_actions: list[str]) -> float | None:
    if not model_probs:
        return None
    return float(np.mean([abs(float(user_distribution.get(a, 0.0)) - float(model_probs.get(a, 0.0))) for a in legal_actions]))



def _soft_brier(user_distribution: dict[str, float], model_probs: dict[str, float] | None, legal_actions: list[str]) -> float | None:
    if not model_probs:
        return None
    true_arr = np.array([float(user_distribution.get(a, 0.0)) for a in legal_actions], dtype=float)
    pred_arr = np.array([float(model_probs.get(a, 0.0)) for a in legal_actions], dtype=float)
    total = float(pred_arr.sum())
    pred_arr = pred_arr / total if total > 0 else np.full(len(pred_arr), 1.0 / len(pred_arr), dtype=float)
    return float(np.mean((true_arr - pred_arr) ** 2))



def _soft_cross_entropy(user_distribution: dict[str, float], model_probs: dict[str, float] | None, legal_actions: list[str]) -> float | None:
    if not model_probs:
        return None
    true_arr = np.array([float(user_distribution.get(a, 0.0)) for a in legal_actions], dtype=float)
    pred_arr = np.array([max(1e-6, float(model_probs.get(a, 0.0))) for a in legal_actions], dtype=float)
    pred_arr = pred_arr / pred_arr.sum()
    return float(-(true_arr * np.log(pred_arr)).sum())



def _size_abs_error(user_action: str, user_size: float | None, result: dict[str, object]) -> float | None:
    if user_size is None:
        return None
    if user_action == "b" and result.get("pred_open_bet_size_raw") is not None:
        return abs(float(user_size) - float(result["pred_open_bet_size_raw"]))
    if user_action == "r" and result.get("pred_raise_to_raw") is not None:
        return abs(float(user_size) - float(result["pred_raise_to_raw"]))
    return None



def _version_result(version: str, spot: GeneratedSpot, *, use_temperature_v3: bool) -> tuple[dict[str, object], dict[str, float] | None, str | None, str | None, dict[str, float] | None, str | None, float | None]:
    if version == "v1":
        flat = flatten_predictors_for_model(derive_predictors(spot))
        result = predict_for_spot_v1(spot, flat)
        probs = _extract_probs_for_spot(spot, result)
        top = _top_action(probs)
        return result, probs, top, result.get("pred_action"), probs, "argmax", None

    if version == "v2":
        predictors_v4 = build_v4_feature_dict(derive_predictors_v3(spot), node=spot.node)
        result = predict_for_spot_v2(spot, predictors_v4)
        probs = result.get("raw_action_probs") or _extract_probs_for_spot(spot, result)
        top = result.get("pred_top_action") or _top_action(probs)
        selection_probs = result.get("selection_action_probs") or probs
        return result, probs, top, result.get("pred_action"), selection_probs, result.get("selection_mode") or "raw_weighted_sample", None

    if version == "v3":
        flat = flatten_predictors_for_model(derive_predictors(spot))
        result = predict_for_spot_v3(spot, flat, use_temperature=use_temperature_v3)
        probs = result.get("raw_action_probs") or _extract_probs_for_spot(spot, result)
        top = result.get("pred_top_action") or _top_action(probs)
        selection_probs = result.get("selection_action_probs") or probs
        return result, probs, top, result.get("pred_action"), selection_probs, result.get("selection_mode"), result.get("temperature")

    if version == "v4":
        flat = flatten_predictors_for_model(derive_predictors(spot))
        result = predict_for_spot_v4(spot, flat)
        probs = result.get("raw_action_probs") or _extract_probs_for_spot(spot, result)
        top = result.get("pred_top_action") or _top_action(probs)
        selection_probs = result.get("selection_action_probs") or probs
        return result, probs, top, result.get("pred_action"), selection_probs, result.get("selection_mode") or "raw_weighted_sample", result.get("temperature")

    if version == "v5":
        flat = flatten_predictors_for_model(derive_predictors(spot))
        result = predict_for_spot_v5(spot, flat)
        probs = result.get("raw_action_probs") or _extract_probs_for_spot(spot, result)
        top = result.get("pred_top_action") or _top_action(probs)
        selection_probs = result.get("selection_action_probs") or probs
        return result, probs, top, result.get("pred_action"), selection_probs, result.get("selection_mode") or "benchmark_tuned_weighted_blend", result.get("temperature")

    flat = flatten_predictors_for_model(derive_predictors(spot))
    result = predict_for_spot_v6(spot, flat)
    probs = result.get("raw_action_probs") or _extract_probs_for_spot(spot, result)
    top = result.get("pred_top_action") or _top_action(probs)
    selection_probs = result.get("selection_action_probs") or probs
    return result, probs, top, result.get("pred_action"), selection_probs, result.get("selection_mode") or "deterministic_top_action", result.get("temperature")



def _print_version_preview(version: str, spot: GeneratedSpot, row: dict[str, object]) -> None:
    prefix = f"  {version}:"
    if row[f"{version}_status"] != "ok":
        print(f"{prefix} unavailable -> {row.get(f'{version}_unavailable_reason')}")
        return
    if spot.node == "open_action":
        print(
            f"{prefix} raw probs x={_fmt(row.get(f'{version}_p_x'))} b={_fmt(row.get(f'{version}_p_b'))} | "
            f"top={row.get(f'{version}_top_action')} selected={row.get(f'{version}_selected_action')} "
            f"mode={row.get(f'{version}_selection_mode')} temp={_fmt(row.get(f'{version}_temperature'))}"
        )
    else:
        print(
            f"{prefix} raw probs f={_fmt(row.get(f'{version}_p_f'))} c={_fmt(row.get(f'{version}_p_c'))} r={_fmt(row.get(f'{version}_p_r'))} | "
            f"top={row.get(f'{version}_top_action')} selected={row.get(f'{version}_selected_action')} "
            f"mode={row.get(f'{version}_selection_mode')} temp={_fmt(row.get(f'{version}_temperature'))}"
        )



def _base_spot_row(spot: GeneratedSpot) -> dict[str, object]:
    previous_street_events = [e for e in spot.prior_actions if e.street != spot.street]
    current_street_prefix = [e for e in spot.prior_actions if e.street == spot.street]
    return {
        "spot_id": spot.spot_id,
        "scenario_id": spot.scenario_id,
        "scenario_name": spot.scenario_name,
        "villain_type": spot.villain_type,
        "street": spot.street,
        "node": spot.node,
        "open_action_type": spot.open_action_type,
        "hero_position": spot.hero_position,
        "villain_position": spot.villain_position,
        "villain_is_ip": spot.villain_is_ip,
        "hero_is_aggressor_preflop": spot.hero_is_aggressor_preflop,
        "pot_size": spot.pot_size,
        "effective_stack_size": spot.effective_stack_size,
        "board": " ".join(spot.board),
        "villain_hand": " ".join(spot.villain_hand),
        "previous_action": format_action_events_for_villain_ui(previous_street_events) if previous_street_events else "NA",
        "current_street_prefix": format_action_events_for_villain_ui(current_street_prefix) if current_street_prefix else "NA",
        "facing_action_kind": spot.facing_action.kind,
        "facing_action_amount": spot.facing_action.amount,
        "legal_actions": " / ".join(spot.legal_actions),
    }



def _version_long_records(row: dict[str, object], versions: list[str]) -> list[dict[str, object]]:
    out = []
    for version in versions:
        record = {
            "version": version,
            "benchmark_source": row.get("benchmark_source"),
            "spot_id": row["spot_id"],
            "scenario_id": row["scenario_id"],
            "villain_type": row["villain_type"],
            "street": row["street"],
            "node": row["node"],
            "user_top_action": row["user_top_action"],
            "user_size": row["user_size"],
            "status": row.get(f"{version}_status"),
            "unavailable_reason": row.get(f"{version}_unavailable_reason"),
            "top_action": row.get(f"{version}_top_action"),
            "selected_action": row.get(f"{version}_selected_action"),
            "selection_mode": row.get(f"{version}_selection_mode"),
            "temperature": row.get(f"{version}_temperature"),
            "avg_prob_abs_error": row.get(f"{version}_avg_prob_abs_error"),
            "soft_brier": row.get(f"{version}_soft_brier"),
            "soft_cross_entropy": row.get(f"{version}_soft_cross_entropy"),
            "top_action_match": row.get(f"{version}_top_action_match"),
            "selected_action_match": row.get(f"{version}_selected_action_match"),
            "size_abs_error_raw": row.get(f"{version}_size_abs_error_raw"),
        }
        for action in ["x", "b", "f", "c", "r"]:
            record[f"user_p_{action}"] = row.get(f"user_p_{action}")
            record[f"pred_p_{action}"] = row.get(f"{version}_p_{action}")
            record[f"selection_p_{action}"] = row.get(f"{version}_selection_p_{action}")
        out.append(record)
    return out



def main() -> None:
    parser = argparse.ArgumentParser(description="Run one manual benchmark quiz and score all available action versions on the same frozen spots.")
    parser.add_argument("--benchmark-file", type=str, default=None, help="Optional exact benchmark JSONL path.")
    parser.add_argument("--output-prefix", type=str, default=None, help="Optional run prefix. Defaults to the latest benchmark stem even when multiple benchmark sets are combined.")
    parser.add_argument("--reveal-after-each", action="store_true", help="Show model outputs after each answer.")
    parser.add_argument("--no-temperature-v3", action="store_true", help="Disable v3 temperature during selection.")
    args = parser.parse_args()

    benchmark_files = [Path(args.benchmark_file)] if args.benchmark_file else _load_all_benchmark_files()
    benchmark_files = [path for path in benchmark_files if path.exists()]
    if not benchmark_files:
        raise SystemExit("No benchmark files found. Run scripts/generate_benchmark_set.py first or pass --benchmark-file.")

    entries = _load_benchmark_entries(benchmark_files)
    if not entries:
        raise SystemExit("Selected benchmark inputs were empty.")

    BENCHMARK_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    output_prefix = args.output_prefix or benchmark_files[-1].stem
    run_id = f"{output_prefix}__manual_compare__{_utc_now_compact()}"
    wide_csv = BENCHMARK_RUNS_DIR / f"{run_id}_wide.csv"
    long_csv = BENCHMARK_RUNS_DIR / f"{run_id}_long.csv"

    _print_header("Manual Benchmark Quiz: v1 vs v2 vs v3 vs v4 vs v5")
    if len(benchmark_files) == 1:
        print(f"Benchmark file:        {benchmark_files[0]}")
    else:
        print(f"Benchmark files:       {len(benchmark_files)}")
        for path in benchmark_files:
            print(f"  - {path}")
    print(f"Wide output CSV:       {wide_csv}")
    print(f"Long output CSV:       {long_csv}")
    print(f"Spot count:            {len(entries)}")
    print("This quiz does NOT write anything into calibration.db.")
    print("Enter q at the distribution prompt to stop early.")
    print()

    wide_rows: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []

    try:
        for idx, (benchmark_source, spot) in enumerate(entries, start=1):
            print("-" * 72)
            print(f"Spot #{idx} / {len(entries)}")
            print(format_spot_for_cli(spot))
            print("-" * 72)

            user_distribution = prompt_action_distribution(spot.legal_actions)
            if user_distribution is None:
                print("\nStopping early.")
                break
            user_top_action = max(spot.legal_actions, key=lambda action: user_distribution.get(action, 0.0))
            user_size = prompt_size_if_needed(user_top_action)

            row = _base_spot_row(spot)
            row["benchmark_source"] = benchmark_source
            row["user_top_action"] = user_top_action
            row["user_size"] = user_size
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

            print("Recorded.")
            print(f"  benchmark_source:      {benchmark_source}")
            print(f"  top_action:            {user_top_action}")
            print(f"  distribution:          {format_distribution_for_cli(user_distribution, list(spot.legal_actions))}")
            print(f"  size:                  {user_size}")
            if args.reveal_after_each:
                for version in VERSIONS:
                    _print_version_preview(version, spot, row)
            print()

            wide_rows.append(row)
            long_rows.extend(_version_long_records(row, VERSIONS))

    except (KeyboardInterrupt, EOFError):
        print("\nStopped early.")

    if not wide_rows:
        print("No responses were recorded. Nothing to save.")
        return

    wide_df = pd.DataFrame(wide_rows)
    long_df = pd.DataFrame(long_rows)
    wide_df.to_csv(wide_csv, index=False)
    long_df.to_csv(long_csv, index=False)

    _print_header("Benchmark Run Saved")
    print(f"Rows saved:            {len(wide_rows)} spots")
    print(f"Wide CSV:              {wide_csv}")
    print(f"Long CSV:              {long_csv}")
    print()
    if "benchmark_source" in wide_df.columns:
        print(f"Benchmark sources:     {dict(Counter(wide_df['benchmark_source']))}")
    print(f"Scenario coverage:     {dict(Counter(wide_df['scenario_id']))}")
    print(f"Villain coverage:      {dict(Counter(wide_df['villain_type']))}")
    print(f"Street coverage:       {dict(Counter(wide_df['street']))}")
    print(f"Node coverage:         {dict(Counter(wide_df['node']))}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
