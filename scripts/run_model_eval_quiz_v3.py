from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.labeling import (
    format_distribution_for_cli,
    prompt_action_distribution,
    prompt_size_if_needed,
)
from lab.model_inference_v3 import (
    OPEN_ACTION_PROB_MODEL_FILE,
    FACING_BET_CONTINUE_MODEL_FILE,
    FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE,
    FACING_RAISE_CONTINUE_MODEL_FILE,
    FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE,
    predict_for_spot_v3,
)
from lab.ui import format_action_events_for_villain_ui, format_spot_for_cli

try:
    import numpy as np
except ImportError as exc:
    raise ImportError("scripts/run_model_eval_quiz_v3.py requires numpy.") from exc


EVAL_RUNS_DIR = PROJECT_ROOT / "data" / "eval_runs"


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


def _build_balanced_schedule(values: list[Any], count: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


NODE_TO_REQUIRED_MODEL_PATHS = {
    "open_action": [OPEN_ACTION_PROB_MODEL_FILE],
    "facing_bet": [FACING_BET_CONTINUE_MODEL_FILE, FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE],
    "facing_raise": [FACING_RAISE_CONTINUE_MODEL_FILE, FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE],
}


def _available_nodes_v3() -> tuple[list[str], dict[str, list[str]]]:
    available: list[str] = []
    missing_by_node: dict[str, list[str]] = {}
    for node, paths in NODE_TO_REQUIRED_MODEL_PATHS.items():
        missing = [path.name for path in paths if not path.exists()]
        if missing:
            missing_by_node[node] = missing
        else:
            available.append(node)
    return available, missing_by_node


def _avg_probability_abs_error(user_distribution: dict[str, float], model_probs: dict[str, float], legal_actions: list[str]) -> float | None:
    diffs: list[float] = []
    for action in legal_actions:
        model_prob = model_probs.get(action)
        if model_prob is None:
            continue
        diffs.append(abs(float(user_distribution.get(action, 0.0)) - float(model_prob)))
    if not diffs:
        return None
    return float(sum(diffs) / len(diffs))


def _print_model_preview(spot, model_result: dict[str, object]) -> None:
    print("Model:")
    if model_result.get("status") == "unavailable":
        print(f"  unavailable_reason:      {model_result.get('unavailable_reason')}")
        return

    if spot.node == "open_action":
        print(f"  raw p_x:                 {_fmt(model_result['p_x'])}")
        print(f"  raw p_b:                 {_fmt(model_result['p_b'])}")
        print(f"  selected_action:         {model_result['pred_action']}")
        print(f"  selection_mode:          {model_result['selection_mode']}")
        print(f"  temperature:             {_fmt(model_result['temperature'])}")
        print(f"  pred_bet_size_pct_pot:   {_fmt(model_result['pred_open_bet_size_pct_pot'])}")
        print(f"  pred_bet_size_raw:       {_fmt(model_result['pred_open_bet_size_raw'])}")
        print(f"  selection_action_probs:  {model_result.get('selection_action_probs')}")
        return

    print(f"  raw p_f:                 {_fmt(model_result['p_f'])}")
    print(f"  raw p_c:                 {_fmt(model_result['p_c'])}")
    print(f"  raw p_r:                 {_fmt(model_result['p_r'])}")
    print(f"  selected_action:         {model_result['pred_action']}")
    print(f"  selection_mode:          {model_result['selection_mode']}")
    print(f"  temperature:             {_fmt(model_result['temperature'])}")
    print(f"  selection_action_probs:  {model_result.get('selection_action_probs')}")
    if model_result.get("pred_raise_multiple_vs_facing") is not None:
        print(f"  pred_raise_multiple:     {_fmt(model_result['pred_raise_multiple_vs_facing'])}")
        print(f"  pred_raise_to_raw:       {_fmt(model_result['pred_raise_to_raw'])}")


def _record_row(
    *,
    run_id: str,
    eval_index: int,
    spot,
    predictors: dict[str, object],
    user_distribution: dict[str, float],
    user_action: str,
    user_size: float | None,
    model_result: dict[str, object],
) -> dict[str, object]:
    previous_street_events = [e for e in spot.prior_actions if e.street != spot.street]
    current_street_prefix = [e for e in spot.prior_actions if e.street == spot.street]

    raw_probs = model_result.get("raw_action_probs") or {}
    selection_probs = model_result.get("selection_action_probs") or {}
    probability_abs_error_avg = _avg_probability_abs_error(user_distribution, raw_probs, spot.legal_actions)

    size_abs_error_raw = None
    if user_size is not None:
        if user_action == "b" and model_result.get("pred_open_bet_size_raw") is not None:
            size_abs_error_raw = abs(float(user_size) - float(model_result["pred_open_bet_size_raw"]))
        elif user_action == "r" and model_result.get("pred_raise_to_raw") is not None:
            size_abs_error_raw = abs(float(user_size) - float(model_result["pred_raise_to_raw"]))

    row: dict[str, object] = {
        "run_id": run_id,
        "eval_index": eval_index,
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
        "feature_version": predictors.get("feature_version"),
        "villain_type_feature": predictors.get("villain_type"),
        "current_aggressor": predictors.get("current_aggressor"),
        "vx_current_aggressor": predictors.get("vx_current_aggressor"),
        "hand_subgroup": predictors.get("hand_subgroup"),
        "hand_equity": predictors.get("hand_equity"),
        "hand_equity_bucket": predictors.get("hand_equity_bucket"),
        "previous_action_summary": predictors.get("previous_action_summary"),
        "opponent_perceived_strength": predictors.get("opponent_perceived_strength"),
        "opponent_perceived_strength_bucket": predictors.get("opponent_perceived_strength_bucket"),
        "scenario_id_feature": predictors.get("scenario_id"),
        "spr": predictors.get("spr"),
        "facing_size_raw": predictors.get("facing_size_raw"),
        "facing_size_pct_pot": predictors.get("facing_size_pct_pot"),
        "board_paired": predictors.get("board_paired"),
        "board_rainbow": predictors.get("board_rainbow"),
        "board_monotone": predictors.get("board_monotone"),
        "board_two_tone": predictors.get("board_two_tone"),
        "board_flush_completed": predictors.get("board_flush_completed"),
        "board_straight_completed": predictors.get("board_straight_completed"),
        "board_connected": predictors.get("board_connected"),
        "draw_missed": predictors.get("draw_missed"),
        "user_action": user_action,
        "user_size": user_size,
        "model_status": model_result.get("status"),
        "model_unavailable_reason": model_result.get("unavailable_reason"),
        "model_selected_action": model_result.get("pred_action"),
        "model_selection_mode": model_result.get("selection_mode"),
        "model_temperature": model_result.get("temperature"),
        "user_matches_model_selected_action": user_action == model_result.get("pred_action"),
        "probability_abs_error_avg": probability_abs_error_avg,
        "size_abs_error_raw": size_abs_error_raw,
        "model_pred_open_bet_size_pct_pot": model_result.get("pred_open_bet_size_pct_pot"),
        "model_pred_open_bet_size_raw": model_result.get("pred_open_bet_size_raw"),
        "model_pred_raise_multiple_vs_facing": model_result.get("pred_raise_multiple_vs_facing"),
        "model_pred_raise_to_raw": model_result.get("pred_raise_to_raw"),
    }

    for action in ["x", "b", "f", "c", "r"]:
        row[f"user_p_{action}"] = user_distribution.get(action)
        row[f"model_raw_p_{action}"] = raw_probs.get(action)
        row[f"model_selection_p_{action}"] = selection_probs.get(action)

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a fresh human-vs-v3-model evaluation quiz.")
    parser.add_argument("--count", type=int, default=50, help="Number of fresh spots to generate.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility.")
    parser.add_argument(
        "--reveal-after-each",
        action="store_true",
        help="Show the model output after each response. Default is hidden to avoid bias.",
    )
    parser.add_argument(
        "--include-unavailable-nodes",
        action="store_true",
        help="Include nodes even if the required v3 action artifacts are missing. Default is to quiz only supported nodes.",
    )
    parser.add_argument(
        "--no-temperature",
        action="store_true",
        help="Disable temperature during v3 action selection preview and use raw sampling instead.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be > 0")

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"model_eval_v3_{_utc_now_compact()}"
    output_csv = EVAL_RUNS_DIR / f"{run_id}.csv"

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    generator = CalibrationSpotGenerator(seed=args.seed)

    scenarios = list_scenarios()
    villain_profiles = list_villain_profiles()

    scenario_ids = [scenario.id for scenario in scenarios]
    villain_types = [profile.meta.display_name for profile in villain_profiles]
    streets = ["flop", "turn", "river"]

    available_nodes, missing_by_node = _available_nodes_v3()
    if args.include_unavailable_nodes:
        nodes = ["open_action", "facing_bet", "facing_raise"]
    else:
        nodes = list(available_nodes)

    if not nodes:
        details = "\n".join(f"  - {node}: {', '.join(missing)}" for node, missing in missing_by_node.items())
        raise SystemExit("No v3 quiz nodes are currently available. Missing artifacts:\n" + details)

    scenario_schedule = _build_balanced_schedule(scenario_ids, args.count, rng)
    villain_schedule = _build_balanced_schedule(villain_types, args.count, rng)
    street_schedule = _build_balanced_schedule(streets, args.count, rng)
    node_schedule = _build_balanced_schedule(nodes, args.count, rng)

    records: list[dict[str, object]] = []

    _print_header("Model Evaluation Quiz V3")
    print(f"Run ID:               {run_id}")
    print(f"Output CSV:           {output_csv}")
    print(f"Spot count:           {args.count}")
    print("This quiz does NOT write anything into calibration.db.")
    print("Enter q at the distribution prompt to stop early.")
    print(f"Use temperature:      {not args.no_temperature}")
    print(f"Nodes in schedule:    {nodes}")
    if missing_by_node:
        skipped = {node: missing for node, missing in missing_by_node.items() if node not in nodes}
        if skipped:
            print(f"Skipped nodes:        {skipped}")
    if args.reveal_after_each:
        print("Model outputs will be shown after each answer.")
    else:
        print("Model outputs are hidden during the quiz to avoid bias.")
    print()

    try:
        for i in range(args.count):
            spot = generator.generate_spot(
                villain_type=villain_schedule[i],
                scenario_id=scenario_schedule[i],
                street=street_schedule[i],
                node=node_schedule[i],
            )

            predictors = flatten_predictors_for_model(derive_predictors(spot))
            model_result = predict_for_spot_v3(
                spot,
                predictors,
                rng=np_rng,
                use_temperature=not args.no_temperature,
            )

            print("-" * 72)
            print(f"Spot #{i + 1} / {args.count}")
            print(format_spot_for_cli(spot))
            print("-" * 72)

            user_distribution = prompt_action_distribution(spot.legal_actions)
            if user_distribution is None:
                print("\nStopping early.")
                break

            user_action = max(spot.legal_actions, key=lambda action: user_distribution.get(action, 0.0))
            user_size = prompt_size_if_needed(user_action)

            record = _record_row(
                run_id=run_id,
                eval_index=i + 1,
                spot=spot,
                predictors=predictors,
                user_distribution=user_distribution,
                user_action=user_action,
                user_size=user_size,
                model_result=model_result,
            )
            records.append(record)

            print("Recorded.")
            print(f"  top_action:             {user_action}")
            print(f"  distribution:           {format_distribution_for_cli(user_distribution, spot.legal_actions)}")
            print(f"  size:                   {user_size}")
            if record["probability_abs_error_avg"] is not None:
                print(f"  avg_prob_abs_error:     {_fmt(record['probability_abs_error_avg'])}")
            if record["size_abs_error_raw"] is not None:
                print(f"  size_abs_error_raw:     {_fmt(record['size_abs_error_raw'])}")

            if args.reveal_after_each:
                _print_model_preview(spot, model_result)

            print()

    except KeyboardInterrupt:
        print("\nStopped early.")

    if not records:
        print("No responses were recorded. Nothing to save.")
        return

    fieldnames = list(records[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    _print_header("Run Saved")
    print(f"Rows saved:            {len(records)}")
    print(f"CSV path:              {output_csv}")
    print()

    print(f"Scenario coverage:     {dict(Counter(r['scenario_id'] for r in records))}")
    print(f"Villain coverage:      {dict(Counter(r['villain_type'] for r in records))}")
    print(f"Street coverage:       {dict(Counter(r['street'] for r in records))}")
    print(f"Node coverage:         {dict(Counter(r['node'] for r in records))}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
