from __future__ import annotations

import argparse
import csv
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
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli, prompt_action_distribution, prompt_size_if_needed
from lab.model_inference_v2 import predict_for_spot_v2
from lab.ui import scenario_id_for_villain_ui, format_action_events_for_villain_ui

try:
    import numpy as np
except ImportError as exc:
    raise ImportError("scripts/run_model_eval_quiz_v2.py requires numpy.") from exc

EVAL_RUNS_DIR = PROJECT_ROOT / "data" / "eval_runs"


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _build_balanced_schedule(values: list[Any], count: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _spot_action_facing_text(spot) -> str:
    current = [event for event in spot.prior_actions if event.street == spot.street]
    prefix_text = format_action_events_for_villain_ui(current)
    if spot.node == "open_action":
        return "we are first to act" if spot.open_action_type == "first_to_act" else "they check"
    if spot.facing_action.kind == "bet":
        return f"{prefix_text} | facing bet {spot.facing_action.amount}" if prefix_text else f"facing bet {spot.facing_action.amount}"
    if spot.facing_action.kind == "raise":
        return f"{prefix_text} | facing raise {spot.facing_action.amount}" if prefix_text else f"facing raise {spot.facing_action.amount}"
    return "NA"


def _format_spot(spot) -> str:
    prior_by_street = []
    for street_name in ["flop", "turn", "river"]:
        if street_name == str(spot.street):
            continue
        events = [e for e in spot.prior_actions if e.street == street_name]
        if events:
            prior_by_street.append(f"{street_name.title()}: {format_action_events_for_villain_ui(events)}")
    prev = " | ".join(prior_by_street) if prior_by_street else "NA"
    action_names = {'x': 'check', 'b': 'bet', 'f': 'fold', 'c': 'call', 'r': 'raise'}
    allowed = ' / '.join(f"{a}({action_names[a]})" for a in spot.legal_actions)
    return (
        f"Scenario: {scenario_id_for_villain_ui(spot.scenario_id)}\n"
        f"Villain type: {spot.villain_type}\n"
        f"Street: {spot.street}\n"
        f"Node: {spot.node}\n"
        f"Pot size: {spot.pot_size}\n"
        f"Effective stack size: {spot.effective_stack_size}\n"
        f"Board: {' '.join(spot.board)}\n"
        f"Our hand: {' '.join(spot.villain_hand)}\n"
        f"Previous action: {prev}\n"
        f"Action facing: {_spot_action_facing_text(spot)}\n"
        f"Allowed responses: {allowed}"
    )


def _avg_prob_abs_error(user_dist: dict[str, float], pred_dist: dict[str, float], legal_actions: list[str]) -> float:
    return float(np.mean([abs(float(user_dist.get(a, 0.0)) - float(pred_dist.get(a, 0.0))) for a in legal_actions]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a human-vs-V2-model evaluation quiz on fresh generated spots.")
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    generator = CalibrationSpotGenerator(seed=args.seed)

    scenario_schedule = _build_balanced_schedule([scenario.id for scenario in list_scenarios()], args.count, rng)
    villain_schedule = _build_balanced_schedule([p.meta.display_name for p in list_villain_profiles()], args.count, rng)
    street_schedule = _build_balanced_schedule(["flop", "turn", "river"], args.count, rng)
    node_schedule = _build_balanced_schedule(["open_action", "facing_bet", "facing_raise"], args.count, rng)

    run_id = f"model_eval_v2_{_utc_now_compact()}"
    output_csv = EVAL_RUNS_DIR / f"{run_id}.csv"
    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    _print_header("Model Evaluation Quiz V2")
    print(f"Run ID:               {run_id}")
    print(f"Output CSV:           {output_csv}")
    print(f"Spot count:           {args.count}")
    print("This quiz does NOT write anything into calibration.db.")
    print("Enter q at the distribution prompt to stop early.")
    print("Model outputs are hidden during the quiz to avoid bias.\n")

    rows_out: list[dict[str, object]] = []

    for idx in range(args.count):
        spot = generator.generate_spot(
            scenario_id=scenario_schedule[idx],
            villain_type=villain_schedule[idx],
            street=street_schedule[idx],
            node=node_schedule[idx],
        )
        predictors_v4 = build_v4_feature_dict(derive_predictors_v3(spot), node=spot.node)
        model_result = predict_for_spot_v2(spot, predictors_v4)

        print("-" * 72)
        print(f"Spot #{idx + 1} / {args.count}")
        print(_format_spot(spot))
        print("-" * 72)

        user_dist = prompt_action_distribution(spot.legal_actions)
        if user_dist is None:
            break
        top_action = max(spot.legal_actions, key=lambda a: user_dist.get(a, 0.0))
        size = prompt_size_if_needed(top_action)

        pred_dist = {
            a: float(model_result.get(f"p_{a}") or 0.0)
            for a in spot.legal_actions
        }
        avg_error = _avg_prob_abs_error(user_dist, pred_dist, list(spot.legal_actions))

        size_abs_error_raw = None
        if top_action == "b" and model_result.get("pred_open_bet_size_raw") is not None and size is not None:
            size_abs_error_raw = abs(float(size) - float(model_result["pred_open_bet_size_raw"]))
        if top_action == "r" and model_result.get("pred_raise_to_raw") is not None and size is not None:
            size_abs_error_raw = abs(float(size) - float(model_result["pred_raise_to_raw"]))

        print("Recorded.")
        print(f"  top_action:             {top_action}")
        print(f"  distribution:           {format_distribution_for_cli(user_dist, list(spot.legal_actions))}")
        print(f"  size:                   {size}")
        print(f"  avg_prob_abs_error:     {avg_error:.4f}")
        if size_abs_error_raw is not None:
            print(f"  size_abs_error_raw:     {size_abs_error_raw:.4f}")
        print()

        row = {
            "spot_id": spot.spot_id,
            "scenario_id": spot.scenario_id,
            "villain_type": spot.villain_type,
            "street": spot.street,
            "node": spot.node,
            "top_action": top_action,
            "size": size,
            "avg_prob_abs_error": avg_error,
            "size_abs_error_raw": size_abs_error_raw,
        }
        for a in ["x", "b", "f", "c", "r"]:
            row[f"user_p_{a}"] = user_dist.get(a)
            row[f"model_p_{a}"] = pred_dist.get(a)
        rows_out.append(row)

    if rows_out:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

    _print_header("Run Saved")
    print(f"Rows saved:            {len(rows_out)}")
    print(f"CSV path:              {output_csv}")
    if rows_out:
        print()
        from collections import Counter
        print(f"Scenario coverage:     {dict(Counter(r['scenario_id'] for r in rows_out))}")
        print(f"Villain coverage:      {dict(Counter(r['villain_type'] for r in rows_out))}")
        print(f"Street coverage:       {dict(Counter(r['street'] for r in rows_out))}")
        print(f"Node coverage:         {dict(Counter(r['node'] for r in rows_out))}")
    print("\nDone.")


if __name__ == "__main__":
    main()
