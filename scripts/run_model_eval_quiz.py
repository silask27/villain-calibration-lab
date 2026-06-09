# File: scripts/run_model_eval_quiz.py
# Purpose: Run a fixed-size human-vs-model evaluation session on fresh generated
# spots without contaminating the training database.
#
# This script:
# - generates N fresh spots (default 50)
# - balances coverage across scenarios, villain types, streets, and nodes
# - prompts the user for an action distribution (+ size when the top action is aggressive)
# - records the model probability distribution for each spot
# - saves all results to a CSV in data/eval_runs/
#
# Important:
# - this does NOT save the rows into calibration.db
# - this is for evaluation / comparison only
#
# Default behavior:
# - hides model outputs until after the quiz so your answers stay unbiased
#
# Optional:
# - pass --reveal-after-each if you want to see model probabilities after each response
#
# Run with:
#   python3 scripts/run_model_eval_quiz.py
#   python3 scripts/run_model_eval_quiz.py --count 50
#   python3 scripts/run_model_eval_quiz.py --reveal-after-each
#   python3 scripts/run_model_eval_quiz.py --seed 42

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import pickle
import random
import sys
from typing import Any

# Ensure project root is importable when running:
#   python3 scripts/run_model_eval_quiz.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli, prompt_action_distribution, prompt_size_if_needed
from lab.ui import format_action_events_for_villain_ui, format_spot_for_cli

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "scripts/run_model_eval_quiz.py requires numpy and pandas."
    ) from exc


TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"
EVAL_RUNS_DIR = PROJECT_ROOT / "data" / "eval_runs"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model.pkl"

OPEN_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model.pkl"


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


def _load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def _safe_prob_for_label(classes: list[str], probs: np.ndarray, label: str) -> float:
    if label not in classes:
        return 0.0
    idx = classes.index(label)
    return float(probs[idx])


def _build_one_row_frame(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))

    row: dict[str, object] = {}
    for col in feature_columns:
        value = flat_predictors.get(col)

        if isinstance(value, bool):
            value = int(value)

        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = value

    return pd.DataFrame([row], columns=feature_columns)


def _predict_binary_probs(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> dict[str, float]:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    probs = np.asarray(model.predict_proba(frame), dtype=float).reshape(-1)
    classes = list(artifact["classes"])
    return {label: _safe_prob_for_label(classes, probs, label) for label in classes}


def _predict_regression_value(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> float:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)[0]
    return float(pred)


def _clip_open_bet_pct_pot(value: float) -> float:
    return float(np.clip(value, 0.25, 2.00))


def _clip_raise_multiple(value: float) -> float:
    return float(np.clip(value, 2.00, 7.00))


def _build_balanced_schedule(values: list[Any], count: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _predict_for_spot(spot, flat_predictors: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {
        "p_x": None,
        "p_b": None,
        "p_f": None,
        "p_c": None,
        "p_r": None,
        "p_continue": None,
        "p_raise_given_continue": None,
        "p_reraise_given_continue": None,
        "pred_action": None,
        "pred_action_confidence": None,
        "pred_open_bet_size_pct_pot": None,
        "pred_open_bet_size_raw": None,
        "pred_raise_multiple_vs_facing": None,
        "pred_raise_to_raw": None,
    }

    if spot.node == "open_action":
        artifact = _load_artifact(OPEN_ACTION_MODEL_FILE)
        if artifact is None:
            return result

        probs = _predict_binary_probs(flat_predictors, artifact)
        p_x = float(probs.get("x", 0.0))
        p_b = float(probs.get("b", 0.0))

        result["p_x"] = p_x
        result["p_b"] = p_b

        if p_b >= p_x:
            result["pred_action"] = "b"
            result["pred_action_confidence"] = p_b
        else:
            result["pred_action"] = "x"
            result["pred_action_confidence"] = p_x

        size_artifact = _load_artifact(OPEN_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_pct = _clip_open_bet_pct_pot(_predict_regression_value(flat_predictors, size_artifact))
            result["pred_open_bet_size_pct_pot"] = pred_pct
            result["pred_open_bet_size_raw"] = pred_pct * float(spot.pot_size)

        return result

    if spot.node == "facing_bet":
        stage1_artifact = _load_artifact(FACING_BET_FOLD_CONTINUE_MODEL_FILE)
        stage2_artifact = _load_artifact(FACING_BET_CALL_RAISE_MODEL_FILE)
        if stage1_artifact is None or stage2_artifact is None:
            return result

        stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))

        stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        result["p_f"] = p_f
        result["p_c"] = p_c
        result["p_r"] = p_r
        result["p_continue"] = p_continue
        result["p_raise_given_continue"] = p_r_given_continue

        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result["pred_action"] = labels[best_idx]
        result["pred_action_confidence"] = probs[best_idx]

        size_artifact = _load_artifact(RAISE_VS_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_mult = _clip_raise_multiple(_predict_regression_value(flat_predictors, size_artifact))
            result["pred_raise_multiple_vs_facing"] = pred_mult
            result["pred_raise_to_raw"] = pred_mult * float(spot.facing_action.amount or 0.0)

        return result

    if spot.node == "facing_raise":
        stage1_artifact = _load_artifact(FACING_RAISE_FOLD_CONTINUE_MODEL_FILE)
        stage2_artifact = _load_artifact(FACING_RAISE_CALL_RERAISE_MODEL_FILE)
        if stage1_artifact is None or stage2_artifact is None:
            return result

        stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))

        stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        result["p_f"] = p_f
        result["p_c"] = p_c
        result["p_r"] = p_r
        result["p_continue"] = p_continue
        result["p_reraise_given_continue"] = p_r_given_continue

        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result["pred_action"] = labels[best_idx]
        result["pred_action_confidence"] = probs[best_idx]

        return result

    return result


def _print_model_preview(spot, model_result: dict[str, object]) -> None:
    print("Model:")
    if spot.node == "open_action":
        print(f"  p_x:                     {_fmt(model_result['p_x'])}")
        print(f"  p_b:                     {_fmt(model_result['p_b'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
        print(f"  pred_confidence:         {_fmt(model_result['pred_action_confidence'])}")
        print(f"  pred_bet_size_pct_pot:   {_fmt(model_result['pred_open_bet_size_pct_pot'])}")
        print(f"  pred_bet_size_raw:       {_fmt(model_result['pred_open_bet_size_raw'])}")
        return

    if spot.node == "facing_bet":
        print(f"  p_f:                     {_fmt(model_result['p_f'])}")
        print(f"  p_c:                     {_fmt(model_result['p_c'])}")
        print(f"  p_r:                     {_fmt(model_result['p_r'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
        print(f"  pred_confidence:         {_fmt(model_result['pred_action_confidence'])}")
        print(f"  pred_raise_multiple:     {_fmt(model_result['pred_raise_multiple_vs_facing'])}")
        print(f"  pred_raise_to_raw:       {_fmt(model_result['pred_raise_to_raw'])}")
        return

    if spot.node == "facing_raise":
        print(f"  p_f:                     {_fmt(model_result['p_f'])}")
        print(f"  p_c:                     {_fmt(model_result['p_c'])}")
        print(f"  p_r:                     {_fmt(model_result['p_r'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
        print(f"  pred_confidence:         {_fmt(model_result['pred_action_confidence'])}")
        print("  reraise size model:      NOT TRAINED YET")


def _avg_probability_abs_error(user_distribution: dict[str, float], model_result: dict[str, object], legal_actions: list[str]) -> float | None:
    diffs: list[float] = []
    for action in legal_actions:
        model_key = f"p_{action}"
        model_prob = model_result.get(model_key)
        if model_prob is None:
            continue
        diffs.append(abs(float(user_distribution.get(action, 0.0)) - float(model_prob)))
    if not diffs:
        return None
    return float(sum(diffs) / len(diffs))



def _record_row(
    *,
    run_id: str,
    eval_index: int,
    spot,
    predictors,
    user_distribution: dict[str, float],
    user_action: str,
    user_size: float | None,
    model_result: dict[str, object],
) -> dict[str, object]:
    previous_street_events = [e for e in spot.prior_actions if e.street != spot.street]
    current_street_prefix = [e for e in spot.prior_actions if e.street == spot.street]
    probability_abs_error_avg = _avg_probability_abs_error(user_distribution, model_result, spot.legal_actions)
    size_error_raw = None
    if user_size is not None:
        if user_action == "b" and model_result.get("pred_open_bet_size_raw") is not None:
            size_error_raw = abs(float(user_size) - float(model_result["pred_open_bet_size_raw"]))
        elif user_action == "r" and model_result.get("pred_raise_to_raw") is not None:
            size_error_raw = abs(float(user_size) - float(model_result["pred_raise_to_raw"]))

    return {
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
        "feature_version": predictors.feature_version,
        "spr": predictors.spr,
        "facing_size_raw": predictors.facing_size_raw,
        "facing_size_pct_pot": predictors.facing_size_pct_pot,
        "hand_equity": predictors.hand_equity,
        "hand_subgroup": predictors.hand_subgroup,
        "previous_action_summary": predictors.previous_action_summary,
        "board_paired": predictors.board_state.paired,
        "board_rainbow": predictors.board_state.rainbow,
        "board_monotone": predictors.board_state.monotone,
        "board_two_tone": predictors.board_state.two_tone,
        "board_flush_completed": predictors.board_state.flush_completed,
        "board_straight_completed": predictors.board_state.straight_completed,
        "board_connected": predictors.board_state.connected,
        "vulnerability_score": predictors.vulnerability_score,
        "user_action": user_action,
        "user_size": user_size,
        "user_p_x": user_distribution.get("x"),
        "user_p_b": user_distribution.get("b"),
        "user_p_f": user_distribution.get("f"),
        "user_p_c": user_distribution.get("c"),
        "user_p_r": user_distribution.get("r"),
        "model_p_x": model_result["p_x"],
        "model_p_b": model_result["p_b"],
        "model_p_f": model_result["p_f"],
        "model_p_c": model_result["p_c"],
        "model_p_r": model_result["p_r"],
        "model_p_continue": model_result["p_continue"],
        "model_p_raise_given_continue": model_result["p_raise_given_continue"],
        "model_p_reraise_given_continue": model_result["p_reraise_given_continue"],
        "model_pred_action": model_result["pred_action"],
        "model_pred_action_confidence": model_result["pred_action_confidence"],
        "model_pred_open_bet_size_pct_pot": model_result["pred_open_bet_size_pct_pot"],
        "model_pred_open_bet_size_raw": model_result["pred_open_bet_size_raw"],
        "model_pred_raise_multiple_vs_facing": model_result["pred_raise_multiple_vs_facing"],
        "model_pred_raise_to_raw": model_result["pred_raise_to_raw"],
        "user_matches_model_top_action": user_action == model_result["pred_action"],
        "probability_abs_error_avg": probability_abs_error_avg,
        "size_abs_error_raw": size_error_raw,
    }



def main() -> None:
    parser = argparse.ArgumentParser(description="Run a fresh human-vs-model evaluation quiz.")
    parser.add_argument("--count", type=int, default=50, help="Number of fresh spots to generate.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility.")
    parser.add_argument(
        "--reveal-after-each",
        action="store_true",
        help="Show the model output after each response. Default is hidden to avoid bias.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be > 0")

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"model_eval_{_utc_now_compact()}"
    output_csv = EVAL_RUNS_DIR / f"{run_id}.csv"

    rng = random.Random(args.seed)
    generator = CalibrationSpotGenerator(seed=args.seed)

    scenarios = list_scenarios()
    villain_profiles = list_villain_profiles()

    scenario_ids = [scenario.id for scenario in scenarios]
    villain_types = [profile.meta.display_name for profile in villain_profiles]
    streets = ["flop", "turn", "river"]
    nodes = ["open_action", "facing_bet", "facing_raise"]

    scenario_schedule = _build_balanced_schedule(scenario_ids, args.count, rng)
    villain_schedule = _build_balanced_schedule(villain_types, args.count, rng)
    street_schedule = _build_balanced_schedule(streets, args.count, rng)
    node_schedule = _build_balanced_schedule(nodes, args.count, rng)

    records: list[dict[str, object]] = []

    _print_header("Model Evaluation Quiz")
    print(f"Run ID:               {run_id}")
    print(f"Output CSV:           {output_csv}")
    print(f"Spot count:           {args.count}")
    print("This quiz does NOT write anything into calibration.db.")
    print("Enter q at the distribution prompt to stop early.")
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

            predictors = derive_predictors(spot)
            flat_predictors = flatten_predictors_for_model(predictors)
            model_result = _predict_for_spot(spot, flat_predictors)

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

    scenario_counts: dict[str, int] = {}
    villain_counts: dict[str, int] = {}
    street_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}

    for row in records:
        scenario_counts[row["scenario_id"]] = scenario_counts.get(row["scenario_id"], 0) + 1
        villain_counts[row["villain_type"]] = villain_counts.get(row["villain_type"], 0) + 1
        street_counts[row["street"]] = street_counts.get(row["street"], 0) + 1
        node_counts[row["node"]] = node_counts.get(row["node"], 0) + 1

    print(f"Scenario coverage:     {scenario_counts}")
    print(f"Villain coverage:      {villain_counts}")
    print(f"Street coverage:       {street_counts}")
    print(f"Node coverage:         {node_counts}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()