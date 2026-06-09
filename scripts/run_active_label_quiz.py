# File: scripts/run_active_label_quiz.py
# Purpose: High-value data collection for the villain calibration lab.
#
# This script improves labeling efficiency by:
# - generating a large candidate pool of fresh spots
# - scoring each spot by model uncertainty
# - preferring close probability distributions (e.g. 52/48, 60/40, 40/35/25)
# - adding coverage bonuses for underrepresented villain/node and facing-size buckets
# - selecting a diverse top-N set for manual labeling
# - autosaving each labeled row directly into calibration.db
# - writing a sidecar CSV with user answers + model distributions
#
# This is meant for TRAINING DATA COLLECTION, unlike run_model_eval_quiz.py.
#
# Run examples:
#   python3 scripts/run_active_label_quiz.py
#   python3 scripts/run_active_label_quiz.py --count 25 --pool-size 800
#   python3 scripts/run_active_label_quiz.py --count 50 --pool-size 1500 --seed 42
#   python3 scripts/run_active_label_quiz.py --reveal-after-each
#
# Notes:
# - spots are autosaved after each answer
# - entering q at the distribution prompt stops early
# - by default the model output is hidden until after the answer to avoid bias

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from math import log, sqrt
from pathlib import Path
import pickle
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli, prompt_action_distribution, prompt_size_if_needed
from lab.repository import CalibrationRepository
from lab.schemas import new_action_label_from_distribution
from lab.trainer import load_training_rows
from lab.ui import format_spot_for_cli

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "scripts/run_active_label_quiz.py requires numpy and pandas."
    ) from exc


TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"
ACTIVE_RUNS_DIR = PROJECT_ROOT / "data" / "active_learning_runs"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model.pkl"

OPEN_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model.pkl"

VALID_ACTIONS: set[str] = {"x", "b", "f", "c", "r"}
QUIT_ACTIONS: set[str] = {"q", "quit"}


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


def _size_bucket_from_pct_pot(node: str, facing_size_pct_pot: float) -> str:
    if node not in {"facing_bet", "facing_raise"}:
        return "na"
    if facing_size_pct_pot < 0.50:
        return "small"
    if facing_size_pct_pot <= 1.00:
        return "medium"
    return "big"


def _normalized_entropy(probs: list[float]) -> float:
    probs = [max(0.0, float(p)) for p in probs]
    total = sum(probs)
    if total <= 0:
        return 0.0
    norm = [p / total for p in probs if p > 0]
    if len(norm) <= 1:
        return 0.0
    ent = -sum(p * log(p) for p in norm)
    max_ent = log(len(probs))
    return float(ent / max_ent) if max_ent > 0 else 0.0


def _top_two_gap(probs: list[float]) -> float:
    ordered = sorted([float(p) for p in probs], reverse=True)
    if len(ordered) < 2:
        return 1.0
    return float(ordered[0] - ordered[1])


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
        "action_labels": [],
        "action_probs": [],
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
        result["action_labels"] = ["x", "b"]
        result["action_probs"] = [p_x, p_b]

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
        result["action_labels"] = ["f", "c", "r"]
        result["action_probs"] = [p_f, p_c, p_r]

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
        result["action_labels"] = ["f", "c", "r"]
        result["action_probs"] = [p_f, p_c, p_r]

        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result["pred_action"] = labels[best_idx]
        result["pred_action_confidence"] = probs[best_idx]

        return result

    return result


def _existing_coverage_stats(db: CalibrationDB) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    """
    Returns:
      villain_node_counts[(villain_type, node)]
      size_bucket_counts[(node, size_bucket)]
    """
    rows = load_training_rows(db=db)

    villain_node_counts: dict[tuple[str, str], int] = {}
    size_bucket_counts: dict[tuple[str, str], int] = {}

    for row in rows:
        villain_type = str(row.features["villain_type"])
        node = str(row.node)
        villain_node_counts[(villain_type, node)] = villain_node_counts.get((villain_type, node), 0) + 1

        size_bucket = _size_bucket_from_pct_pot(
            node=node,
            facing_size_pct_pot=float(row.features["facing_size_pct_pot"]),
        )
        size_bucket_counts[(node, size_bucket)] = size_bucket_counts.get((node, size_bucket), 0) + 1

    return villain_node_counts, size_bucket_counts


def _candidate_score(
    *,
    spot,
    predictors,
    model_result: dict[str, object],
    villain_node_counts: dict[tuple[str, str], int],
    size_bucket_counts: dict[tuple[str, str], int],
) -> dict[str, object]:
    probs = list(model_result["action_probs"])
    labels = list(model_result["action_labels"])

    entropy = _normalized_entropy(probs)
    gap = _top_two_gap(probs)
    closeness = 1.0 - gap

    villain_node_count = villain_node_counts.get((spot.villain_type, spot.node), 0)
    villain_node_bonus = 1.0 / sqrt(villain_node_count + 1.0)

    size_bucket = _size_bucket_from_pct_pot(
        node=spot.node,
        facing_size_pct_pot=float(predictors.facing_size_pct_pot),
    )
    size_bucket_count = size_bucket_counts.get((spot.node, size_bucket), 0)
    size_bucket_bonus = 1.0 / sqrt(size_bucket_count + 1.0)

    # Slightly boost the harder / more valuable nodes for collection.
    node_bonus = {
        "open_action": 0.00,
        "facing_bet": 0.04,
        "facing_raise": 0.06,
    }.get(spot.node, 0.0)

    # Final score:
    # - mostly driven by uncertainty
    # - secondarily by sparse villain/node coverage
    # - then by sparse facing-size-bucket coverage
    total_score = (
        0.60 * entropy
        + 0.40 * closeness
        + 0.08 * villain_node_bonus
        + 0.05 * size_bucket_bonus
        + node_bonus
    )

    ordered = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
    top_label, top_prob = ordered[0]
    second_label, second_prob = ordered[1] if len(ordered) > 1 else ("NA", 0.0)

    return {
        "uncertainty_entropy": entropy,
        "uncertainty_top_gap": gap,
        "uncertainty_closeness": closeness,
        "villain_node_bonus": villain_node_bonus,
        "size_bucket_bonus": size_bucket_bonus,
        "size_bucket": size_bucket,
        "candidate_score": float(total_score),
        "top_label": top_label,
        "top_prob": float(top_prob),
        "second_label": second_label,
        "second_prob": float(second_prob),
    }


def _select_diverse_top_candidates(
    candidates: list[dict[str, object]],
    *,
    count: int,
) -> list[dict[str, object]]:
    """
    Greedy selection:
    - sort by score descending
    - penalize repeats of villain / scenario / node / street / size bucket
    """
    ordered = sorted(candidates, key=lambda c: float(c["candidate_score"]), reverse=True)

    selected: list[dict[str, object]] = []
    villain_counts: dict[str, int] = {}
    scenario_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    street_counts: dict[str, int] = {}
    size_bucket_counts: dict[str, int] = {}

    while ordered and len(selected) < count:
        best_idx = None
        best_value = None

        for idx, cand in enumerate(ordered):
            spot = cand["spot"]
            bucket = str(cand["size_bucket"])

            adjusted = float(cand["candidate_score"])
            adjusted -= 0.07 * villain_counts.get(str(spot.villain_type), 0)
            adjusted -= 0.05 * scenario_counts.get(str(spot.scenario_id), 0)
            adjusted -= 0.06 * node_counts.get(str(spot.node), 0)
            adjusted -= 0.04 * street_counts.get(str(spot.street), 0)
            adjusted -= 0.03 * size_bucket_counts.get(bucket, 0)

            if best_value is None or adjusted > best_value:
                best_idx = idx
                best_value = adjusted

        chosen = ordered.pop(best_idx)  # type: ignore[arg-type]
        selected.append(chosen)

        spot = chosen["spot"]
        bucket = str(chosen["size_bucket"])

        villain_counts[str(spot.villain_type)] = villain_counts.get(str(spot.villain_type), 0) + 1
        scenario_counts[str(spot.scenario_id)] = scenario_counts.get(str(spot.scenario_id), 0) + 1
        node_counts[str(spot.node)] = node_counts.get(str(spot.node), 0) + 1
        street_counts[str(spot.street)] = street_counts.get(str(spot.street), 0) + 1
        size_bucket_counts[bucket] = size_bucket_counts.get(bucket, 0) + 1

    return selected


def _print_model_preview(spot, model_result: dict[str, object], candidate_meta: dict[str, object]) -> None:
    print("Model:")
    print(f"  candidate_score:         {_fmt(candidate_meta['candidate_score'])}")
    print(f"  entropy:                 {_fmt(candidate_meta['uncertainty_entropy'])}")
    print(f"  top_gap:                 {_fmt(candidate_meta['uncertainty_top_gap'])}")
    print(f"  top_two:                 {candidate_meta['top_label']} {_fmt(candidate_meta['top_prob'])} | {candidate_meta['second_label']} {_fmt(candidate_meta['second_prob'])}")

    if spot.node == "open_action":
        print(f"  p_x:                     {_fmt(model_result['p_x'])}")
        print(f"  p_b:                     {_fmt(model_result['p_b'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
        print(f"  pred_bet_size_pct_pot:   {_fmt(model_result['pred_open_bet_size_pct_pot'])}")
        print(f"  pred_bet_size_raw:       {_fmt(model_result['pred_open_bet_size_raw'])}")
        return

    if spot.node == "facing_bet":
        print(f"  p_f:                     {_fmt(model_result['p_f'])}")
        print(f"  p_c:                     {_fmt(model_result['p_c'])}")
        print(f"  p_r:                     {_fmt(model_result['p_r'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
        print(f"  pred_raise_multiple:     {_fmt(model_result['pred_raise_multiple_vs_facing'])}")
        print(f"  pred_raise_to_raw:       {_fmt(model_result['pred_raise_to_raw'])}")
        return

    if spot.node == "facing_raise":
        print(f"  p_f:                     {_fmt(model_result['p_f'])}")
        print(f"  p_c:                     {_fmt(model_result['p_c'])}")
        print(f"  p_r:                     {_fmt(model_result['p_r'])}")
        print(f"  pred_action:             {model_result['pred_action']}")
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



def _csv_row(
    *,
    run_id: str,
    quiz_index: int,
    spot,
    predictors,
    model_result: dict[str, object],
    candidate_meta: dict[str, object],
    user_distribution: dict[str, float],
    user_action: str,
    user_size: float | None,
) -> dict[str, object]:
    probability_abs_error_avg = _avg_probability_abs_error(user_distribution, model_result, spot.legal_actions)
    size_error_raw = None
    if user_size is not None:
        if user_action == "b" and model_result.get("pred_open_bet_size_raw") is not None:
            size_error_raw = abs(float(user_size) - float(model_result["pred_open_bet_size_raw"]))
        elif user_action == "r" and model_result.get("pred_raise_to_raw") is not None:
            size_error_raw = abs(float(user_size) - float(model_result["pred_raise_to_raw"]))

    return {
        "run_id": run_id,
        "quiz_index": quiz_index,
        "spot_id": spot.spot_id,
        "scenario_id": spot.scenario_id,
        "scenario_name": spot.scenario_name,
        "villain_type": spot.villain_type,
        "street": spot.street,
        "node": spot.node,
        "open_action_type": spot.open_action_type,
        "pot_size": spot.pot_size,
        "effective_stack_size": spot.effective_stack_size,
        "board": " ".join(spot.board),
        "villain_hand": " ".join(spot.villain_hand),
        "feature_version": predictors.feature_version,
        "spr": predictors.spr,
        "facing_size_raw": predictors.facing_size_raw,
        "facing_size_pct_pot": predictors.facing_size_pct_pot,
        "hand_equity": predictors.hand_equity,
        "hand_subgroup": predictors.hand_subgroup,
        "previous_action_summary": predictors.previous_action_summary,
        "vulnerability_score": predictors.vulnerability_score,
        "size_bucket": candidate_meta["size_bucket"],
        "candidate_score": candidate_meta["candidate_score"],
        "uncertainty_entropy": candidate_meta["uncertainty_entropy"],
        "uncertainty_top_gap": candidate_meta["uncertainty_top_gap"],
        "uncertainty_closeness": candidate_meta["uncertainty_closeness"],
        "top_label": candidate_meta["top_label"],
        "top_prob": candidate_meta["top_prob"],
        "second_label": candidate_meta["second_label"],
        "second_prob": candidate_meta["second_prob"],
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
    parser = argparse.ArgumentParser(description="Run an uncertainty-driven training data collection quiz.")
    parser.add_argument("--count", type=int, default=25, help="How many spots to label in this run.")
    parser.add_argument("--pool-size", type=int, default=800, help="How many candidates to generate before selecting the top uncertain subset.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    parser.add_argument(
        "--reveal-after-each",
        action="store_true",
        help="Show the model output after each answer. Default is hidden to avoid bias.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be > 0")
    if args.pool_size < args.count:
        raise SystemExit("--pool-size must be >= --count")

    db = CalibrationDB()
    repo = CalibrationRepository(db=db)
    ACTIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"active_label_{_utc_now_compact()}"
    output_csv = ACTIVE_RUNS_DIR / f"{run_id}.csv"

    rng = random.Random(args.seed)
    generator = CalibrationSpotGenerator(seed=args.seed)

    scenarios = list_scenarios()
    villain_profiles = list_villain_profiles()

    scenario_ids = [scenario.id for scenario in scenarios]
    villain_types = [profile.meta.display_name for profile in villain_profiles]
    streets = ["flop", "turn", "river"]
    nodes = ["open_action", "facing_bet", "facing_raise"]

    villain_node_counts, size_bucket_counts = _existing_coverage_stats(db)

    _print_header("Building Candidate Pool")
    print(f"Run ID:               {run_id}")
    print(f"Output CSV:           {output_csv}")
    print(f"Target labels:        {args.count}")
    print(f"Candidate pool size:  {args.pool_size}")
    print("This run WILL save each labeled row into calibration.db.")
    print()

    scenario_schedule = _build_balanced_schedule(scenario_ids, args.pool_size, rng)
    villain_schedule = _build_balanced_schedule(villain_types, args.pool_size, rng)
    street_schedule = _build_balanced_schedule(streets, args.pool_size, rng)
    node_schedule = _build_balanced_schedule(nodes, args.pool_size, rng)

    candidates: list[dict[str, object]] = []

    for i in range(args.pool_size):
        spot = generator.generate_spot(
            villain_type=villain_schedule[i],
            scenario_id=scenario_schedule[i],
            street=street_schedule[i],
            node=node_schedule[i],
        )
        predictors = derive_predictors(spot)
        flat_predictors = flatten_predictors_for_model(predictors)
        model_result = _predict_for_spot(spot, flat_predictors)

        if not model_result["action_probs"]:
            continue

        meta = _candidate_score(
            spot=spot,
            predictors=predictors,
            model_result=model_result,
            villain_node_counts=villain_node_counts,
            size_bucket_counts=size_bucket_counts,
        )

        candidates.append(
            {
                "spot": spot,
                "predictors": predictors,
                "model_result": model_result,
                **meta,
            }
        )

    selected = _select_diverse_top_candidates(candidates, count=args.count)

    if not selected:
        print("No candidates were selected.")
        return

    avg_gap = float(np.mean([cand["uncertainty_top_gap"] for cand in selected]))
    avg_entropy = float(np.mean([cand["uncertainty_entropy"] for cand in selected]))

    _print_header("Selected Quiz Set")
    print(f"Selected spots:       {len(selected)}")
    print(f"Avg top-gap:          {_fmt(avg_gap)}")
    print(f"Avg entropy:          {_fmt(avg_entropy)}")
    print("Lower top-gap means closer distributions.")
    if args.reveal_after_each:
        print("Model outputs will be shown after each answer.")
    else:
        print("Model outputs are hidden during labeling to avoid bias.")
    print("Enter q at the distribution prompt to stop early.")
    print()

    wrote_header = False
    saved_rows = 0

    try:
        for idx, cand in enumerate(selected, start=1):
            spot = cand["spot"]
            predictors = cand["predictors"]
            model_result = cand["model_result"]

            print("-" * 72)
            print(f"Spot #{idx} / {len(selected)}")
            print(f"score={_fmt(cand['candidate_score'])} | top_gap={_fmt(cand['uncertainty_top_gap'])} | top_two={cand['top_label']} {_fmt(cand['top_prob'])} vs {cand['second_label']} {_fmt(cand['second_prob'])}")
            print(format_spot_for_cli(spot))
            print("-" * 72)

            user_distribution = prompt_action_distribution(spot.legal_actions)
            if user_distribution is None:
                print("\nStopping early.")
                break

            user_action = max(spot.legal_actions, key=lambda action: user_distribution.get(action, 0.0))
            user_size = prompt_size_if_needed(user_action)

            # Autosave immediately into training DB
            repo.save_spot(spot)
            repo.save_predictors(spot.spot_id, predictors)
            label = new_action_label_from_distribution(
                spot_id=spot.spot_id,
                legal_actions=spot.legal_actions,
                action_distribution=user_distribution,
                size=user_size,
                note="active_learning_quiz",
            )
            repo.save_label(label)

            # Append sidecar CSV immediately
            row = _csv_row(
                run_id=run_id,
                quiz_index=idx,
                spot=spot,
                predictors=predictors,
                model_result=model_result,
                candidate_meta=cand,
                user_distribution=user_distribution,
                user_action=user_action,
                user_size=user_size,
            )

            with output_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not wrote_header:
                    writer.writeheader()
                    wrote_header = True
                writer.writerow(row)

            saved_rows += 1

            print("Saved.")
            print(f"  top_action:             {user_action}")
            print(f"  distribution:           {format_distribution_for_cli(user_distribution, spot.legal_actions)}")
            print(f"  size:                   {user_size}")
            if row["probability_abs_error_avg"] is not None:
                print(f"  avg_prob_abs_error:     {_fmt(row['probability_abs_error_avg'])}")
            if row["size_abs_error_raw"] is not None:
                print(f"  size_abs_error_raw:     {_fmt(row['size_abs_error_raw'])}")

            if args.reveal_after_each:
                _print_model_preview(spot, model_result, cand)

            print()

    except KeyboardInterrupt:
        print("\nStopped early.")

    _print_header("Run Saved")
    print(f"Rows saved:            {saved_rows}")
    print(f"CSV path:              {output_csv}")
    print("These labeled spots are already saved into calibration.db.")
    print()
    print("Done.")


if __name__ == "__main__":
    main()