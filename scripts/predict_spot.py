# File: scripts/predict_spot.py
# Purpose: Run the current trained models on one poker spot for manual sanity testing.
#
# This script can:
# - load the most recent stored spot
# - load a specific stored spot by spot_id
# - generate a fresh random spot
#
# It then:
# - prints the human-readable spot
# - prints the derived predictors
# - prints the model probabilities
# - prints the top predicted action
# - prints predicted size when an applicable size model exists
# - prints any saved human label for comparison
#
# Run examples:
#   python3 scripts/predict_spot.py
#   python3 scripts/predict_spot.py --spot-id <spot_id>
#   python3 scripts/predict_spot.py --generate
#   python3 scripts/predict_spot.py --generate --villain-type Steve --street flop --node facing_bet
#   python3 scripts/predict_spot.py --generate --scenario-id srp_ip_btn_vs_bb
#
# Notes:
# - open_action size model predicts bet size as % of pot
# - facing_bet size model predicts raise-to as a multiple of the faced bet
# - facing_raise reraise size model is not trained yet, so no size is shown there

from __future__ import annotations

from pathlib import Path
import argparse
import pickle
import sys

# Ensure project root is importable when running:
#   python3 scripts/predict_spot.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli
from lab.repository import CalibrationRepository
from lab.ui import format_spot_for_cli

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "scripts/predict_spot.py requires pandas and numpy."
    ) from exc


TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model.pkl"

OPEN_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model.pkl"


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


def _load_latest_spot(repo: CalibrationRepository, db: CalibrationDB):
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT spot_id
            FROM spots
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()

    if row is None:
        raise SystemExit("No spots found in the database.")

    spot_id = str(row["spot_id"])
    spot = repo.get_spot(spot_id)
    if spot is None:
        raise SystemExit(f"Most recent spot_id {spot_id} could not be loaded.")
    return spot


def _load_spot_by_id(repo: CalibrationRepository, spot_id: str):
    spot = repo.get_spot(spot_id)
    if spot is None:
        raise SystemExit(f"Unknown spot_id: {spot_id}")
    return spot


def _print_predictors(predictors) -> None:
    print("Predictors:")
    print(f"  feature_version:         {predictors.feature_version}")
    print(f"  villain_type:            {predictors.villain_type}")
    print(f"  scenario_id:             {predictors.scenario_id}")
    print(f"  street:                  {predictors.street}")
    print(f"  node:                    {predictors.node}")
    print(f"  open_action_type:        {predictors.open_action_type}")
    print(f"  villain_is_ip:           {predictors.villain_is_ip}")
    print(f"  pot_size:                {predictors.pot_size}")
    print(f"  effective_stack_size:    {predictors.effective_stack_size}")
    print(f"  spr:                     {_fmt(predictors.spr)}")
    print(f"  facing_size_raw:         {_fmt(predictors.facing_size_raw)}")
    print(f"  facing_size_pct_pot:     {_fmt(predictors.facing_size_pct_pot)}")
    print(f"  hand_equity:             {_fmt(predictors.hand_equity)}")
    print(f"  hand_subgroup:           {predictors.hand_subgroup}")
    print(f"  previous_action_summary: {predictors.previous_action_summary}")
    print(f"  vulnerability_score:     {_fmt(predictors.vulnerability_score)}")
    print("  board_state:")
    print(f"    paired:                {predictors.board_state.paired}")
    print(f"    rainbow:               {predictors.board_state.rainbow}")
    print(f"    monotone:              {predictors.board_state.monotone}")
    print(f"    two_tone:              {predictors.board_state.two_tone}")
    print(f"    flush_completed:       {predictors.board_state.flush_completed}")
    print(f"    straight_completed:    {predictors.board_state.straight_completed}")
    print(f"    connected:             {predictors.board_state.connected}")


def _print_saved_label(label, spot=None) -> None:
    if label is None:
        print("Saved label:              NONE")
        return

    print("Saved label:")
    print(f"  action:                  {label.action}")
    if spot is not None:
        print(f"  distribution:            {format_distribution_for_cli(label.action_distribution, spot.legal_actions)}")
    print(f"  labeling_mode:           {label.labeling_mode}")
    print(f"  size:                    {label.size}")
    print(f"  note:                    {label.note}")


def _print_open_action_prediction(flat_predictors: dict[str, object], spot) -> None:
    artifact = _load_artifact(OPEN_ACTION_MODEL_FILE)
    if artifact is None:
        print("open_action_model:       NOT FOUND")
        return

    probs = _predict_binary_probs(flat_predictors, artifact)
    p_x = float(probs.get("x", 0.0))
    p_b = float(probs.get("b", 0.0))
    pred_action = "b" if p_b >= p_x else "x"
    pred_conf = max(p_x, p_b)

    print("Action model:")
    print(f"  p_x:                     {_fmt(p_x)}")
    print(f"  p_b:                     {_fmt(p_b)}")
    print(f"  pred_action:             {pred_action}")
    print(f"  pred_confidence:         {_fmt(pred_conf)}")

    size_artifact = _load_artifact(OPEN_BET_SIZE_MODEL_FILE)
    if size_artifact is None:
        print("Size model:")
        print("  open_bet_size_model:    NOT FOUND")
        return

    pred_bet_pct_pot = _clip_open_bet_pct_pot(_predict_regression_value(flat_predictors, size_artifact))
    pred_bet_raw = pred_bet_pct_pot * float(spot.pot_size)

    print("Size model:")
    print(f"  pred_bet_size_pct_pot:   {_fmt(pred_bet_pct_pot)}")
    print(f"  pred_bet_size_raw:       {_fmt(pred_bet_raw)}")


def _print_facing_bet_prediction(flat_predictors: dict[str, object], spot) -> None:
    stage1_artifact = _load_artifact(FACING_BET_FOLD_CONTINUE_MODEL_FILE)
    stage2_artifact = _load_artifact(FACING_BET_CALL_RAISE_MODEL_FILE)

    if stage1_artifact is None or stage2_artifact is None:
        print("Action model:             MISSING one or more facing_bet artifacts")
        return

    stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
    p_f = float(stage1_probs.get("f", 0.0))
    p_continue = float(stage1_probs.get("continue", 0.0))

    stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
    p_c_given_continue = float(stage2_probs.get("c", 0.0))
    p_r_given_continue = float(stage2_probs.get("r", 0.0))

    p_c = p_continue * p_c_given_continue
    p_r = p_continue * p_r_given_continue

    labels = ["f", "c", "r"]
    probs = [p_f, p_c, p_r]
    best_idx = int(np.argmax(np.array(probs, dtype=float)))

    print("Action model:")
    print(f"  p_fold:                  {_fmt(p_f)}")
    print(f"  p_continue:              {_fmt(p_continue)}")
    print(f"  p_raise_given_continue:  {_fmt(p_r_given_continue)}")
    print(f"  p_f:                     {_fmt(p_f)}")
    print(f"  p_c:                     {_fmt(p_c)}")
    print(f"  p_r:                     {_fmt(p_r)}")
    print(f"  pred_action:             {labels[best_idx]}")
    print(f"  pred_confidence:         {_fmt(probs[best_idx])}")

    size_artifact = _load_artifact(RAISE_VS_BET_SIZE_MODEL_FILE)
    if size_artifact is None:
        print("Size model:")
        print("  raise_vs_bet_size_model: NOT FOUND")
        return

    pred_raise_mult = _clip_raise_multiple(_predict_regression_value(flat_predictors, size_artifact))
    pred_raise_to_raw = pred_raise_mult * float(spot.facing_action.amount or 0.0)

    print("Size model:")
    print(f"  pred_raise_multiple:     {_fmt(pred_raise_mult)}")
    print(f"  pred_raise_to_raw:       {_fmt(pred_raise_to_raw)}")


def _print_facing_raise_prediction(flat_predictors: dict[str, object]) -> None:
    stage1_artifact = _load_artifact(FACING_RAISE_FOLD_CONTINUE_MODEL_FILE)
    stage2_artifact = _load_artifact(FACING_RAISE_CALL_RERAISE_MODEL_FILE)

    if stage1_artifact is None or stage2_artifact is None:
        print("Action model:             MISSING one or more facing_raise artifacts")
        return

    stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
    p_f = float(stage1_probs.get("f", 0.0))
    p_continue = float(stage1_probs.get("continue", 0.0))

    stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
    p_c_given_continue = float(stage2_probs.get("c", 0.0))
    p_r_given_continue = float(stage2_probs.get("r", 0.0))

    p_c = p_continue * p_c_given_continue
    p_r = p_continue * p_r_given_continue

    labels = ["f", "c", "r"]
    probs = [p_f, p_c, p_r]
    best_idx = int(np.argmax(np.array(probs, dtype=float)))

    print("Action model:")
    print(f"  p_fold:                  {_fmt(p_f)}")
    print(f"  p_continue:              {_fmt(p_continue)}")
    print(f"  p_reraise_given_continue:{_fmt(p_r_given_continue)}")
    print(f"  p_f:                     {_fmt(p_f)}")
    print(f"  p_c:                     {_fmt(p_c)}")
    print(f"  p_r:                     {_fmt(p_r)}")
    print(f"  pred_action:             {labels[best_idx]}")
    print(f"  pred_confidence:         {_fmt(probs[best_idx])}")

    print("Size model:")
    print("  reraise size model:      NOT TRAINED YET")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one villain decision spot with saved models.")
    parser.add_argument("--spot-id", type=str, default=None, help="Load a specific stored spot_id from calibration.db.")
    parser.add_argument("--generate", action="store_true", help="Generate a fresh random spot instead of loading from DB.")
    parser.add_argument("--villain-type", type=str, default=None, help="Optional filter when using --generate.")
    parser.add_argument("--scenario-id", type=str, default=None, help="Optional filter when using --generate.")
    parser.add_argument("--street", type=str, choices=["flop", "turn", "river"], default=None, help="Optional filter when using --generate.")
    parser.add_argument(
        "--node",
        type=str,
        choices=["open_action", "facing_bet", "facing_raise"],
        default=None,
        help="Optional filter when using --generate.",
    )
    args = parser.parse_args()

    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    if args.generate:
        generator = CalibrationSpotGenerator()
        spot = generator.generate_spot(
            villain_type=args.villain_type,
            scenario_id=args.scenario_id,
            street=args.street,
            node=args.node,
        )
        saved_label = None
        source_desc = "Generated fresh random spot"
    elif args.spot_id:
        spot = _load_spot_by_id(repo, args.spot_id)
        saved_label = repo.get_latest_label_for_spot(spot.spot_id)
        source_desc = f"Loaded stored spot_id {spot.spot_id}"
    else:
        spot = _load_latest_spot(repo, db)
        saved_label = repo.get_latest_label_for_spot(spot.spot_id)
        source_desc = f"Loaded most recent stored spot_id {spot.spot_id}"

    predictors = repo.get_predictors(spot.spot_id)
    if predictors is None:
        predictors = derive_predictors(spot)

    flat_predictors = flatten_predictors_for_model(predictors)

    _print_header("Spot Prediction")
    print(source_desc)
    print()
    print(format_spot_for_cli(spot))
    print()

    _print_predictors(predictors)
    print()

    _print_saved_label(saved_label, spot)
    print()

    _print_header("Model Output")

    if spot.node == "open_action":
        _print_open_action_prediction(flat_predictors, spot)
    elif spot.node == "facing_bet":
        _print_facing_bet_prediction(flat_predictors, spot)
    elif spot.node == "facing_raise":
        _print_facing_raise_prediction(flat_predictors)
    else:
        raise SystemExit(f"Unsupported node: {spot.node}")

    print()
    print("Done.")


if __name__ == "__main__":
    main()