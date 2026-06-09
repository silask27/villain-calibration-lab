from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.model_inference_v5 import predict_for_spot_v5
from lab.repository import CalibrationRepository
from lab.ui import format_spot_for_cli


def _load_latest_spot(repo: CalibrationRepository, db: CalibrationDB):
    with db.connect() as conn:
        row = conn.execute("SELECT spot_id FROM spots ORDER BY created_at DESC LIMIT 1").fetchone()
    if row is None:
        raise SystemExit("No spots found in the database.")
    spot = repo.get_spot(str(row["spot_id"]))
    if spot is None:
        raise SystemExit("Could not load latest spot.")
    return spot


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spot-id", type=str, default=None)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--villain-type", type=str, default=None)
    parser.add_argument("--street", type=str, default=None)
    parser.add_argument("--node", type=str, default=None)
    parser.add_argument("--scenario-id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    db = CalibrationDB()
    repo = CalibrationRepository(db)

    if args.generate:
        generator = CalibrationSpotGenerator(seed=args.seed)
        spot = generator.generate_spot(
            villain_type=args.villain_type,
            street=args.street,
            node=args.node,
            scenario_id=args.scenario_id,
        )
    elif args.spot_id:
        spot = repo.get_spot(args.spot_id)
        if spot is None:
            raise SystemExit(f"Unknown spot_id: {args.spot_id}")
    else:
        spot = _load_latest_spot(repo, db)

    features = flatten_predictors_for_model(derive_predictors(spot))
    result = predict_for_spot_v5(spot, features)

    print("=" * 72)
    print("V5 Predict Spot")
    print("=" * 72)
    print(format_spot_for_cli(spot))
    print("Selected predictors:")
    for key in [
        "villain_type",
        "scenario_id",
        "street",
        "node",
        "open_action_type",
        "current_aggressor",
        "previous_action_summary",
        "hand_subgroup",
        "hand_equity",
        "opponent_perceived_strength",
        "board_high_card_bucket",
        "spr",
        "facing_size_raw",
        "facing_size_pct_pot",
        "vulnerability_score",
    ]:
        print(f"  {key}: {features.get(key)}")

    print("Action probabilities:")
    if spot.node == "open_action":
        print(f"  raw p_x: {_fmt(result['p_x'])}")
        print(f"  raw p_b: {_fmt(result['p_b'])}")
    else:
        print(f"  raw p_f: {_fmt(result['p_f'])}")
        print(f"  raw p_c: {_fmt(result['p_c'])}")
        print(f"  raw p_r: {_fmt(result['p_r'])}")
    print(f"  top_action: {result.get('pred_top_action')}")
    print(f"  selected_action: {result.get('pred_action')}")
    print(f"  second_action: {result.get('pred_second_action')}")
    print(f"  action_confidence: {_fmt(result.get('pred_action_confidence'))}")
    print(f"  second_action_probability: {_fmt(result.get('pred_second_action_probability'))}")
    print(f"  top_action_margin: {_fmt(result.get('pred_top_action_margin'))}")
    print(f"  selection_confidence_band: {result.get('selection_confidence_band')}")
    print(f"  selection_mode: {result.get('selection_mode')}")
    print(f"  blend_scope: {result.get('blend_scope')}")
    print(f"  blend_weights: {json.dumps(result.get('blend_weights') or {}, indent=2)}")
    print(f"  expert_versions: {result.get('expert_versions')}")
    if result.get("expert_raw_action_probs") is not None:
        print("  expert_raw_action_probs:")
        print(json.dumps(result["expert_raw_action_probs"], indent=2))
    if result.get("status") == "unavailable":
        print(f"  unavailable_reason: {result.get('unavailable_reason')}")
    if result.get("pred_open_bet_size_pct_pot") is not None:
        print(f"  pred_open_bet_size_pct_pot: {_fmt(result['pred_open_bet_size_pct_pot'])}")
        print(f"  pred_open_bet_size_raw: {_fmt(result['pred_open_bet_size_raw'])}")
    if result.get("pred_raise_multiple_vs_facing") is not None:
        print(f"  pred_raise_multiple_vs_facing: {_fmt(result['pred_raise_multiple_vs_facing'])}")
        print(f"  pred_raise_to_raw: {_fmt(result['pred_raise_to_raw'])}")
    if result.get("pred_reraise_multiple_vs_facing") is not None:
        print(f"  pred_reraise_multiple_vs_facing: {_fmt(result['pred_reraise_multiple_vs_facing'])}")
        print(f"  pred_raise_to_raw: {_fmt(result['pred_raise_to_raw'])}")


if __name__ == "__main__":
    main()
