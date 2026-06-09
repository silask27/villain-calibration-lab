# File: scripts/smoke_test.py
# Purpose: Minimal end-to-end smoke test for the standalone villain calibration lab.
#
# This script verifies that the lab can:
# 1. initialize a SQLite database
# 2. generate a coherent spot
# 3. derive predictors
# 4. save the spot + predictors
# 5. save a synthetic label
# 6. read everything back successfully
#
# Important:
# - this writes to a separate test DB: data/smoke_test.db
# - it does NOT touch your main calibration.db
#
# Run with:
#   python scripts/smoke_test.py

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python scripts/smoke_test.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import derive_predictors
from lab.generator import CalibrationSpotGenerator, format_spot_for_cli
from lab.repository import CalibrationRepository
from lab.schemas import new_action_label


TEST_DB_PATH = PROJECT_ROOT / "data" / "smoke_test.db"


def _choose_test_label(spot) -> tuple[str, float | None]:
    """
    Pick a legal synthetic action so the write/read path can be tested.
    """
    if "x" in spot.legal_actions:
        return "x", None
    if "c" in spot.legal_actions:
        return "c", None
    if "f" in spot.legal_actions:
        return "f", None
    if "b" in spot.legal_actions:
        # Use a simple half-pot synthetic size
        return "b", round(max(1.0, spot.pot_size * 0.5), 1)
    if "r" in spot.legal_actions:
        # Use a simple raise-to amount relative to what villain is facing
        facing_amount = float(spot.facing_action.amount or 0.0)
        return "r", round(max(facing_amount * 2.5, spot.pot_size * 1.2, 1.0), 1)

    raise ValueError(f"Spot has no legal actions: {spot.legal_actions}")


def main() -> None:
    print("=" * 72)
    print("Villain Calibration Lab Smoke Test")
    print("=" * 72)
    print(f"Using test DB: {TEST_DB_PATH}")
    print()

    db = CalibrationDB(db_path=TEST_DB_PATH)
    repo = CalibrationRepository(db=db)
    generator = CalibrationSpotGenerator(seed=42)

    print("Step 1: generate spot...")
    spot = generator.generate_spot()
    print("  OK")

    print("Step 2: derive predictors...")
    predictors = derive_predictors(spot)
    print("  OK")

    print("Step 3: save spot...")
    repo.save_spot(spot)
    print("  OK")

    print("Step 4: save predictors...")
    repo.save_predictors(spot.spot_id, predictors)
    print("  OK")

    action, size = _choose_test_label(spot)
    label = new_action_label(
        spot_id=spot.spot_id,
        action=action,  # type: ignore[arg-type]
        size=size,
        note="smoke-test synthetic label",
    )

    print("Step 5: save synthetic label...")
    repo.save_label(label)
    print("  OK")

    print("Step 6: read back saved objects...")
    saved_spot = repo.get_spot(spot.spot_id)
    saved_predictors = repo.get_predictors(spot.spot_id)
    saved_label = repo.get_latest_label_for_spot(spot.spot_id)

    if saved_spot is None:
        raise RuntimeError("Smoke test failed: saved_spot is None.")
    if saved_predictors is None:
        raise RuntimeError("Smoke test failed: saved_predictors is None.")
    if saved_label is None:
        raise RuntimeError("Smoke test failed: saved_label is None.")

    print("  OK")
    print()

    print("-" * 72)
    print("Generated Spot")
    print("-" * 72)
    print(format_spot_for_cli(saved_spot))
    print()

    print("-" * 72)
    print("Derived Predictors")
    print("-" * 72)
    print(f"feature_version:          {saved_predictors.feature_version}")
    print(f"villain_type:             {saved_predictors.villain_type}")
    print(f"scenario_id:              {saved_predictors.scenario_id}")
    print(f"street:                   {saved_predictors.street}")
    print(f"node:                     {saved_predictors.node}")
    print(f"open_action_type:         {saved_predictors.open_action_type}")
    print(f"villain_is_ip:            {saved_predictors.villain_is_ip}")
    print(f"hand_equity:              {saved_predictors.hand_equity:.4f}")
    print(f"hand_subgroup:            {saved_predictors.hand_subgroup}")
    print(f"pot_size:                 {saved_predictors.pot_size}")
    print(f"effective_stack_size:     {saved_predictors.effective_stack_size}")
    print(f"spr:                      {saved_predictors.spr:.4f}")
    print(f"facing_size_raw:          {saved_predictors.facing_size_raw}")
    print(f"facing_size_pct_pot:      {saved_predictors.facing_size_pct_pot:.4f}")
    print(f"previous_action_summary:  {saved_predictors.previous_action_summary}")
    print("board_state:")
    print(f"  paired:                 {saved_predictors.board_state.paired}")
    print(f"  rainbow:                {saved_predictors.board_state.rainbow}")
    print(f"  monotone:               {saved_predictors.board_state.monotone}")
    print(f"  two_tone:               {saved_predictors.board_state.two_tone}")
    print(f"  flush_completed:        {saved_predictors.board_state.flush_completed}")
    print(f"  straight_completed:     {saved_predictors.board_state.straight_completed}")
    print(f"  connected:              {saved_predictors.board_state.connected}")
    print()

    print("-" * 72)
    print("Saved Label")
    print("-" * 72)
    print(f"action:                   {saved_label.action}")
    print(f"size:                     {saved_label.size}")
    print(f"note:                     {saved_label.note}")
    print()

    print("=" * 72)
    print("Smoke test passed.")
    print("=" * 72)


if __name__ == "__main__":
    main()