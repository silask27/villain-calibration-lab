# File: scripts/inspect_recent_spots.py
# Purpose: Inspect the most recent spots in the calibration database.
#
# This is useful when you want to quickly verify:
# - spots are being generated correctly
# - predictors are being attached
# - labels are being saved
# - the raw scenario text looks coherent
#
# By default, this prints the 10 most recent spots.

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python scripts/inspect_recent_spots.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.labeling import format_distribution_for_cli
from lab.ui import format_spot_for_cli
from lab.repository import CalibrationRepository


def inspect_recent_spots(limit: int = 10) -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id
            FROM spots
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    if not rows:
        print("No spots found.")
        return

    print("=" * 72)
    print(f"Most Recent {len(rows)} Spots")
    print("=" * 72)

    for idx, row in enumerate(rows, start=1):
        spot_id = str(row["spot_id"])
        spot = repo.get_spot(spot_id)
        predictors = repo.get_predictors(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)

        if spot is None:
            continue

        print("\n" + "-" * 72)
        print(f"Spot {idx}")
        print("-" * 72)
        print(f"spot_id: {spot.spot_id}")
        print(format_spot_for_cli(spot))
        print()

        if predictors is None:
            print("Predictors: NONE")
        else:
            print("Predictors:")
            print(f"  villain_type:            {predictors.villain_type}")
            print(f"  scenario_id:             {predictors.scenario_id}")
            print(f"  street:                  {predictors.street}")
            print(f"  node:                    {predictors.node}")
            print(f"  open_action_type:        {predictors.open_action_type}")
            print(f"  villain_is_ip:           {predictors.villain_is_ip}")
            print(f"  hand_equity:             {predictors.hand_equity:.4f}")
            print(f"  hand_subgroup:           {predictors.hand_subgroup}")
            print(f"  pot_size:                {predictors.pot_size}")
            print(f"  effective_stack_size:    {predictors.effective_stack_size}")
            print(f"  spr:                     {predictors.spr:.4f}")
            print(f"  facing_size_raw:         {predictors.facing_size_raw}")
            print(f"  facing_size_pct_pot:     {predictors.facing_size_pct_pot:.4f}")
            print(f"  previous_action_summary: {predictors.previous_action_summary}")
            print("  board_state:")
            print(f"    paired:                {predictors.board_state.paired}")
            print(f"    rainbow:               {predictors.board_state.rainbow}")
            print(f"    monotone:              {predictors.board_state.monotone}")
            print(f"    two_tone:              {predictors.board_state.two_tone}")
            print(f"    flush_completed:       {predictors.board_state.flush_completed}")
            print(f"    straight_completed:    {predictors.board_state.straight_completed}")
            print(f"    connected:             {predictors.board_state.connected}")

        if label is None:
            print("Label: NONE")
        else:
            print("Label:")
            print(f"  label_id:                {label.label_id}")
            print(f"  action:                  {label.action}")
            print(f"  distribution:            {format_distribution_for_cli(label.action_distribution, spot.legal_actions)}")
            print(f"  labeling_mode:           {label.labeling_mode}")
            print(f"  size:                    {label.size}")
            print(f"  note:                    {label.note}")

    print("\nDone.")


if __name__ == "__main__":
    limit = 10

    if len(sys.argv) >= 2:
        try:
            limit = int(sys.argv[1])
        except ValueError as exc:
            raise SystemExit(f"Limit must be an integer, got: {sys.argv[1]}") from exc

        if limit <= 0:
            raise SystemExit("Limit must be > 0.")

    inspect_recent_spots(limit=limit)