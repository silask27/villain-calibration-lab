# File: scripts/label_existing_spots.py
# Purpose: Label already-generated unlabeled spots from the SQLite queue.

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.labeling import prompt_action_distribution, prompt_size_if_needed
from lab.repository import CalibrationRepository
from lab.schemas import new_action_label_from_distribution
from lab.ui import format_spot_for_cli


def prompt_note() -> str | None:
    raw = input("note (optional, enter to skip) > ").strip()
    return raw or None


def prompt_continue() -> bool:
    while True:
        raw = input("\nnext? [enter=yes / q=quit] > ").strip().lower()
        if raw in {"", "y", "yes"}:
            return True
        if raw in {"q", "quit", "n", "no"}:
            return False
        print("Enter to continue or 'q' to quit.")


def label_existing_spots(limit: int = 100) -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    unlabeled = repo.list_unlabeled_spots(limit=limit)
    if not unlabeled:
        print("No unlabeled spots found.")
        return

    print("=" * 72)
    print("Label Existing Spots (v2)")
    print("=" * 72)
    print(f"Loaded unlabeled spots: {len(unlabeled)}")
    print(f"Total spots:            {repo.count_spots()}")
    print(f"Labeled spots:          {repo.count_labeled_spots()}")
    print("=" * 72)
    print()

    for idx, spot in enumerate(unlabeled, start=1):
        print("-" * 72)
        print(f"Queue item {idx} / {len(unlabeled)}")
        print(format_spot_for_cli(spot))
        print("-" * 72)

        action_distribution = prompt_action_distribution(spot.legal_actions)
        if action_distribution is None:
            print("\nDone.")
            return

        user_action = max(spot.legal_actions, key=lambda action: action_distribution.get(action, 0.0))
        size = prompt_size_if_needed(user_action)
        note = prompt_note()

        label = new_action_label_from_distribution(
            spot_id=spot.spot_id,
            legal_actions=spot.legal_actions,
            action_distribution=action_distribution,
            size=size,
            note=note,
        )
        repo.save_label(label)

        print("\nSaved.")
        print(f"spot_id:  {spot.spot_id}")
        print(f"action:   {label.action}")
        print(f"size:     {label.size}")
        print(f"labeled:  {repo.count_labeled_spots()} / {repo.count_spots()} spots")
        print()

        if idx < len(unlabeled) and not prompt_continue():
            print("\nDone.")
            return

    print("Queue complete.")


if __name__ == "__main__":
    limit = 100
    if len(sys.argv) >= 2:
        try:
            limit = int(sys.argv[1])
        except ValueError as exc:
            raise SystemExit(f"Limit must be an integer, got: {sys.argv[1]}") from exc
        if limit <= 0:
            raise SystemExit("Limit must be > 0.")
    label_existing_spots(limit=limit)
