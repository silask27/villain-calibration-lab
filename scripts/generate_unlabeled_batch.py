# File: scripts/generate_unlabeled_batch.py
# Purpose: Pre-generate and store a batch of unlabeled villain-decision spots.
#
# This is useful when you want to:
# - generate a pool of spots ahead of time
# - inspect data coverage before labeling
# - later label from a prebuilt queue instead of generating on demand
#
# By default, this script creates 100 unlabeled spots, stores their derived
# predictors, and saves everything into data/calibration.db.

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python scripts/generate_unlabeled_batch.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import derive_predictors
from lab.generator import CalibrationSpotGenerator
from lab.repository import CalibrationRepository


DEFAULT_BATCH_SIZE = 100


def generate_unlabeled_batch(batch_size: int = DEFAULT_BATCH_SIZE) -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)
    generator = CalibrationSpotGenerator()

    street_counts: Counter[str] = Counter()
    node_counts: Counter[str] = Counter()
    villain_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()

    start_spots = repo.count_spots()
    start_labeled = repo.count_labeled_spots()

    for _ in range(batch_size):
        spot = generator.generate_spot()
        predictors = derive_predictors(spot)

        repo.save_spot(spot)
        repo.save_predictors(spot.spot_id, predictors)

        street_counts[spot.street] += 1
        node_counts[spot.node] += 1
        villain_counts[spot.villain_type] += 1
        scenario_counts[spot.scenario_id] += 1

    end_spots = repo.count_spots()
    end_labeled = repo.count_labeled_spots()

    print("=" * 72)
    print("Generated unlabeled batch")
    print("=" * 72)
    print(f"Requested new spots:   {batch_size}")
    print(f"Total spots before:    {start_spots}")
    print(f"Total spots after:     {end_spots}")
    print(f"Labeled spots before:  {start_labeled}")
    print(f"Labeled spots after:   {end_labeled}")
    print()

    print("By street:")
    for key, value in sorted(street_counts.items()):
        print(f"  {key:>8}: {value}")

    print("\nBy node:")
    for key, value in sorted(node_counts.items()):
        print(f"  {key:>12}: {value}")

    print("\nBy villain:")
    for key, value in sorted(villain_counts.items()):
        print(f"  {key:>12}: {value}")

    print("\nBy scenario:")
    for key, value in sorted(scenario_counts.items()):
        print(f"  {key:>18}: {value}")


if __name__ == "__main__":
    batch_size = DEFAULT_BATCH_SIZE

    if len(sys.argv) >= 2:
        try:
            batch_size = int(sys.argv[1])
        except ValueError as exc:
            raise SystemExit(f"Batch size must be an integer, got: {sys.argv[1]}") from exc

        if batch_size <= 0:
            raise SystemExit("Batch size must be > 0.")

    generate_unlabeled_batch(batch_size=batch_size)