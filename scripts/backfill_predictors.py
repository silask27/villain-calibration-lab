# File: scripts/backfill_predictors.py
# Purpose: Recompute and overwrite stored predictor rows in calibration.db
# using the current feature derivation logic in lab/features.py.
#
# Default behavior:
# - only backfill spots whose feature_version is missing or not equal to the
#   current FEATURE_VERSION
#
# Optional behavior:
# - pass --all to recompute every spot, even if already on the current version
#
# Run with:
#   python3 scripts/backfill_predictors.py
#   python3 scripts/backfill_predictors.py --all

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python3 scripts/backfill_predictors.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import FEATURE_VERSION, derive_predictors
from lab.repository import CalibrationRepository


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _parse_args() -> bool:
    """
    Returns:
        recompute_all: bool
    """
    args = {arg.strip() for arg in sys.argv[1:]}
    if "--help" in args or "-h" in args:
        print(__doc__ or "")
        print("Usage:")
        print("  python3 scripts/backfill_predictors.py")
        print("  python3 scripts/backfill_predictors.py --all")
        raise SystemExit(0)

    return "--all" in args


def _load_spot_rows(db: CalibrationDB) -> list[tuple[str, str | None]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id, feature_version
            FROM spots
            ORDER BY created_at ASC
            """
        ).fetchall()

    return [(str(row["spot_id"]), row["feature_version"]) for row in rows]


def main() -> None:
    recompute_all = _parse_args()

    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    _print_header("Backfilling Calibration Predictors")
    print(f"DB path:            {db.db_path}")
    print(f"Target version:     {FEATURE_VERSION}")
    print(f"Mode:               {'recompute ALL spots' if recompute_all else 'only missing / outdated spots'}")
    print()

    spot_rows = _load_spot_rows(db)
    total_spots = len(spot_rows)

    if total_spots == 0:
        print("No spots found in the database.")
        return

    version_counts_before = Counter(
        "missing" if not feature_version else str(feature_version)
        for _, feature_version in spot_rows
    )

    if recompute_all:
        target_spot_ids = [spot_id for spot_id, _ in spot_rows]
    else:
        target_spot_ids = [
            spot_id
            for spot_id, feature_version in spot_rows
            if feature_version != FEATURE_VERSION
        ]

    print(f"Total spots:        {total_spots}")
    print(f"Spots to backfill:  {len(target_spot_ids)}")
    print(f"Version counts pre: {dict(version_counts_before)}")
    print()

    if not target_spot_ids:
        print("Everything is already on the current feature version.")
        return

    updated = 0
    skipped_missing_spot = 0
    failed = 0
    failure_examples: list[str] = []

    for index, spot_id in enumerate(target_spot_ids, start=1):
        spot = repo.get_spot(spot_id)
        if spot is None:
            skipped_missing_spot += 1
            continue

        try:
            predictors = derive_predictors(spot)
            repo.save_predictors(spot_id, predictors)
            updated += 1
        except Exception as exc:
            failed += 1
            if len(failure_examples) < 10:
                failure_examples.append(f"{spot_id}: {exc}")

        if index % 50 == 0 or index == len(target_spot_ids):
            print(f"[{index}/{len(target_spot_ids)}] processed")

    spot_rows_after = _load_spot_rows(db)
    version_counts_after = Counter(
        "missing" if not feature_version else str(feature_version)
        for _, feature_version in spot_rows_after
    )

    print()
    _print_header("Backfill Summary")
    print(f"Updated:                {updated}")
    print(f"Skipped missing spots:  {skipped_missing_spot}")
    print(f"Failed:                 {failed}")
    print(f"Version counts post:    {dict(version_counts_after)}")

    if failure_examples:
        print("\nExample failures:")
        for line in failure_examples:
            print(f"  - {line}")

    print("\nDone.")


if __name__ == "__main__":
    main()