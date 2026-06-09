from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB, from_json, to_json
from lab.features import derive_predictors
from lab.pot_utils import decision_pot_before_latest_action
from lab.repository import _row_to_spot
from lab.schemas import generated_spot_to_dict, predictors_to_dict
from lab.sizing import apply_all_in_threshold


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _backup_sqlite_db(db_path: Path) -> Path | None:
    if not db_path.exists():
        return None
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"{db_path.stem}.before_v8_semantics.{_utc_stamp()}{db_path.suffix}"
    source = sqlite3.connect(str(db_path))
    try:
        dest = sqlite3.connect(str(backup_path))
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    return backup_path


def backfill(*, db_path: Path, dry_run: bool = False) -> dict[str, object]:
    db = CalibrationDB(db_path=db_path)
    db.initialize()
    backup_path = None if dry_run else _backup_sqlite_db(db_path)

    spot_count = 0
    changed_spot_count = 0
    label_count = 0
    changed_label_count = 0

    with db.connect() as conn:
        rows = conn.execute("SELECT * FROM spots").fetchall()
        for row in rows:
            spot_count += 1
            spot = _row_to_spot(row)
            corrected_pot = round(float(decision_pot_before_latest_action(spot)), 4)
            old_pot = round(float(spot.pot_size), 4)
            spot.pot_size = corrected_pot
            predictors = derive_predictors(spot)
            raw_payload = generated_spot_to_dict(spot)
            predictors_payload = predictors_to_dict(predictors)

            if old_pot != corrected_pot or str(row["feature_version"] or "") != predictors.feature_version:
                changed_spot_count += 1

            if not dry_run:
                conn.execute(
                    """
                    UPDATE spots
                    SET pot_size = ?,
                        raw_spot_json = ?,
                        predictors_json = ?,
                        feature_version = ?
                    WHERE spot_id = ?
                    """,
                    (
                        float(spot.pot_size),
                        to_json(raw_payload),
                        to_json(predictors_payload),
                        predictors.feature_version,
                        spot.spot_id,
                    ),
                )

        label_rows = conn.execute(
            """
            SELECT l.label_id, l.size, l.label_json, s.effective_stack_size
            FROM labels l
            JOIN spots s ON s.spot_id = l.spot_id
            WHERE l.size IS NOT NULL
            """
        ).fetchall()
        for row in label_rows:
            label_count += 1
            old_size = float(row["size"])
            adjusted_size = apply_all_in_threshold(old_size, float(row["effective_stack_size"]))
            if round(old_size, 4) == round(adjusted_size, 4):
                continue
            changed_label_count += 1
            if dry_run:
                continue
            payload = from_json(row["label_json"])
            payload["size"] = adjusted_size
            conn.execute(
                """
                UPDATE labels
                SET size = ?,
                    label_json = ?
                WHERE label_id = ?
                """,
                (adjusted_size, to_json(payload), row["label_id"]),
            )

        if not dry_run:
            conn.commit()

    return {
        "db_path": str(db_path),
        "backup_path": None if backup_path is None else str(backup_path),
        "dry_run": dry_run,
        "spots_seen": spot_count,
        "spots_with_changed_pot_or_version": changed_spot_count,
        "sized_labels_seen": label_count,
        "sized_labels_adjusted_to_all_in": changed_label_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "calibration.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = backfill(db_path=args.db, dry_run=bool(args.dry_run))
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
