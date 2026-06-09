# File: scripts/backfill_action_distributions.py
# Purpose: Populate legacy hard labels with explicit one-hot action distributions
# in label_json so the v2 tooling can treat old and new rows consistently.

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB, to_json
from lab.repository import CalibrationRepository
from lab.schemas import action_label_to_dict


def backfill_action_distributions() -> int:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    with db.connect() as conn:
        rows = conn.execute("SELECT label_id, spot_id FROM labels ORDER BY created_at ASC").fetchall()

    updated = 0
    with db.connect() as conn:
        for row in rows:
            spot_id = str(row["spot_id"])
            label_id = str(row["label_id"])
            label = repo.get_latest_label_for_spot(spot_id)
            if label is None or label.label_id != label_id:
                continue

            payload = action_label_to_dict(label)
            conn.execute(
                """
                UPDATE labels
                SET label_json = ?
                WHERE label_id = ?
                """,
                (to_json(payload), label_id),
            )
            updated += 1
        conn.commit()

    return updated


if __name__ == "__main__":
    count = backfill_action_distributions()
    print(f"Backfilled {count} labels with explicit action distributions.")
