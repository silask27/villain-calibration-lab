# File: scripts/export_dataset.py
# Purpose: Export labeled calibration data from SQLite into a flat CSV file
# that can later be used for model training / analysis.

from __future__ import annotations

import csv
from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python scripts/export_dataset.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import flatten_predictors_for_model
from lab.generator import format_action_events
from lab.repository import CalibrationRepository


EXPORT_DIR = PROJECT_ROOT / "exports"
DEFAULT_CSV_PATH = EXPORT_DIR / "labeled_examples.csv"


def _bool_to_int(value: bool) -> int:
    return 1 if value else 0


def export_labeled_examples(csv_path: Path = DEFAULT_CSV_PATH) -> int:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id
            FROM spots
            WHERE is_labeled = 1
            ORDER BY created_at ASC
            """
        ).fetchall()

    exported_rows: list[dict[str, object]] = []

    for row in rows:
        spot_id = str(row["spot_id"])

        spot = repo.get_spot(spot_id)
        predictors = repo.get_predictors(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)

        if spot is None or predictors is None or label is None:
            # Skip incomplete rows safely
            continue

        flat_predictors = flatten_predictors_for_model(predictors)

        exported_rows.append(
            {
                # identifiers
                "spot_id": spot.spot_id,
                "spot_created_at": spot.created_at,
                "label_id": label.label_id,
                "label_created_at": label.created_at,

                # raw spot state
                "villain_type": spot.villain_type,
                "scenario_id": spot.scenario_id,
                "scenario_name": spot.scenario_name,
                "hero_position": spot.hero_position,
                "villain_position": spot.villain_position,
                "villain_is_ip": _bool_to_int(spot.villain_is_ip),
                "hero_is_aggressor_preflop": _bool_to_int(spot.hero_is_aggressor_preflop),
                "street": spot.street,
                "node": spot.node,
                "open_action_type": spot.open_action_type,
                "pot_size": spot.pot_size,
                "effective_stack_size": spot.effective_stack_size,
                "board": " ".join(spot.board),
                "villain_hand": " ".join(spot.villain_hand),
                "prior_actions": format_action_events(spot.prior_actions),
                "facing_action_kind": spot.facing_action.kind,
                "facing_action_amount": spot.facing_action.amount,
                "legal_actions": "/".join(spot.legal_actions),

                # flattened predictors
                **flat_predictors,

                # label
                "label_action": label.action,
                "label_size": label.size,
                "label_note": label.note,
                "labeling_mode": label.labeling_mode,
                "label_p_x": label.action_distribution.get("x"),
                "label_p_b": label.action_distribution.get("b"),
                "label_p_f": label.action_distribution.get("f"),
                "label_p_c": label.action_distribution.get("c"),
                "label_p_r": label.action_distribution.get("r"),
            }
        )

    if not exported_rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["spot_id"])
        return 0

    fieldnames = list(exported_rows[0].keys())
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(exported_rows)

    return len(exported_rows)


if __name__ == "__main__":
    count = export_labeled_examples()
    print(f"Exported {count} labeled examples to {DEFAULT_CSV_PATH}")