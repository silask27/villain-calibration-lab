from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.model_inference_v2 import predict_for_spot_v2
from lab.repository import CalibrationRepository
from lab.ui import format_spot_for_cli


def main() -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)
    with db.connect() as conn:
        row = conn.execute(
            "SELECT spot_id FROM spots ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        print("No spots found in calibration.db")
        return

    spot_id = str(row["spot_id"])
    spot = repo.get_spot(spot_id)
    label = repo.get_latest_label_for_spot(spot_id)
    if spot is None:
        print(f"Missing spot for {spot_id}")
        return

    predictors_v4 = build_v4_feature_dict(derive_predictors_v3(spot), node=spot.node)
    result = predict_for_spot_v2(spot, predictors_v4)

    print("=" * 72)
    print("Spot Prediction V2")
    print("=" * 72)
    print(f"Loaded most recent stored spot_id {spot_id}\n")
    print(format_spot_for_cli(spot))
    print()
    print(f"Saved label:              {label.action if label is not None else 'NONE'}")
    print()
    print("=" * 72)
    print("V2 Model Output")
    print("=" * 72)
    for key, value in result.items():
        print(f"{key:26}{value}")
    print("\nDone.")


if __name__ == "__main__":
    main()
