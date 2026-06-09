from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.model_inference_v5 import predict_for_spot_v5
from lab.repository import CalibrationRepository
from lab.v5_blend_config import get_v5_metadata

OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v5.csv"


def main() -> None:
    metadata = get_v5_metadata()
    db = CalibrationDB()
    repo = CalibrationRepository(db)

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id
            FROM spots
            WHERE is_labeled = 1
            ORDER BY created_at ASC
            """
        ).fetchall()

    records: list[dict[str, object]] = []
    for row in rows:
        spot_id = str(row["spot_id"])
        spot = repo.get_spot(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)
        if spot is None or label is None:
            continue
        if str(label.labeling_mode) != "distribution" or not label.action_distribution:
            continue

        features = flatten_predictors_for_model(derive_predictors(spot))
        result = predict_for_spot_v5(spot, features)
        if result.get("status") != "ok":
            continue

        records.append(
            {
                "spot_id": spot.spot_id,
                "node": spot.node,
                "villain_type": spot.villain_type,
                "street": spot.street,
                "scenario_id": spot.scenario_id,
                "labeling_mode": label.labeling_mode,
                "blend_scope": result.get("blend_scope"),
                "true_p_x": label.action_distribution.get("x", np.nan),
                "true_p_b": label.action_distribution.get("b", np.nan),
                "true_p_f": label.action_distribution.get("f", np.nan),
                "true_p_c": label.action_distribution.get("c", np.nan),
                "true_p_r": label.action_distribution.get("r", np.nan),
                "pred_p_x": result.get("p_x", np.nan),
                "pred_p_b": result.get("p_b", np.nan),
                "pred_p_f": result.get("p_f", np.nan),
                "pred_p_c": result.get("p_c", np.nan),
                "pred_p_r": result.get("p_r", np.nan),
                "pred_top_action": result.get("pred_top_action"),
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)
    print("=" * 72)
    print("Evaluating V5 Distribution Fit")
    print("=" * 72)
    print("Note: this is deployment-mode evaluation on true distribution labels using the fully fitted base models.")
    print("It is not an honest OOF estimate; use evaluate_models_oof_v5.py for held-out comparison.")
    print(f"Config version: {metadata['config_version']}")
    print(f"Config source:  {metadata['config_source']}")
    print(f"Output CSV:     {OUTPUT_PATH}")
    print(f"Rows written:   {len(df)}")


if __name__ == "__main__":
    main()
