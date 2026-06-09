from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.model_inference_v3 import predict_for_spot_v3


def main() -> None:
    generator = CalibrationSpotGenerator()
    spot = generator.generate_spot()
    features = flatten_predictors_for_model(derive_predictors(spot))
    print("Generated v3 spot and predictors successfully.")
    print(f"spot_id: {spot.spot_id}")
    print(f"node: {spot.node}")
    print(f"villain_type: {spot.villain_type}")
    print(f"core features: villain={features['villain_type']} aggressor={features['current_aggressor']} subgroup={features['hand_subgroup']} equity={features['hand_equity']:.4f}")
    try:
        result = predict_for_spot_v3(spot, features)
        print("Inference call completed.")
        if result.get("status") == "unavailable":
            print(f"unavailable_reason: {result.get('unavailable_reason')}")
        print(f"pred_action: {result.get('pred_action')}")
    except FileNotFoundError:
        print("Inference skipped: train v3 models first.")


if __name__ == "__main__":
    main()
