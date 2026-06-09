from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.model_inference import extract_action_probabilities, predict_for_spot as predict_for_spot_v1
from lab.model_inference_v2 import predict_for_spot_v2
from lab.model_inference_v3 import predict_for_spot_v3
from lab.trainer_v4_optimized import PRIOR_CACHE_PATH_V4
from lab.training_data_v7 import load_action_training_rows_v7

PRIOR_WEIGHTS = {"v1": 0.40, "v2": 0.50, "v3": 0.10}


def _normalize(probs: dict[str, float], actions: list[str]) -> dict[str, float]:
    cleaned = {action: max(0.0, float(probs.get(action, 0.0))) for action in actions}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {action: 1.0 / len(actions) for action in actions}
    return {action: value / total for action, value in cleaned.items()}


def _blend_prior(row) -> dict[str, float]:
    actions = ["x", "b"] if row.spot.node == "open_action" else ["f", "c", "r"]
    version_probs: dict[str, dict[str, float]] = {}
    try:
        version_probs["v1"] = extract_action_probabilities(row.spot, predict_for_spot_v1(row.spot, row.raw_features))
    except Exception:
        version_probs["v1"] = {}
    try:
        predictors_v2 = build_v4_feature_dict(derive_predictors_v3(row.spot), node=row.spot.node)
        version_probs["v2"] = dict(predict_for_spot_v2(row.spot, predictors_v2).get("raw_action_probs") or {})
    except Exception:
        version_probs["v2"] = {}
    try:
        version_probs["v3"] = dict(predict_for_spot_v3(row.spot, row.raw_features, use_temperature=False).get("raw_action_probs") or {})
    except Exception:
        version_probs["v3"] = {}
    blended = {action: 0.0 for action in actions}
    total_weight = 0.0
    for version, weight in PRIOR_WEIGHTS.items():
        normalized = _normalize(version_probs.get(version, {}), actions)
        for action in actions:
            blended[action] += float(weight) * normalized[action]
        total_weight += float(weight)
    if total_weight <= 0.0:
        return _normalize({}, actions)
    return _normalize({action: value / total_weight for action, value in blended.items()}, actions)


def main() -> None:
    rows = load_action_training_rows_v7()
    records: list[dict[str, object]] = []
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        probs = _blend_prior(row)
        records.append(
            {
                "spot_id": row.spot.spot_id,
                "node": row.spot.node,
                "v4_prior_p_x": probs.get("x"),
                "v4_prior_p_b": probs.get("b"),
                "v4_prior_p_f": probs.get("f"),
                "v4_prior_p_c": probs.get("c"),
                "v4_prior_p_r": probs.get("r"),
                "v4_prior_top_action": max(probs, key=probs.get),
                "v4_prior_status": "ok",
                "v4_prior_source": "v1_v2_v3_blend_0.40_0.50_0.10",
            }
        )
        if idx == 1 or idx % 250 == 0 or idx == total:
            print(f"cached {idx}/{total}")
    PRIOR_CACHE_PATH_V4.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(PRIOR_CACHE_PATH_V4, index=False)
    print(f"Wrote {len(records)} v4 action prior rows to {PRIOR_CACHE_PATH_V4}")


if __name__ == "__main__":
    main()
