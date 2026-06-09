from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from lab.model_inference_v6 import predict_for_spot_v6
from lab.training_data_v7 import PRIOR_CACHE_PATH, load_action_training_rows_v7


def main() -> None:
    rows = load_action_training_rows_v7()
    records: list[dict[str, object]] = []
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        result = predict_for_spot_v6(row.spot, row.raw_features)
        probs = dict(result.get("raw_action_probs") or {})
        records.append(
            {
                "spot_id": row.spot.spot_id,
                "node": row.spot.node,
                "v6_prior_p_x": probs.get("x"),
                "v6_prior_p_b": probs.get("b"),
                "v6_prior_p_f": probs.get("f"),
                "v6_prior_p_c": probs.get("c"),
                "v6_prior_p_r": probs.get("r"),
                "v6_prior_top_action": result.get("pred_top_action"),
                "v6_prior_status": result.get("status"),
            }
        )
        if idx == 1 or idx % 100 == 0 or idx == total:
            print(f"cached {idx}/{total}")
    PRIOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(PRIOR_CACHE_PATH, index=False)
    print(f"Wrote {len(records)} prior rows to {PRIOR_CACHE_PATH}")


if __name__ == "__main__":
    main()
