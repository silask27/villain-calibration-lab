from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from lab.training_data_v7 import PRIOR_CACHE_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OOF optimized-v4 action prior features for v7 training.")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "model_eval_predictions_v4.csv"),
        help="OOF optimized-v4 action predictions CSV.",
    )
    args = parser.parse_args()
    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Missing source OOF predictions: {source}")
    df = pd.read_csv(source)
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        records.append(
            {
                "spot_id": row["spot_id"],
                "node": row["node"],
                "v6_prior_p_x": row.get("pred_p_x"),
                "v6_prior_p_b": row.get("pred_p_b"),
                "v6_prior_p_f": row.get("pred_p_f"),
                "v6_prior_p_c": row.get("pred_p_c"),
                "v6_prior_p_r": row.get("pred_p_r"),
                "v6_prior_top_action": row.get("pred_top_action"),
                "v6_prior_status": "ok",
                "v6_prior_source": "optimized_v4_oof",
            }
        )
    PRIOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(PRIOR_CACHE_PATH, index=False)
    print(f"Wrote {len(records)} optimized-v4 prior rows to {PRIOR_CACHE_PATH}")


if __name__ == "__main__":
    main()
