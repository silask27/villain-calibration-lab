from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from lab.training_data_v7 import SIZE_V4_PRIOR_CACHE_PATH


def _bucket(model_kind: str, value: float) -> str:
    if model_kind == "open_bet":
        cuts = [0.34, 0.67, 1.01, 1.51]
        labels = ["tiny", "small", "medium", "large", "overbet"]
    else:
        cuts = [2.5, 3.5, 5.0, 7.0]
        labels = ["minish", "standard", "large", "huge", "allin_like"]
    for cut, label in zip(cuts, labels):
        if float(value) < cut:
            return label
    return labels[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OOF v3 sizing prior features for size v4 training.")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "size_model_eval_v3" / "cycle1_current_v3_predictions.csv"),
        help="OOF size v3 predictions CSV.",
    )
    args = parser.parse_args()
    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Missing source OOF predictions: {source}")
    df = pd.read_csv(source)
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        model_kind = str(row["model_kind"])
        pred = float(row["pred_target"])
        records.append(
            {
                "spot_id": row["spot_id"],
                "v3_size_prior_target": pred,
                "v3_size_prior_bucket": _bucket(model_kind, pred),
                "v3_size_prior_model_kind": model_kind,
            }
        )
    SIZE_V4_PRIOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(SIZE_V4_PRIOR_CACHE_PATH, index=False)
    print(f"Wrote {len(records)} size v4 prior rows to {SIZE_V4_PRIOR_CACHE_PATH}")


if __name__ == "__main__":
    main()
