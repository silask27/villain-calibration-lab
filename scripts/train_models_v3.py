from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.trainer_v3 import train_all_models_v3


def _fmt(value: object) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def main() -> None:
    db = CalibrationDB()
    print("=" * 72)
    print("Training Villain Calibration Models V3")
    print("=" * 72)
    print(f"DB path: {db.db_path}")
    summary = train_all_models_v3(db=db)
    print(f"trained_at: {summary['trained_at']}")
    print(f"feature_version: {summary['feature_version']}")
    print(f"all_labeled_rows: {summary['action_rows_all_labels']}")
    print(f"distribution_rows: {summary['action_rows_distribution_labels']}")
    print(f"hard_rows: {summary['action_rows_hard_labels']}")
    print(f"node_counts: {summary['node_counts']}")
    print(f"villain_counts: {summary['villain_counts']}")
    print(f"target_strategy: {summary['target_strategy']}")
    print("\nAction models:")
    for row in summary["action_model_results"]:
        print("-" * 72)
        print(f"model_name: {row['model_name']}")
        print(f"trained: {row['trained']}")
        print(f"rows: {row['rows']}")
        print(f"target_name: {row['target_name']}")
        print(f"cv_folds: {row['cv_folds']}")
        print(f"cv_mae: {_fmt(row['cv_mae'])}")
        print(f"cv_rmse: {_fmt(row['cv_rmse'])}")
        print(f"cv_weighted_mae: {_fmt(row['cv_weighted_mae'])}")
        print(f"model_path: {row['model_path']}")
        if row.get('note'):
            print(f"note: {row['note']}")
    print("\nSize models:")
    print("  V3 still uses the shared sizing stack from data/trained_models/. No separate V3 size models are trained.")
    print("\nArtifacts saved under data/trained_models_v3/")


if __name__ == "__main__":
    main()
