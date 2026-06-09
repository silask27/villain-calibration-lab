from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.trainer_v4_optimized import train_all_models_v4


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
    print("Training Villain Calibration Models V4")
    print("=" * 72)
    print(f"DB path: {db.db_path}")
    summary = train_all_models_v4(db=db)
    print(f"trained_at: {summary['trained_at']}")
    print(f"model_family: {summary.get('model_family', 'v4')}")
    print(f"all_labeled_rows: {summary['action_rows_all_labels']}")
    print(f"distribution_rows: {summary['action_rows_distribution_labels']}")
    print(f"hard_rows: {summary['action_rows_hard_labels']}")
    print(f"node_counts: {summary['node_counts']}")
    print(f"target_strategy: {summary['target_strategy']}")
    print("\nAction models:")
    for row in summary["action_model_results"]:
        print("-" * 72)
        metrics = row["selected_metrics"]
        print(f"node: {row['node']}")
        print(f"selected_candidate: {row['selected_candidate']}")
        print(f"rows: {metrics['rows']}")
        print(f"cv_folds: {metrics['cv_folds']}")
        print(f"cv_mae: {_fmt(metrics['cv_mae'])}")
        print(f"cv_brier: {_fmt(metrics['cv_brier'])}")
        print(f"cv_top_action_acc: {_fmt(metrics['cv_top_action_acc'])}")
        print(f"prior_blend_alpha: {_fmt(metrics['prior_blend_alpha'])}")
        print(f"model_path: {row['model_path']}")
    print("\nArtifacts saved under data/trained_models_v4/")


if __name__ == "__main__":
    main()
