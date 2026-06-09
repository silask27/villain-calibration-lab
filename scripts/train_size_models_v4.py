from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.size_trainer_v4 import train_all_size_models_v4


def main() -> None:
    summary = train_all_size_models_v4()
    print("=" * 72)
    print("Training Size Models V4")
    print("=" * 72)
    print(f"trained_at: {summary['trained_at']}")
    for result in summary["size_model_results"]:
        print("-" * 72)
        print(f"model_name: {result['model_name']}")
        print(f"trained: {result['trained']}")
        print(f"rows: {result['rows']}")
        print(f"selected_candidate: {result.get('selected_candidate')}")
        print(f"cv_mae: {result.get('cv_mae')}")
        print(f"cv_median_ae: {result.get('cv_median_ae')}")
        print(f"cv_rmse: {result.get('cv_rmse')}")
        print(f"model_path: {result.get('model_path')}")


if __name__ == "__main__":
    main()

