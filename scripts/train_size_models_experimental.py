from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.size_trainer_experimental import train_all_size_models_experimental


def _fmt(value: object) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)



def main() -> None:
    summary = train_all_size_models_experimental(CalibrationDB())
    print("=" * 72)
    print("Training Experimental Size Models")
    print("=" * 72)
    print(f"trained_at: {summary['trained_at']}")
    for row in summary["size_model_results"]:
        print("-" * 72)
        print(f"model_name: {row['model_name']}")
        print(f"trained: {row['trained']}")
        print(f"rows: {row['rows']}")
        print(f"cv_mae: {_fmt(row['cv_mae'])}")
        print(f"cv_median_ae: {_fmt(row['cv_median_ae'])}")
        print(f"model_path: {row['model_path']}")
        if row.get('note'):
            print(f"note: {row['note']}")


if __name__ == "__main__":
    main()
