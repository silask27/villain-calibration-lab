from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.size_trainer_v2 import train_all_size_models_v2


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
    print("Training Size Models V2")
    print("=" * 72)
    print(f"DB path: {db.db_path}")
    summary = train_all_size_models_v2(db=db)
    print(f"trained_at: {summary['trained_at']}")
    print(f"selection_rule: {summary['selection_rule']}")
    print(f"notes: {summary['notes']}")
    print("\nSize models:")
    for row in summary["size_model_results"]:
        print("-" * 72)
        print(f"model_name: {row['model_name']}")
        print(f"trained: {row['trained']}")
        print(f"rows: {row['rows']}")
        print(f"target: {row['target']}")
        print(f"selected_candidate: {row['selected_candidate']}")
        print(f"cv_folds: {row['cv_folds']}")
        print(f"cv_mae: {_fmt(row['cv_mae'])}")
        print(f"cv_median_ae: {_fmt(row['cv_median_ae'])}")
        print(f"cv_rmse: {_fmt(row['cv_rmse'])}")
        print(f"model_path: {row['model_path']}")
        if row.get('note'):
            print(f"note: {row['note']}")
        candidates = row.get('candidate_results') or []
        if candidates:
            print('candidate_leaderboard:')
            for cand in sorted(candidates, key=lambda c: (c['cv_mae'], c['cv_median_ae'], c['cv_rmse'])):
                print(
                    f"  - {cand['candidate_name']}: feature_space={cand['feature_space']} "
                    f"transform={cand['transform']} loss={cand['loss_function']} "
                    f"mae={_fmt(cand['cv_mae'])} median_ae={_fmt(cand['cv_median_ae'])} rmse={_fmt(cand['cv_rmse'])}"
                )
    print("\nArtifacts saved under data/trained_models_size_v2/")


if __name__ == "__main__":
    main()
