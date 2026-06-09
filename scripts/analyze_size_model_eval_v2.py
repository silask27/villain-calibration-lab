from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

INPUT_DIR = PROJECT_ROOT / "data" / "size_model_eval_v2"


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        value = float(value)
    except Exception:
        return str(value)
    if np.isnan(value):
        return "NA"
    return f"{value:.{digits}f}"



def _latest_predictions_csv() -> Path | None:
    files = sorted(INPUT_DIR.glob("*_predictions.csv"))
    return files[-1] if files else None



def _summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(group_cols) if group_cols else [((), df)]
    for keys, g in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = {col: keys[idx] for idx, col in enumerate(group_cols)}
        rec.update(
            {
                "rows": int(len(g)),
                "mae": float(pd.to_numeric(g["abs_error"], errors="coerce").mean()),
                "median_ae": float(pd.to_numeric(g["abs_error"], errors="coerce").median()),
                "rmse": float(np.sqrt(pd.to_numeric(g["sq_error"], errors="coerce").mean())),
                "p90_ae": float(pd.to_numeric(g["abs_error"], errors="coerce").quantile(0.90)),
            }
        )
        rows.append(rec)
    sort_cols = group_cols if group_cols else ["rows"]
    ascending = [True] * len(group_cols) if group_cols else [False]
    return pd.DataFrame(rows).sort_values(by=sort_cols, ascending=ascending).reset_index(drop=True)



def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze OOF evaluation for size models v2.")
    parser.add_argument("--predictions-csv", type=str, default=None)
    parser.add_argument("--output-prefix", type=str, default=None, help="Cycle prefix. Defaults to stem of predictions file.")
    args = parser.parse_args()

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = Path(args.predictions_csv) if args.predictions_csv else _latest_predictions_csv()
    if predictions_path is None or not predictions_path.exists():
        raise SystemExit("No size-model v2 predictions CSV found. Run scripts/evaluate_size_models_oof_v2.py first.")

    df = pd.read_csv(predictions_path)
    if df.empty:
        raise SystemExit(f"Predictions CSV is empty: {predictions_path}")

    prefix = args.output_prefix or predictions_path.stem.replace("_predictions", "")
    overall = _summary(df, ["size_model"])
    by_villain = _summary(df, ["size_model", "villain_type"])
    by_street = _summary(df, ["size_model", "street"])

    overall_path = INPUT_DIR / f"{prefix}_overall.csv"
    by_villain_path = INPUT_DIR / f"{prefix}_by_villain.csv"
    by_street_path = INPUT_DIR / f"{prefix}_by_street.csv"

    overall.to_csv(overall_path, index=False)
    by_villain.to_csv(by_villain_path, index=False)
    by_street.to_csv(by_street_path, index=False)

    print("=" * 72)
    print("Analyze Size Model V2 OOF Predictions")
    print("=" * 72)
    print(f"Input CSV:             {predictions_path}")
    print(f"Overall summary:       {overall_path}")
    print(f"By-villain summary:    {by_villain_path}")
    print(f"By-street summary:     {by_street_path}")
    print()
    for _, row in overall.iterrows():
        print(
            f"{row['size_model']}: rows={int(row['rows'])} mae={_fmt(row['mae'])} "
            f"median_ae={_fmt(row['median_ae'])} rmse={_fmt(row['rmse'])} p90_ae={_fmt(row['p90_ae'])}"
        )


if __name__ == "__main__":
    main()
