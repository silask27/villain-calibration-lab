from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

INPUT_DIR = PROJECT_ROOT / "data" / "size_model_eval_experimental"


def _summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols):
        key_values = list(keys) if isinstance(keys, tuple) else [keys]
        record = {col: key_values[idx] for idx, col in enumerate(group_cols)}
        record.update({
            "rows": int(len(g)),
            "mae": float(pd.to_numeric(g["abs_error"], errors="coerce").mean()),
            "median_ae": float(pd.to_numeric(g["abs_error"], errors="coerce").median()),
            "rmse": float(np.sqrt(pd.to_numeric(g["sq_error"], errors="coerce").mean())),
        })
        rows.append(record)
    return pd.DataFrame(rows)



def main() -> None:
    files = sorted(INPUT_DIR.glob("*_predictions.csv"))
    if not files:
        raise SystemExit("No experimental size-model predictions CSV found.")
    path = files[-1]
    df = pd.read_csv(path)
    overall = _summary(df, ["size_model"])
    print("=" * 72)
    print("Experimental Size Model Evaluation")
    print("=" * 72)
    print(f"Input CSV: {path}")
    for _, row in overall.iterrows():
        print(f"{row['size_model']}: rows={int(row['rows'])} mae={row['mae']:.4f} median_ae={row['median_ae']:.4f} rmse={row['rmse']:.4f}")


if __name__ == "__main__":
    main()
