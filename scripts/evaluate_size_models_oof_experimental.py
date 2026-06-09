from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from lab.db import CalibrationDB
from lab.size_trainer_experimental import _build_dataframe, _make_regressor, _prepare_design_matrices
from lab.trainer import TrainingRow, load_training_rows

OUTPUT_DIR = PROJECT_ROOT / "data" / "size_model_eval_experimental"
SIZE_MODEL_SPECS = [
    {"model_kind": "open_bet", "model_name": "open_bet_size_model_experimental", "node": "open_action", "action": "b", "target_name": "size_pct_pot", "target_attr": "size_pct_pot"},
    {"model_kind": "raise_vs_bet", "model_name": "raise_vs_bet_size_model_experimental", "node": "facing_bet", "action": "r", "target_name": "raise_multiple_vs_facing", "target_attr": "raise_multiple_vs_facing"},
    {"model_kind": "reraise_vs_raise", "model_name": "reraise_vs_raise_size_model_experimental", "node": "facing_raise", "action": "r", "target_name": "reraise_multiple_vs_facing", "target_attr": "reraise_multiple_vs_facing"},
]


def _select_rows(rows: list[TrainingRow], spec: dict[str, str]) -> list[TrainingRow]:
    target_attr = spec["target_attr"]
    return [row for row in rows if row.node == spec["node"] and row.action == spec["action"] and getattr(row, target_attr) is not None]



def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OOF predictions for experimental size models.")
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{args.output_prefix}_predictions.csv"
    rows = load_training_rows(CalibrationDB())
    records: list[dict[str, object]] = []

    for spec in SIZE_MODEL_SPECS:
        selected = _select_rows(rows, spec)
        if len(selected) < 3:
            continue
        X_raw, cat_cols = _build_dataframe(selected, model_kind=spec["model_kind"])
        y = np.asarray([float(getattr(r, spec["target_attr"])) for r in selected], dtype=float)
        splitter = KFold(n_splits=min(5, len(selected)), shuffle=True, random_state=42)
        for train_idx, test_idx in splitter.split(X_raw):
            X_train_raw = X_raw.iloc[train_idx].copy()
            X_test_raw = X_raw.iloc[test_idx].copy()
            X_train, X_test, _ = _prepare_design_matrices(X_train_raw, X_test_raw, categorical_columns=cat_cols)
            model = _make_regressor()
            model.fit(X_train, y[train_idx])
            pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
            for idx_local, pred_value, true_value in zip(test_idx, pred, y[test_idx]):
                row = selected[int(idx_local)]
                records.append({
                    "spot_id": row.spot_id,
                    "size_model": spec["model_name"],
                    "model_kind": spec["model_kind"],
                    "target_name": spec["target_name"],
                    "node": row.node,
                    "villain_type": row.features.get("villain_type"),
                    "street": row.features.get("street"),
                    "scenario_id": row.features.get("scenario_id"),
                    "true_target": float(true_value),
                    "pred_target": float(pred_value),
                    "abs_error": float(abs(float(pred_value) - float(true_value))),
                    "sq_error": float((float(pred_value) - float(true_value)) ** 2),
                })

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"Wrote {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
