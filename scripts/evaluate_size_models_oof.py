from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.size_model_features import build_size_feature_dict, categorical_columns_for_size_model, feature_columns_for_size_model, feature_weights_for_size_model
from lab.trainer import RANDOM_SEED, TrainingRow, _make_regressor, load_training_rows

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUTPUT_DIR = PROJECT_ROOT / "data" / "size_model_eval"

SIZE_MODEL_SPECS = [
    {
        "model_kind": "open_bet",
        "model_name": "open_bet_size_model",
        "node": "open_action",
        "action": "b",
        "target_name": "size_pct_pot",
        "target_attr": "size_pct_pot",
    },
    {
        "model_kind": "raise_vs_bet",
        "model_name": "raise_vs_bet_size_model",
        "node": "facing_bet",
        "action": "r",
        "target_name": "raise_multiple_vs_facing",
        "target_attr": "raise_multiple_vs_facing",
    },
    {
        "model_kind": "reraise_vs_raise",
        "model_name": "reraise_vs_raise_size_model",
        "node": "facing_raise",
        "action": "r",
        "target_name": "reraise_multiple_vs_facing",
        "target_attr": "reraise_multiple_vs_facing",
    },
]


def _build_dataframe(rows: list[TrainingRow], *, model_kind: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_size_model(model_kind)
    categorical_columns = categorical_columns_for_size_model(model_kind)
    payload = []
    for row in rows:
        source = build_size_feature_dict(row.features, model_kind)
        item = {}
        for col in feature_columns:
            value = source.get(col)
            if isinstance(value, bool):
                value = int(value)
            if col in categorical_columns:
                item[col] = "NA" if value is None else str(value)
            else:
                item[col] = value
        payload.append(item)
    return pd.DataFrame(payload, columns=feature_columns), categorical_columns


def _select_rows(rows: list[TrainingRow], spec: dict[str, str]) -> list[TrainingRow]:
    target_attr = spec["target_attr"]
    return [
        row for row in rows
        if row.node == spec["node"]
        and row.action == spec["action"]
        and getattr(row, target_attr) is not None
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OOF predictions for shared size models.")
    parser.add_argument("--output-prefix", required=True, help="Cycle or run prefix, e.g. cycle_2")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{args.output_prefix}_predictions.csv"

    rows = load_training_rows(CalibrationDB())
    records: list[dict[str, object]] = []

    for spec in SIZE_MODEL_SPECS:
        selected = _select_rows(rows, spec)
        if len(selected) < 3:
            continue

        X, cat_cols = _build_dataframe(selected, model_kind=spec["model_kind"])
        y = np.asarray([float(getattr(r, spec["target_attr"])) for r in selected], dtype=float)
        n_splits = min(5, len(selected))
        if n_splits < 3:
            continue
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

        for train_idx, test_idx in splitter.split(X):
            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_train = y[train_idx]
            y_test = y[test_idx]
            feature_weights = feature_weights_for_size_model(spec["model_kind"])
            model = _make_regressor(feature_weights=feature_weights)
            model.fit(X_train, y_train, cat_features=cat_cols)
            pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
            for idx_local, pred_value, true_value in zip(test_idx, pred, y_test):
                row = selected[int(idx_local)]
                records.append(
                    {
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
                    }
                )

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print("=" * 72)
    print("Generating Shared Size Model OOF Predictions")
    print("=" * 72)
    print(f"Output CSV:            {output_path}")
    print(f"Rows written:          {len(df)}")
    if not df.empty:
        print(f"Model coverage:        {df['size_model'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
