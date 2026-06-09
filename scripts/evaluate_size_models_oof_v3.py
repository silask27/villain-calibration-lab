from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from lab.db import CalibrationDB
from lab.model_inference import clip_open_bet_pct_pot, clip_raise_multiple, clip_reraise_multiple
from lab.size_trainer_v3 import (
    RANDOM_SEED,
    SIZE_MODEL_SPECS_V3,
    SUMMARY_PATH,
    _build_dataframe,
    _candidate_defs_for_model_kind,
    _inverse_transform_target,
    _make_regressor,
    _select_rows,
    _transform_target,
)
from lab.trainer import load_training_rows

OUTPUT_DIR = PROJECT_ROOT / "data" / "size_model_eval_v3"


def _clip_prediction(value: float, *, model_kind: str) -> float:
    if model_kind == "open_bet":
        return clip_open_bet_pct_pot(value)
    if model_kind == "raise_vs_bet":
        return clip_raise_multiple(value)
    if model_kind == "reraise_vs_raise":
        return clip_reraise_multiple(value)
    return float(value)


def _resolve_candidate(summary_row: dict[str, object], spec: dict[str, str]) -> dict[str, object] | None:
    selected_name = summary_row.get("selected_candidate")
    if not selected_name:
        return None
    candidates = {candidate["candidate_name"]: candidate for candidate in _candidate_defs_for_model_kind(spec["model_kind"])}
    candidate = candidates.get(str(selected_name))
    if candidate is None:
        return None
    return dict(candidate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OOF predictions for size model v3.")
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    if not SUMMARY_PATH.exists():
        raise SystemExit("Missing training_summary_size_v3.json. Run scripts/train_size_models_v3.py first.")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary_rows_by_model = {row["model_name"]: row for row in summary.get("size_model_results", [])}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{args.output_prefix}_predictions.csv"
    rows = load_training_rows(CalibrationDB())
    records: list[dict[str, object]] = []
    for spec in SIZE_MODEL_SPECS_V3:
        selected_rows = _select_rows(rows, spec)
        if len(selected_rows) < 3:
            continue
        candidate = _resolve_candidate(summary_rows_by_model.get(spec["model_name"], {}), spec)
        if candidate is None:
            continue
        X, cat_cols = _build_dataframe(selected_rows, model_kind=spec["model_kind"], feature_space=str(candidate["feature_space"]))
        y_raw = np.asarray([float(getattr(row, spec["target_attr"])) for row in selected_rows], dtype=float)
        y_trainable = _transform_target(y_raw, str(candidate["transform"]))
        splitter = KFold(n_splits=min(5, len(selected_rows)), shuffle=True, random_state=RANDOM_SEED)
        for train_idx, test_idx in splitter.split(X):
            model = _make_regressor(candidate)
            model.fit(X.iloc[train_idx], y_trainable[train_idx], cat_features=cat_cols)
            pred_transformed = np.asarray(model.predict(X.iloc[test_idx]), dtype=float).reshape(-1)
            pred = _inverse_transform_target(pred_transformed, str(candidate["transform"]))
            pred = np.asarray([_clip_prediction(float(value), model_kind=spec["model_kind"]) for value in pred], dtype=float)
            truth = y_raw[test_idx]
            for idx_local, pred_value, true_value in zip(test_idx, pred, truth):
                row = selected_rows[int(idx_local)]
                records.append({
                    "spot_id": row.spot_id,
                    "size_model": spec["model_name"],
                    "model_kind": spec["model_kind"],
                    "target_name": spec["target_name"],
                    "node": row.node,
                    "villain_type": row.features.get("villain_type"),
                    "street": row.features.get("street"),
                    "scenario_id": row.features.get("scenario_id"),
                    "selected_candidate": candidate["candidate_name"],
                    "feature_space": candidate["feature_space"],
                    "target_transform": candidate["transform"],
                    "loss_function": candidate["loss_function"],
                    "true_target": float(true_value),
                    "pred_target": float(pred_value),
                    "abs_error": float(abs(float(pred_value) - float(true_value))),
                    "sq_error": float((float(pred_value) - float(true_value)) ** 2),
                })
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print("=" * 72)
    print("Generating Size Model V3 OOF Predictions")
    print("=" * 72)
    print(f"Output CSV:   {output_path}")
    print(f"Rows written: {len(df)}")
    if not df.empty:
        print(f"Model coverage: {df['size_model'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
