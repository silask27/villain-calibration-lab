from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.trainer_v3 import (
    RANDOM_SEED_V3,
    _build_dataframe,
    _clip_prob,
    _make_regressor_v3,
    _normalize_distribution,
    _stage2_rows,
    _target_for_model,
    load_training_rows_v3,
    PreparedTrainingRowV3,
)

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v3.csv"


def _fit_predict(
    *,
    train_rows: list[PreparedTrainingRowV3],
    test_rows: list[PreparedTrainingRowV3],
    node: str,
    model_name: str,
) -> np.ndarray:
    X_train, cat_cols = _build_dataframe(train_rows, node=node)
    X_test, _ = _build_dataframe(test_rows, node=node)
    y_train = np.asarray([_target_for_model(r, model_name=model_name) for r in train_rows], dtype=float)
    w_train = np.asarray([r.sample_weight for r in train_rows], dtype=float)
    model = _make_regressor_v3()
    model.fit(X_train, y_train, sample_weight=w_train, cat_features=cat_cols)
    pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
    return np.clip(pred, 0.0, 1.0)


def _record_open(row: PreparedTrainingRowV3, p_b: float) -> dict[str, object]:
    p_x = 1.0 - float(p_b)
    norm = _normalize_distribution({"x": p_x, "b": float(p_b)}, ("x", "b"))
    return {
        "spot_id": row.spot_id,
        "node": row.node,
        "villain_type": row.villain_type,
        "street": row.street,
        "scenario_id": row.scenario_id,
        "labeling_mode": row.labeling_mode,
        "true_p_x": row.target_distribution.get("x", 0.0),
        "true_p_b": row.target_distribution.get("b", 0.0),
        "true_p_f": np.nan,
        "true_p_c": np.nan,
        "true_p_r": np.nan,
        "pred_p_x": norm["x"],
        "pred_p_b": norm["b"],
        "pred_p_f": np.nan,
        "pred_p_c": np.nan,
        "pred_p_r": np.nan,
        "pred_top_action": "b" if norm["b"] >= norm["x"] else "x",
    }


def _record_facing(row: PreparedTrainingRowV3, p_continue: float, p_raise_given_continue: float) -> dict[str, object]:
    p_f = 1.0 - float(p_continue)
    p_r = float(p_continue) * float(p_raise_given_continue)
    p_c = float(max(0.0, p_continue - p_r))
    norm = _normalize_distribution({"f": p_f, "c": p_c, "r": p_r}, ("f", "c", "r"))
    return {
        "spot_id": row.spot_id,
        "node": row.node,
        "villain_type": row.villain_type,
        "street": row.street,
        "scenario_id": row.scenario_id,
        "labeling_mode": row.labeling_mode,
        "true_p_x": np.nan,
        "true_p_b": np.nan,
        "true_p_f": row.target_distribution.get("f", 0.0),
        "true_p_c": row.target_distribution.get("c", 0.0),
        "true_p_r": row.target_distribution.get("r", 0.0),
        "pred_p_x": np.nan,
        "pred_p_b": np.nan,
        "pred_p_f": norm["f"],
        "pred_p_c": norm["c"],
        "pred_p_r": norm["r"],
        "pred_top_action": max(norm, key=norm.get),
    }


def main() -> None:
    all_rows = load_training_rows_v3(CalibrationDB(), distribution_only=False)
    distribution_rows = [r for r in all_rows if r.is_distribution_label]
    records: list[dict[str, object]] = []

    for node in ["open_action", "facing_bet", "facing_raise"]:
        node_eval_rows = [r for r in distribution_rows if r.node == node]
        if len(node_eval_rows) < 3:
            continue
        splitter = KFold(n_splits=min(5, len(node_eval_rows)), shuffle=True, random_state=RANDOM_SEED_V3)
        for train_idx, test_idx in splitter.split(np.arange(len(node_eval_rows))):
            train_dist_rows = [node_eval_rows[int(i)] for i in train_idx]
            test_rows = [node_eval_rows[int(i)] for i in test_idx]
            train_spot_ids = {r.spot_id for r in train_dist_rows}
            hard_rows_same_node = [r for r in all_rows if r.node == node and not r.is_distribution_label]
            train_rows = train_dist_rows + hard_rows_same_node

            if node == "open_action":
                pred_b = _fit_predict(
                    train_rows=train_rows,
                    test_rows=test_rows,
                    node=node,
                    model_name="open_action_prob_model_v3",
                )
                for row, p_b in zip(test_rows, pred_b):
                    records.append(_record_open(row, float(p_b)))
                continue

            if node == "facing_bet":
                pred_continue = _fit_predict(
                    train_rows=train_rows,
                    test_rows=test_rows,
                    node=node,
                    model_name="facing_bet_continue_prob_model_v3",
                )
                stage2_train = _stage2_rows(train_rows, node=node)
                pred_rgc = _fit_predict(
                    train_rows=stage2_train,
                    test_rows=test_rows,
                    node=node,
                    model_name="facing_bet_raise_given_continue_prob_model_v3",
                )
                for row, p_cont, p_rgc in zip(test_rows, pred_continue, pred_rgc):
                    records.append(_record_facing(row, float(p_cont), float(p_rgc)))
                continue

            pred_continue = _fit_predict(
                train_rows=train_rows,
                test_rows=test_rows,
                node=node,
                model_name="facing_raise_continue_prob_model_v3",
            )
            stage2_train = _stage2_rows(train_rows, node=node)
            pred_rrgc = _fit_predict(
                train_rows=stage2_train,
                test_rows=test_rows,
                node=node,
                model_name="facing_raise_reraise_given_continue_prob_model_v3",
            )
            for row, p_cont, p_rrgc in zip(test_rows, pred_continue, pred_rrgc):
                records.append(_record_facing(row, float(p_cont), float(p_rrgc)))

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)
    print("=" * 72)
    print("Generating Out-of-Fold Model Evaluation Predictions V3")
    print("=" * 72)
    print(f"All labeled rows available for training: {len(all_rows)}")
    print(f"Distribution rows used for honest evaluation: {len(distribution_rows)}")
    print(f"Output CSV: {OUTPUT_PATH}")
    print(f"Rows written: {len(df)}")


if __name__ == "__main__":
    main()
