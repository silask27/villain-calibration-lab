from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from lab.trainer_v2 import RANDOM_SEED_V2, _build_dataframe, _make_classifier_v2, load_action_training_rows_v2

OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v2.csv"


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _rng_for_spot(spot_id: str, *, salt: str) -> np.random.Generator:
    raw = f"{salt}:{spot_id}".encode("utf-8")
    seed = int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**63 - 1)
    return np.random.default_rng(seed)


def _normalize(probs: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(v)) for v in probs.values()))
    if total <= 0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: max(0.0, float(v)) / total for k, v in probs.items()}


def _sample(spot_id: str, probs: dict[str, float]) -> str:
    norm = _normalize(probs)
    labels = list(norm.keys())
    arr = np.array([norm[k] for k in labels], dtype=float)
    rng = _rng_for_spot(spot_id, salt="v2_oof_sample")
    idx = int(rng.choice(len(labels), p=arr))
    return labels[idx]


def _safe_cross_entropy(true_probs: list[float], pred_probs: list[float]) -> float:
    pred = np.clip(np.array(pred_probs, dtype=float), 1e-6, 1.0)
    pred = pred / pred.sum()
    true_arr = np.array(true_probs, dtype=float)
    return float(-(true_arr * np.log(pred)).sum())


def _base_record_from_row(row) -> dict[str, object]:
    f = row.features
    record = {
        "spot_id": row.spot_id,
        "feature_version": row.feature_version,
        "node": row.node,
        "true_action": row.action,
        "villain_type": row.villain_type,
        "scenario_id": row.scenario_id,
        "street": row.street,
        "labeling_mode": row.labeling_mode,
        "label_p_x": np.nan,
        "label_p_b": np.nan,
        "label_p_f": np.nan,
        "label_p_c": np.nan,
        "label_p_r": np.nan,
        "p_x": np.nan,
        "p_b": np.nan,
        "p_f": np.nan,
        "p_c": np.nan,
        "p_r": np.nan,
        "p_continue": np.nan,
        "p_raise_given_continue": np.nan,
        "p_reraise_given_continue": np.nan,
        "pred_top_action": None,
        "pred_action": None,
        "pred_action_confidence": np.nan,
        "selection_mode": "raw_weighted_sample",
        "avg_prob_abs_error": np.nan,
        "soft_cross_entropy": np.nan,
        "soft_brier": np.nan,
    }
    for action, value in row.action_distribution.items():
        record[f"label_p_{action}"] = float(value)
    return record


def _assign_metrics(record: dict[str, object], labels: list[str], pred_probs: list[float]) -> None:
    true_probs = [float(record.get(f"label_p_{label}") or 0.0) for label in labels]
    pred_arr = np.array(pred_probs, dtype=float)
    pred_arr = np.clip(pred_arr, 0.0, 1.0)
    total = float(pred_arr.sum())
    if total <= 0:
        pred_arr = np.full(len(pred_arr), 1.0 / len(pred_arr), dtype=float)
    else:
        pred_arr = pred_arr / total
    pred_map = {label: float(pred_arr[idx]) for idx, label in enumerate(labels)}
    best_idx = int(np.argmax(pred_arr))
    record["pred_top_action"] = labels[best_idx]
    record["pred_action"] = _sample(str(record["spot_id"]), pred_map)
    record["pred_action_confidence"] = float(pred_arr[best_idx])
    record["avg_prob_abs_error"] = float(np.mean(np.abs(np.array(true_probs) - pred_arr)))
    record["soft_cross_entropy"] = _safe_cross_entropy(true_probs, pred_probs)
    record["soft_brier"] = float(np.mean((np.array(true_probs) - pred_arr) ** 2))


def _oof_splits(y: list[str]) -> StratifiedKFold:
    counts = pd.Series(y).value_counts().to_dict()
    min_class = min(counts.values())
    n_splits = min(5, min_class)
    if n_splits < 2:
        raise ValueError("Need at least 2 examples in each class for V2 OOF.")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED_V2)


def _run_open_action_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_all = [row for row in rows if row.node == "open_action"]
    eval_rows = [row for row in selected_all if row.labeling_mode == "distribution"]
    if len(eval_rows) < 3:
        return
    eval_labels = [row.action for row in eval_rows]
    splitter = _oof_splits(eval_labels)
    eval_spot_ids = [row.spot_id for row in eval_rows]
    for train_eval_idx, test_eval_idx in splitter.split(np.zeros(len(eval_rows)), eval_labels):
        train_eval_spot_ids = {eval_spot_ids[int(i)] for i in train_eval_idx}
        train_rows = [row for row in selected_all if row.labeling_mode != "distribution" or row.spot_id in train_eval_spot_ids]
        test_rows = [eval_rows[int(i)] for i in test_eval_idx]
        X_train, cat_cols = _build_dataframe(train_rows, node="open_action")
        y_train = np.array([row.action for row in train_rows])
        X_test, _ = _build_dataframe(test_rows, node="open_action")
        model = _make_classifier_v2()
        model.fit(X_train, y_train, cat_features=cat_cols)
        probs = np.asarray(model.predict_proba(X_test), dtype=float)
        classes = list(model.classes_)
        for row, pred in zip(test_rows, probs):
            record = records_by_spot_id[row.spot_id]
            p_x = float(pred[classes.index("x")]) if "x" in classes else 0.0
            p_b = float(pred[classes.index("b")]) if "b" in classes else 0.0
            record["p_x"] = p_x
            record["p_b"] = p_b
            _assign_metrics(record, ["x", "b"], [p_x, p_b])


def _run_facing_node_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list, *, node: str, positive_label: str, stage2_col_name: str) -> None:
    selected_all = [row for row in rows if row.node == node]
    eval_rows = [row for row in selected_all if row.labeling_mode == "distribution"]
    if len(eval_rows) < 3:
        return
    eval_labels = [row.action for row in eval_rows]
    splitter = _oof_splits(eval_labels)
    eval_spot_ids = [row.spot_id for row in eval_rows]
    for train_eval_idx, test_eval_idx in splitter.split(np.zeros(len(eval_rows)), eval_labels):
        train_eval_spot_ids = {eval_spot_ids[int(i)] for i in train_eval_idx}
        train_stage1_rows = [row for row in selected_all if row.labeling_mode != "distribution" or row.spot_id in train_eval_spot_ids]
        test_rows = [eval_rows[int(i)] for i in test_eval_idx]

        X1_train, cat_cols = _build_dataframe(train_stage1_rows, node=node)
        y1_train = np.array(["f" if row.action == "f" else "continue" for row in train_stage1_rows])
        X_test, _ = _build_dataframe(test_rows, node=node)
        stage1 = _make_classifier_v2()
        stage1.fit(X1_train, y1_train, cat_features=cat_cols)
        stage1_probs = np.asarray(stage1.predict_proba(X_test), dtype=float)
        stage1_classes = list(stage1.classes_)

        train_stage2_rows = [row for row in train_stage1_rows if row.action in {"c", "r"}]
        X2_train, cat_cols2 = _build_dataframe(train_stage2_rows, node=node)
        y2_train = np.array([row.action for row in train_stage2_rows])
        stage2 = _make_classifier_v2()
        stage2.fit(X2_train, y2_train, cat_features=cat_cols2)
        stage2_probs = np.asarray(stage2.predict_proba(X_test), dtype=float)
        stage2_classes = list(stage2.classes_)

        for idx, row in enumerate(test_rows):
            record = records_by_spot_id[row.spot_id]
            p_f = float(stage1_probs[idx, stage1_classes.index("f")]) if "f" in stage1_classes else 0.0
            p_continue = float(stage1_probs[idx, stage1_classes.index("continue")]) if "continue" in stage1_classes else 0.0
            p_rgc = float(stage2_probs[idx, stage2_classes.index("r")]) if "r" in stage2_classes else 0.0
            p_cgc = float(stage2_probs[idx, stage2_classes.index("c")]) if "c" in stage2_classes else 0.0
            p_c = p_continue * p_cgc
            p_r = p_continue * p_rgc
            norm = _normalize({"f": p_f, "c": p_c, "r": p_r})
            record["p_f"] = norm["f"]
            record["p_c"] = norm["c"]
            record["p_r"] = norm["r"]
            record["p_continue"] = p_continue
            record[stage2_col_name] = p_rgc
            _assign_metrics(record, ["f", "c", "r"], [norm["f"], norm["c"], norm["r"]])


def main() -> None:
    rows = load_action_training_rows_v2()
    _print_header("Generating Honest OOF Model Evaluation Predictions V2")
    print(f"All labeled rows available for training: {len(rows)}")
    dist_rows = [row for row in rows if row.labeling_mode == "distribution"]
    print(f"Distribution rows used for honest evaluation: {len(dist_rows)}")
    print()
    if not dist_rows:
        print("No distribution-labeled rows found.")
        return

    records_by_spot_id = {row.spot_id: _base_record_from_row(row) for row in dist_rows}
    _run_open_action_oof(records_by_spot_id, rows)
    _run_facing_node_oof(records_by_spot_id, rows, node="facing_bet", positive_label="r", stage2_col_name="p_raise_given_continue")
    _run_facing_node_oof(records_by_spot_id, rows, node="facing_raise", positive_label="r", stage2_col_name="p_reraise_given_continue")

    frame = pd.DataFrame(list(records_by_spot_id.values()))
    frame = frame.sort_values(by=["node", "street", "villain_type", "scenario_id", "spot_id"]).reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False)

    print(f"Output CSV:            {OUTPUT_PATH}")
    print(f"Rows written:          {len(frame)}")
    print()
    print("Prediction coverage:")
    print(f"  open_action rows with p_x/p_b:              {int(frame['p_x'].notna().sum())}")
    print(f"  facing rows with p_f/p_c/p_r:               {int(frame['p_f'].notna().sum())}")
    print(f"  rows with pred_top_action:                  {int(frame['pred_top_action'].notna().sum())}")
    print(f"  rows with sampled pred_action:              {int(frame['pred_action'].notna().sum())}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
