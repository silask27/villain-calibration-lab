# File: scripts/evaluate_models_oof.py
# Purpose: Generate honest out-of-fold (OOF) predictions for every labeled spot
# in calibration.db using the current CatBoost model setup.
#
# Why this exists:
# - the saved models in data/trained_models/ are fit on all available data
# - running those on the same rows is NOT an honest evaluation
# - this script retrains inside CV folds and predicts only on held-out rows
#
# Output:
#   data/model_eval_predictions.csv
#
# The CSV contains, per labeled row:
# - raw metadata for slicing / analysis
# - true action / size targets
# - OOF action probabilities
# - OOF predicted action
# - OOF size predictions where applicable
#
# Run with:
#   python3 scripts/evaluate_models_oof.py

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python3 scripts/evaluate_models_oof.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.trainer import (
    RANDOM_SEED,
    _build_dataframe,
    _make_classifier,
    _make_regressor,
    load_training_rows,
)

try:
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold, StratifiedKFold
except ImportError as exc:
    raise ImportError(
        "scripts/evaluate_models_oof.py requires pandas, scikit-learn, and numpy."
    ) from exc


OUTPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions.csv"


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _safe_prob_for_label(classes: list[str], probs: np.ndarray, label: str) -> np.ndarray:
    if label not in classes:
        return np.zeros(len(probs), dtype=float)
    idx = classes.index(label)
    return probs[:, idx].astype(float)


def _binary_oof_splits(y: list[str]) -> StratifiedKFold:
    counts = Counter(y)
    min_class_count = min(counts.values())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("Need at least 2 rows in each class for OOF classification.")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)


def _regression_oof_splits(n_rows: int) -> KFold:
    n_splits = min(5, n_rows)
    if n_splits < 3:
        raise ValueError("Need at least 3 rows for OOF regression.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)


def _clip_open_bet_pct_pot(value: float) -> float:
    return float(np.clip(value, 0.25, 2.00))


def _clip_raise_multiple(value: float) -> float:
    return float(np.clip(value, 2.00, 7.00))


def _base_record_from_row(row) -> dict[str, object]:
    f = row.features
    return {
        "spot_id": row.spot_id,
        "feature_version": row.feature_version,
        "node": row.node,
        "true_action": row.action,
        "true_size_raw": row.size_raw,
        "true_size_pct_pot": row.size_pct_pot,
        "true_raise_multiple_vs_facing": row.raise_multiple_vs_facing,
        "villain_type": f["villain_type"],
        "scenario_id": f["scenario_id"],
        "street": f["street"],
        "open_action_type": f["open_action_type"],
        "villain_is_ip": f["villain_is_ip"],
        "pot_size": f["pot_size"],
        "effective_stack_size": f["effective_stack_size"],
        "spr": f["spr"],
        "facing_size_raw": f["facing_size_raw"],
        "facing_size_pct_pot": f["facing_size_pct_pot"],
        "facing_size_pct_stack": f["facing_size_pct_stack"],
        "hand_equity": f["hand_equity"],
        "hand_subgroup": f["hand_subgroup"],
        "previous_action_summary": f["previous_action_summary"],
        "current_aggressor": f["current_aggressor"],
        "previous_street_villain_last_action": f["previous_street_villain_last_action"],
        "hero_prev_street_last_action_type": f["hero_prev_street_last_action_type"],
        "hero_prev_street_last_aggressive_size_pct_pot": f["hero_prev_street_last_aggressive_size_pct_pot"],
        "hero_prev_street_total_investment_pct_pot": f["hero_prev_street_total_investment_pct_pot"],
        "hero_prev_street_called_raise": f["hero_prev_street_called_raise"],
        "previous_street_ended_aggressive": f["previous_street_ended_aggressive"],
        "opponent_perceived_strength": f["opponent_perceived_strength"],
        "board_high_card_bucket": f["board_high_card_bucket"],
        "board_paired": f["board_paired"],
        "board_rainbow": f["board_rainbow"],
        "board_monotone": f["board_monotone"],
        "board_two_tone": f["board_two_tone"],
        "board_flush_completed": f["board_flush_completed"],
        "board_straight_completed": f["board_straight_completed"],
        "board_connected": f["board_connected"],
        "vulnerability_score": f["vulnerability_score"],
        # Action prediction outputs
        "p_x": np.nan,
        "p_b": np.nan,
        "p_f": np.nan,
        "p_c": np.nan,
        "p_r": np.nan,
        "p_continue": np.nan,
        "p_raise_given_continue": np.nan,
        "p_reraise_given_continue": np.nan,
        "pred_action": None,
        "pred_action_confidence": np.nan,
        # Size prediction outputs
        "pred_open_bet_size_pct_pot": np.nan,
        "pred_open_bet_size_raw": np.nan,
        "pred_raise_multiple_vs_facing": np.nan,
        "pred_raise_to_raw": np.nan,
    }


def _assign_pred_action(record: dict[str, object], *, labels: list[str], probs: list[float]) -> None:
    best_idx = int(np.argmax(np.array(probs, dtype=float)))
    record["pred_action"] = labels[best_idx]
    record["pred_action_confidence"] = float(probs[best_idx])


def _run_open_action_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_rows = [row for row in rows if row.node == "open_action"]
    X, cat_cols = _build_dataframe(selected_rows, node="open_action")
    y = [row.action for row in selected_rows]
    y_arr = np.array(y)

    splitter = _binary_oof_splits(y)

    for train_idx, test_idx in splitter.split(X, y_arr):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y_arr[train_idx]

        model = _make_classifier()
        model.fit(X_train, y_train, cat_features=cat_cols)

        probs = np.asarray(model.predict_proba(X_test), dtype=float)
        classes = list(model.classes_)

        p_x = _safe_prob_for_label(classes, probs, "x")
        p_b = _safe_prob_for_label(classes, probs, "b")

        for local_i, row_idx in enumerate(test_idx):
            row = selected_rows[int(row_idx)]
            record = records_by_spot_id[row.spot_id]
            record["p_x"] = float(p_x[local_i])
            record["p_b"] = float(p_b[local_i])
            _assign_pred_action(
                record,
                labels=["x", "b"],
                probs=[float(p_x[local_i]), float(p_b[local_i])],
            )


def _fit_stage2_or_fallback(train_rows: list, *, node: str, positive_label: str) -> tuple[object, float]:
    """
    Returns:
      (trained_model_or_None, positive_rate_fallback)

    If stage-2 training data becomes too sparse in a fold, we fall back to the
    empirical positive rate from the stage-2 train rows.
    """
    if not train_rows:
        return None, 0.0

    y = [row.action for row in train_rows]
    counts = Counter(y)
    positive_rate = float(sum(1 for value in y if value == positive_label) / len(y))

    if len(counts) < 2 or min(counts.values()) < 2:
        return None, positive_rate

    X_train, cat_cols = _build_dataframe(train_rows, node=node)
    model = _make_classifier()
    model.fit(X_train, np.array(y), cat_features=cat_cols)
    return (model, cat_cols), positive_rate


def _predict_stage2_probs(
    fitted_stage2: object,
    *,
    fallback_positive_rate: float,
    test_rows: list,
    node: str,
    positive_label: str,
    negative_label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      (p_negative, p_positive)
    """
    n = len(test_rows)

    if fitted_stage2 is None:
        p_positive = np.full(n, fallback_positive_rate, dtype=float)
        p_negative = 1.0 - p_positive
        return p_negative, p_positive

    model, cat_cols = fitted_stage2
    X_test, _ = _build_dataframe(test_rows, node=node)
    probs = np.asarray(model.predict_proba(X_test), dtype=float)
    classes = list(model.classes_)

    p_negative = _safe_prob_for_label(classes, probs, negative_label)
    p_positive = _safe_prob_for_label(classes, probs, positive_label)
    return p_negative, p_positive


def _run_facing_bet_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_rows = [row for row in rows if row.node == "facing_bet"]
    X, cat_cols = _build_dataframe(selected_rows, node="facing_bet")
    y_stage1 = ["f" if row.action == "f" else "continue" for row in selected_rows]
    y_stage1_arr = np.array(y_stage1)

    splitter = _binary_oof_splits(y_stage1)

    for train_idx, test_idx in splitter.split(X, y_stage1_arr):
        train_rows = [selected_rows[int(i)] for i in train_idx]
        test_rows = [selected_rows[int(i)] for i in test_idx]

        # Stage 1: fold vs continue
        X_train_stage1 = X.iloc[train_idx].copy()
        X_test_stage1 = X.iloc[test_idx].copy()
        y_train_stage1 = y_stage1_arr[train_idx]

        stage1_model = _make_classifier()
        stage1_model.fit(X_train_stage1, y_train_stage1, cat_features=cat_cols)

        stage1_probs = np.asarray(stage1_model.predict_proba(X_test_stage1), dtype=float)
        stage1_classes = list(stage1_model.classes_)
        p_f = _safe_prob_for_label(stage1_classes, stage1_probs, "f")
        p_continue = _safe_prob_for_label(stage1_classes, stage1_probs, "continue")

        # Stage 2: among continue rows, call vs raise
        stage2_train_rows = [row for row in train_rows if row.action in {"c", "r"}]
        fitted_stage2, fallback_raise_rate = _fit_stage2_or_fallback(
            stage2_train_rows,
            node="facing_bet",
            positive_label="r",
        )
        p_c_given_continue, p_r_given_continue = _predict_stage2_probs(
            fitted_stage2,
            fallback_positive_rate=fallback_raise_rate,
            test_rows=test_rows,
            node="facing_bet",
            positive_label="r",
            negative_label="c",
        )

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        for local_i, row in enumerate(test_rows):
            record = records_by_spot_id[row.spot_id]
            record["p_f"] = float(p_f[local_i])
            record["p_c"] = float(p_c[local_i])
            record["p_r"] = float(p_r[local_i])
            record["p_continue"] = float(p_continue[local_i])
            record["p_raise_given_continue"] = float(p_r_given_continue[local_i])
            _assign_pred_action(
                record,
                labels=["f", "c", "r"],
                probs=[float(p_f[local_i]), float(p_c[local_i]), float(p_r[local_i])],
            )


def _run_facing_raise_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_rows = [row for row in rows if row.node == "facing_raise"]
    X, cat_cols = _build_dataframe(selected_rows, node="facing_raise")
    y_stage1 = ["f" if row.action == "f" else "continue" for row in selected_rows]
    y_stage1_arr = np.array(y_stage1)

    splitter = _binary_oof_splits(y_stage1)

    for train_idx, test_idx in splitter.split(X, y_stage1_arr):
        train_rows = [selected_rows[int(i)] for i in train_idx]
        test_rows = [selected_rows[int(i)] for i in test_idx]

        # Stage 1: fold vs continue
        X_train_stage1 = X.iloc[train_idx].copy()
        X_test_stage1 = X.iloc[test_idx].copy()
        y_train_stage1 = y_stage1_arr[train_idx]

        stage1_model = _make_classifier()
        stage1_model.fit(X_train_stage1, y_train_stage1, cat_features=cat_cols)

        stage1_probs = np.asarray(stage1_model.predict_proba(X_test_stage1), dtype=float)
        stage1_classes = list(stage1_model.classes_)
        p_f = _safe_prob_for_label(stage1_classes, stage1_probs, "f")
        p_continue = _safe_prob_for_label(stage1_classes, stage1_probs, "continue")

        # Stage 2: among continue rows, call vs reraise
        stage2_train_rows = [row for row in train_rows if row.action in {"c", "r"}]
        fitted_stage2, fallback_reraise_rate = _fit_stage2_or_fallback(
            stage2_train_rows,
            node="facing_raise",
            positive_label="r",
        )
        p_c_given_continue, p_r_given_continue = _predict_stage2_probs(
            fitted_stage2,
            fallback_positive_rate=fallback_reraise_rate,
            test_rows=test_rows,
            node="facing_raise",
            positive_label="r",
            negative_label="c",
        )

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        for local_i, row in enumerate(test_rows):
            record = records_by_spot_id[row.spot_id]
            record["p_f"] = float(p_f[local_i])
            record["p_c"] = float(p_c[local_i])
            record["p_r"] = float(p_r[local_i])
            record["p_continue"] = float(p_continue[local_i])
            record["p_reraise_given_continue"] = float(p_r_given_continue[local_i])
            _assign_pred_action(
                record,
                labels=["f", "c", "r"],
                probs=[float(p_f[local_i]), float(p_c[local_i]), float(p_r[local_i])],
            )


def _run_open_bet_size_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_rows = [
        row for row in rows
        if row.node == "open_action"
        and row.action == "b"
        and row.size_pct_pot is not None
    ]
    if len(selected_rows) < 3:
        return

    X, cat_cols = _build_dataframe(selected_rows, node="open_action")
    y = np.array([float(row.size_pct_pot) for row in selected_rows], dtype=float)
    splitter = _regression_oof_splits(len(selected_rows))

    for train_idx, test_idx in splitter.split(X):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]

        model = _make_regressor()
        model.fit(X_train, y_train, cat_features=cat_cols)

        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        preds = np.array([_clip_open_bet_pct_pot(value) for value in preds], dtype=float)

        for local_i, row_idx in enumerate(test_idx):
            row = selected_rows[int(row_idx)]
            record = records_by_spot_id[row.spot_id]
            pred_pct = float(preds[local_i])
            record["pred_open_bet_size_pct_pot"] = pred_pct
            record["pred_open_bet_size_raw"] = float(pred_pct * float(record["pot_size"]))


def _run_raise_vs_bet_size_oof(records_by_spot_id: dict[str, dict[str, object]], rows: list) -> None:
    selected_rows = [
        row for row in rows
        if row.node == "facing_bet"
        and row.action == "r"
        and row.raise_multiple_vs_facing is not None
    ]
    if len(selected_rows) < 3:
        return

    X, cat_cols = _build_dataframe(selected_rows, node="facing_bet")
    y = np.array([float(row.raise_multiple_vs_facing) for row in selected_rows], dtype=float)
    splitter = _regression_oof_splits(len(selected_rows))

    for train_idx, test_idx in splitter.split(X):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]

        model = _make_regressor()
        model.fit(X_train, y_train, cat_features=cat_cols)

        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        preds = np.array([_clip_raise_multiple(value) for value in preds], dtype=float)

        for local_i, row_idx in enumerate(test_idx):
            row = selected_rows[int(row_idx)]
            record = records_by_spot_id[row.spot_id]
            pred_mult = float(preds[local_i])
            record["pred_raise_multiple_vs_facing"] = pred_mult
            record["pred_raise_to_raw"] = float(pred_mult * float(record["facing_size_raw"]))


def main() -> None:
    db = CalibrationDB()
    rows = load_training_rows(db=db)

    _print_header("Generating Out-of-Fold Model Evaluation Predictions")
    print(f"DB path:               {db.db_path}")
    print(f"Labeled rows loaded:   {len(rows)}")
    print()

    if not rows:
        print("No labeled rows found.")
        return

    records_by_spot_id: dict[str, dict[str, object]] = {
        row.spot_id: _base_record_from_row(row)
        for row in rows
    }

    _run_open_action_oof(records_by_spot_id, rows)
    _run_facing_bet_oof(records_by_spot_id, rows)
    _run_facing_raise_oof(records_by_spot_id, rows)
    _run_open_bet_size_oof(records_by_spot_id, rows)
    _run_raise_vs_bet_size_oof(records_by_spot_id, rows)

    frame = pd.DataFrame(list(records_by_spot_id.values()))
    frame = frame.sort_values(by=["node", "street", "villain_type", "scenario_id", "spot_id"]).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False)

    print(f"Output CSV:            {OUTPUT_PATH}")
    print(f"Rows written:          {len(frame)}")
    print()

    print("Prediction coverage:")
    print(f"  open_action rows with p_x/p_b:              {int(frame['p_b'].notna().sum())}")
    print(f"  facing rows with p_f/p_c/p_r:               {int(frame['p_f'].notna().sum())}")
    print(f"  rows with pred_action:                      {int(frame['pred_action'].notna().sum())}")
    print(f"  open bet rows with OOF size prediction:     {int(frame['pred_open_bet_size_pct_pot'].notna().sum())}")
    print(f"  raise-vs-bet rows with OOF size prediction: {int(frame['pred_raise_multiple_vs_facing'].notna().sum())}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()