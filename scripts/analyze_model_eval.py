# File: scripts/analyze_model_eval.py
# Purpose: Read data/model_eval_predictions.csv and print a readable summary of
# honest out-of-fold model performance.
#
# This script reports:
# - overall action metrics by node
# - confusion matrices
# - confidence bucket performance
# - action slice metrics by villain_type and street
# - overall and sliced size-model error metrics
#
# Run with:
#   python3 scripts/analyze_model_eval.py

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        log_loss,
        mean_absolute_error,
        median_absolute_error,
    )
except ImportError as exc:
    raise ImportError(
        "scripts/analyze_model_eval.py requires pandas, numpy, and scikit-learn."
    ) from exc


INPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions.csv"

ACTION_SLICE_MIN_ROWS = 12
SIZE_SLICE_MIN_ROWS = 5


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number):
        return "NA"
    return f"{number:.{digits}f}"


def _safe_accuracy(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    return float(accuracy_score(y_true, y_pred))


def _safe_balanced_accuracy(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    if len(set(y_true)) < 2:
        return None
    return float(balanced_accuracy_score(y_true, y_pred))


def _action_spec_for_node(node: str) -> tuple[list[str], list[str]]:
    if node == "open_action":
        return ["x", "b"], ["p_x", "p_b"]
    if node in {"facing_bet", "facing_raise"}:
        return ["f", "c", "r"], ["p_f", "p_c", "p_r"]
    raise ValueError(f"Unsupported node: {node}")


def _subset_for_node(frame: pd.DataFrame, node: str) -> pd.DataFrame:
    labels, prob_cols = _action_spec_for_node(node)
    subset = frame.loc[frame["node"] == node].copy()
    subset = subset.loc[subset["true_action"].isin(labels)].copy()
    subset = subset.dropna(subset=prob_cols + ["pred_action"]).copy()
    return subset


def _ordered_labels_and_prob_matrix(
    subset: pd.DataFrame,
    *,
    labels: list[str],
    prob_cols: list[str],
) -> tuple[list[str], np.ndarray]:
    """
    sklearn log_loss expects labels in lexicographic order unless we explicitly
    align both labels and probability columns ourselves.

    We build the probability matrix in the exact same order as `ordered_labels`.
    """
    prob_by_label = {label: col for label, col in zip(labels, prob_cols)}
    ordered_labels = sorted(labels)
    ordered_prob_cols = [prob_by_label[label] for label in ordered_labels]
    prob_matrix = subset[ordered_prob_cols].to_numpy(dtype=float)
    return ordered_labels, prob_matrix


def _safe_log_loss(
    y_true: list[str],
    subset: pd.DataFrame,
    *,
    labels: list[str],
    prob_cols: list[str],
) -> float | None:
    if not y_true:
        return None
    ordered_labels, prob_matrix = _ordered_labels_and_prob_matrix(
        subset,
        labels=labels,
        prob_cols=prob_cols,
    )
    return float(log_loss(y_true, prob_matrix, labels=ordered_labels))


def _print_confusion_matrix(subset: pd.DataFrame, *, node: str) -> None:
    labels, _ = _action_spec_for_node(node)
    matrix = confusion_matrix(
        subset["true_action"].tolist(),
        subset["pred_action"].tolist(),
        labels=labels,
    )
    print("Confusion matrix:")
    header = "true\\pred".ljust(12) + "".join(label.rjust(10) for label in labels)
    print(header)
    for row_label, row_values in zip(labels, matrix):
        line = row_label.ljust(12) + "".join(str(int(v)).rjust(10) for v in row_values)
        print(line)


def _confidence_bucket_table(subset: pd.DataFrame) -> pd.DataFrame:
    work = subset.copy()
    work["is_correct"] = (work["true_action"] == work["pred_action"]).astype(int)

    bins = [0.0, 0.50, 0.60, 0.70, 0.80, 1.01]
    labels = ["[0.00,0.50)", "[0.50,0.60)", "[0.60,0.70)", "[0.70,0.80)", "[0.80,1.00]"]
    work["confidence_bucket"] = pd.cut(
        work["pred_action_confidence"],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )

    grouped = (
        work.groupby("confidence_bucket", dropna=False)
        .agg(
            rows=("spot_id", "count"),
            accuracy=("is_correct", "mean"),
            avg_confidence=("pred_action_confidence", "mean"),
        )
        .reset_index()
    )
    grouped = grouped.loc[grouped["rows"] > 0].copy()
    return grouped


def _slice_metrics(
    subset: pd.DataFrame,
    *,
    slice_col: str,
    node: str,
    min_rows: int,
) -> pd.DataFrame:
    labels, prob_cols = _action_spec_for_node(node)

    rows: list[dict[str, object]] = []
    for slice_value, group in subset.groupby(slice_col):
        if len(group) < min_rows:
            continue

        y_true = group["true_action"].tolist()
        y_pred = group["pred_action"].tolist()

        rows.append(
            {
                slice_col: slice_value,
                "rows": len(group),
                "accuracy": _safe_accuracy(y_true, y_pred),
                "balanced_accuracy": _safe_balanced_accuracy(y_true, y_pred),
                "log_loss": _safe_log_loss(y_true, group, labels=labels, prob_cols=prob_cols),
                "avg_confidence": float(group["pred_action_confidence"].mean()),
                "class_counts": dict(Counter(y_true)),
            }
        )

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out = out.sort_values(by=["rows", "accuracy"], ascending=[False, False]).reset_index(drop=True)
    return out


def _print_action_node_summary(frame: pd.DataFrame, *, node: str) -> None:
    subset = _subset_for_node(frame, node=node)
    labels, prob_cols = _action_spec_for_node(node)

    _print_header(f"ACTION MODEL SUMMARY — {node}")

    if subset.empty:
        print("No rows available.")
        print()
        return

    y_true = subset["true_action"].tolist()
    y_pred = subset["pred_action"].tolist()

    print(f"Rows:                {len(subset)}")
    print(f"True class counts:   {dict(Counter(y_true))}")
    print(f"Pred class counts:   {dict(Counter(y_pred))}")
    print(f"Accuracy:            {_fmt(_safe_accuracy(y_true, y_pred))}")
    print(f"Balanced accuracy:   {_fmt(_safe_balanced_accuracy(y_true, y_pred))}")
    print(f"Log loss:            {_fmt(_safe_log_loss(y_true, subset, labels=labels, prob_cols=prob_cols))}")
    print(f"Avg confidence:      {_fmt(subset['pred_action_confidence'].mean())}")
    print()

    _print_confusion_matrix(subset, node=node)
    print()

    print("Confidence buckets:")
    conf_table = _confidence_bucket_table(subset)
    if conf_table.empty:
        print("No confidence-bucket rows.")
    else:
        print(conf_table.to_string(index=False))
    print()

    villain_slice = _slice_metrics(
        subset,
        slice_col="villain_type",
        node=node,
        min_rows=ACTION_SLICE_MIN_ROWS,
    )
    print(f"Slices by villain_type (min rows = {ACTION_SLICE_MIN_ROWS}):")
    if villain_slice.empty:
        print("No qualifying slices.")
    else:
        print(villain_slice.to_string(index=False))
    print()

    street_slice = _slice_metrics(
        subset,
        slice_col="street",
        node=node,
        min_rows=ACTION_SLICE_MIN_ROWS,
    )
    print(f"Slices by street (min rows = {ACTION_SLICE_MIN_ROWS}):")
    if street_slice.empty:
        print("No qualifying slices.")
    else:
        print(street_slice.to_string(index=False))
    print()


def _size_subset_open_bet(frame: pd.DataFrame) -> pd.DataFrame:
    subset = frame.loc[
        (frame["node"] == "open_action")
        & (frame["true_action"] == "b")
        & frame["true_size_pct_pot"].notna()
        & frame["pred_open_bet_size_pct_pot"].notna()
    ].copy()
    return subset


def _size_subset_raise_vs_bet(frame: pd.DataFrame) -> pd.DataFrame:
    subset = frame.loc[
        (frame["node"] == "facing_bet")
        & (frame["true_action"] == "r")
        & frame["true_raise_multiple_vs_facing"].notna()
        & frame["pred_raise_multiple_vs_facing"].notna()
    ].copy()
    return subset


def _print_size_summary(
    subset: pd.DataFrame,
    *,
    title: str,
    true_col: str,
    pred_col: str,
) -> None:
    _print_header(title)

    if subset.empty:
        print("No rows available.")
        print()
        return

    y_true = subset[true_col].astype(float).to_numpy()
    y_pred = subset[pred_col].astype(float).to_numpy()
    abs_err = np.abs(y_true - y_pred)

    print(f"Rows:                {len(subset)}")
    print(f"MAE:                 {_fmt(mean_absolute_error(y_true, y_pred))}")
    print(f"Median AE:           {_fmt(median_absolute_error(y_true, y_pred))}")
    print(f"Mean true value:     {_fmt(np.mean(y_true))}")
    print(f"Mean pred value:     {_fmt(np.mean(y_pred))}")
    print(f"Mean abs error:      {_fmt(np.mean(abs_err))}")
    print()

    print(f"Slices by villain_type (min rows = {SIZE_SLICE_MIN_ROWS}):")
    villain_rows: list[dict[str, object]] = []
    for villain_type, group in subset.groupby("villain_type"):
        if len(group) < SIZE_SLICE_MIN_ROWS:
            continue
        yt = group[true_col].astype(float).to_numpy()
        yp = group[pred_col].astype(float).to_numpy()
        villain_rows.append(
            {
                "villain_type": villain_type,
                "rows": len(group),
                "mae": float(mean_absolute_error(yt, yp)),
                "median_ae": float(median_absolute_error(yt, yp)),
                "mean_true": float(np.mean(yt)),
                "mean_pred": float(np.mean(yp)),
            }
        )
    if villain_rows:
        print(pd.DataFrame(villain_rows).sort_values(by=["rows", "mae"], ascending=[False, True]).to_string(index=False))
    else:
        print("No qualifying slices.")
    print()

    print(f"Slices by street (min rows = {SIZE_SLICE_MIN_ROWS}):")
    street_rows: list[dict[str, object]] = []
    for street, group in subset.groupby("street"):
        if len(group) < SIZE_SLICE_MIN_ROWS:
            continue
        yt = group[true_col].astype(float).to_numpy()
        yp = group[pred_col].astype(float).to_numpy()
        street_rows.append(
            {
                "street": street,
                "rows": len(group),
                "mae": float(mean_absolute_error(yt, yp)),
                "median_ae": float(median_absolute_error(yt, yp)),
                "mean_true": float(np.mean(yt)),
                "mean_pred": float(np.mean(yp)),
            }
        )
    if street_rows:
        print(pd.DataFrame(street_rows).sort_values(by=["rows", "mae"], ascending=[False, True]).to_string(index=False))
    else:
        print("No qualifying slices.")
    print()


def main() -> None:
    _print_header("Analyzing Honest OOF Model Predictions")
    print(f"Input CSV:            {INPUT_PATH}")
    print()

    if not INPUT_PATH.exists():
        print("model_eval_predictions.csv was not found.")
        print("Run: python3 scripts/evaluate_models_oof.py")
        return

    frame = pd.read_csv(INPUT_PATH)

    print(f"Rows loaded:          {len(frame)}")
    print(f"Node counts:          {dict(frame['node'].value_counts().sort_index())}")
    print(f"Feature versions:     {dict(frame['feature_version'].value_counts().sort_index())}")
    print()

    _print_action_node_summary(frame, node="open_action")
    _print_action_node_summary(frame, node="facing_bet")
    _print_action_node_summary(frame, node="facing_raise")

    _print_size_summary(
        _size_subset_open_bet(frame),
        title="SIZE MODEL SUMMARY — open_bet_size_model",
        true_col="true_size_pct_pot",
        pred_col="pred_open_bet_size_pct_pot",
    )

    _print_size_summary(
        _size_subset_raise_vs_bet(frame),
        title="SIZE MODEL SUMMARY — raise_vs_bet_size_model",
        true_col="true_raise_multiple_vs_facing",
        pred_col="pred_raise_multiple_vs_facing",
    )

    print("Done.")


if __name__ == "__main__":
    main()