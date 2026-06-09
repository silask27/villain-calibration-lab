from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score
except ImportError as exc:
    raise ImportError(
        "scripts/analyze_model_eval_v2.py requires pandas and scikit-learn."
    ) from exc

INPUT_CSV = PROJECT_ROOT / "data" / "model_eval_predictions_v2.csv"


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _show_group_soft_metrics(df: pd.DataFrame, group_col: str, *, min_rows: int = 12) -> None:
    rows = []
    for value, sub in df.groupby(group_col):
        if len(sub) < min_rows:
            continue
        try:
            bal_acc = balanced_accuracy_score(sub['true_action'], sub['pred_top_action'])
        except Exception:
            bal_acc = float("nan")
        rows.append({
            group_col: value,
            "rows": len(sub),
            "accuracy": float((sub['true_action'] == sub['pred_top_action']).mean()),
            "balanced_accuracy": bal_acc,
            "avg_prob_abs_error": float(sub["avg_prob_abs_error"].mean()),
            "soft_cross_entropy": float(sub["soft_cross_entropy"].mean()),
            "soft_brier": float(sub["soft_brier"].mean()),
        })
    if not rows:
        print("(no qualifying slices)")
        return
    out = pd.DataFrame(rows).sort_values(by=["rows", group_col], ascending=[False, True])
    print(out.to_string(index=False))


def _analyze_node(df: pd.DataFrame, node: str) -> None:
    sub = df[df["node"] == node].copy()
    if sub.empty:
        return

    _print_header(f"V2 ACTION MODEL SUMMARY — {node}")
    print(f"Rows:                {len(sub)}")
    print(f"True class counts:   {sub['true_action'].value_counts().to_dict()}")
    print(f"Pred TOP class counts:   {sub['pred_top_action'].value_counts().to_dict()}")
    print(f"Top-action accuracy:            {_fmt((sub['true_action'] == sub['pred_top_action']).mean())}")
    try:
        bal_acc = balanced_accuracy_score(sub['true_action'], sub['pred_top_action'])
    except Exception:
        bal_acc = float("nan")
    print(f"Top-action balanced accuracy:   {_fmt(bal_acc)}")
    print(f"Avg prob abs error:  {_fmt(sub['avg_prob_abs_error'].mean())}")
    print(f"Soft cross entropy:  {_fmt(sub['soft_cross_entropy'].mean())}")
    print(f"Soft brier:          {_fmt(sub['soft_brier'].mean())}")
    print(f"Avg top confidence:  {_fmt(sub['pred_action_confidence'].mean())}")
    if 'pred_action' in sub.columns:
        print(f"Selected-action acc: {_fmt((sub['true_action'] == sub['pred_action']).mean())}")
    print()

    print("Slices by villain_type (min rows = 12):")
    _show_group_soft_metrics(sub, "villain_type")
    print()
    print("Slices by street (min rows = 12):")
    _show_group_soft_metrics(sub, "street")
    print()
    print("Slices by scenario_id (min rows = 12):")
    _show_group_soft_metrics(sub, "scenario_id")
    print()


def main() -> None:
    _print_header("Analyzing Honest OOF Model Predictions V2")
    print(f"Input CSV:            {INPUT_CSV}")
    print()
    if not INPUT_CSV.exists():
        print("No V2 model_eval_predictions_v2.csv found. Run evaluate_models_oof_v2.py first.")
        return

    df = pd.read_csv(INPUT_CSV)
    print(f"Rows loaded:          {len(df)}")
    print(f"Node counts:          {df['node'].value_counts().sort_index().to_dict()}")
    print(f"Feature versions:     {df['feature_version'].value_counts().sort_index().to_dict()}")
    print()

    for node in ["open_action", "facing_bet", "facing_raise"]:
        _analyze_node(df, node)

    print("Done.")


if __name__ == "__main__":
    main()
