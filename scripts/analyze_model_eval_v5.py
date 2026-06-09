from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v5.csv"
DEFAULT_OOF_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v5_oof.csv"


def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except Exception:
        return str(value)
    if np.isnan(number):
        return "NA"
    return f"{number:.{digits}f}"


def _metrics(df: pd.DataFrame) -> dict[str, float]:
    records = []
    for _, row in df.iterrows():
        true = []
        pred = []
        suffixes = ["x", "b"] if str(row.get("node")) == "open_action" else ["f", "c", "r"]
        for suffix in suffixes:
            t = row.get(f"true_p_{suffix}")
            p = row.get(f"pred_p_{suffix}")
            if pd.notna(t) and pd.notna(p):
                true.append(float(t))
                pred.append(float(p))
        if not true:
            continue
        true_arr = np.array(true, dtype=float)
        pred_arr = np.array(pred, dtype=float)
        total = float(pred_arr.sum())
        pred_arr = pred_arr / total if total > 0 else np.full(len(pred_arr), 1.0 / len(pred_arr), dtype=float)
        top_idx_true = int(np.argmax(true_arr))
        true_top = suffixes[top_idx_true]
        pred_top = row.get("pred_top_action")
        records.append({
            "mae": float(np.mean(np.abs(true_arr - pred_arr))),
            "brier": float(np.mean((true_arr - pred_arr) ** 2)),
            "top_match": bool(true_top == pred_top),
        })
    temp = pd.DataFrame(records)
    return {
        "rows": int(len(df)),
        "avg_prob_abs_error": float(temp["mae"].mean()) if not temp.empty else np.nan,
        "soft_brier": float(temp["brier"].mean()) if not temp.empty else np.nan,
        "top_action_acc": float(temp["top_match"].mean()) if not temp.empty else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze V5 distribution-fit or honest OOF predictions.")
    parser.add_argument("--input-path", type=str, default=None, help="CSV to analyze. Defaults to OOF file if present, else deployment-fit file.")
    parser.add_argument("--mode", type=str, default=None, choices=["honest_oof", "deployment_fit"], help="Optional label for the printed note.")
    args = parser.parse_args()

    if args.input_path:
        input_path = Path(args.input_path)
    elif DEFAULT_OOF_PATH.exists():
        input_path = DEFAULT_OOF_PATH
    else:
        input_path = DEFAULT_INPUT_PATH

    if not input_path.exists():
        raise SystemExit(
            "No V5 evaluation CSV found. Run scripts/evaluate_models_oof_v5.py or scripts/evaluate_models_v5_distribution_fit.py first."
        )

    inferred_mode = args.mode
    if inferred_mode is None:
        inferred_mode = "honest_oof" if input_path.name.endswith("_oof.csv") else "deployment_fit"

    df = pd.read_csv(input_path)
    print("=" * 72)
    print("Analyze V5 Predictions")
    print("=" * 72)
    print(f"Input CSV: {input_path}")
    print(f"Rows loaded: {len(df)}")
    if inferred_mode == "honest_oof":
        print("Note: this is the honest OOF V5 evaluation using v1/v2/v3/v4 OOF expert predictions as inputs.")
    else:
        print("Note: this is deployment-mode fit on distribution labels, not honest OOF.")
    print()
    overall = _metrics(df)
    print(f"overall rows: {overall['rows']}")
    print(f"overall avg_prob_abs_error: {_fmt(overall['avg_prob_abs_error'])}")
    print(f"overall soft_brier: {_fmt(overall['soft_brier'])}")
    print(f"overall top_action_acc: {_fmt(overall['top_action_acc'])}")
    print()
    print("By node:")
    for node, g in df.groupby("node"):
        m = _metrics(g)
        print(f"  {node}: rows={m['rows']} mae={_fmt(m['avg_prob_abs_error'])} brier={_fmt(m['soft_brier'])} top_acc={_fmt(m['top_action_acc'])}")
    print()
    print("By villain:")
    for villain, g in df.groupby("villain_type"):
        m = _metrics(g)
        print(f"  {villain}: rows={m['rows']} mae={_fmt(m['avg_prob_abs_error'])} brier={_fmt(m['soft_brier'])} top_acc={_fmt(m['top_action_acc'])}")


if __name__ == "__main__":
    main()
