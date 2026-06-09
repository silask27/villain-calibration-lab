from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

INPUT_PATH = PROJECT_ROOT / "data" / "model_eval_predictions_v3.csv"


def _node_metrics(df: pd.DataFrame, node: str) -> dict[str, float]:
    sub = df[df["node"] == node].copy()
    if sub.empty:
        return {"rows": 0, "brier": float("nan"), "mae": float("nan"), "top_action_acc": float("nan")}
    if node == "open_action":
        brier = ((sub["pred_p_b"] - sub["true_p_b"]) ** 2 + (sub["pred_p_x"] - sub["true_p_x"]) ** 2).mean() / 2.0
        mae = (np.abs(sub["pred_p_b"] - sub["true_p_b"]) + np.abs(sub["pred_p_x"] - sub["true_p_x"])).mean() / 2.0
        true_top = np.where(sub["true_p_b"] >= sub["true_p_x"], "b", "x")
    else:
        brier = ((sub["pred_p_f"] - sub["true_p_f"]) ** 2 + (sub["pred_p_c"] - sub["true_p_c"]) ** 2 + (sub["pred_p_r"] - sub["true_p_r"]) ** 2).mean() / 3.0
        mae = (np.abs(sub["pred_p_f"] - sub["true_p_f"]) + np.abs(sub["pred_p_c"] - sub["true_p_c"]) + np.abs(sub["pred_p_r"] - sub["true_p_r"])).mean() / 3.0
        true_top = sub[["true_p_f", "true_p_c", "true_p_r"]].idxmax(axis=1).str[-1]
    acc = float(np.mean(sub["pred_top_action"].astype(str).to_numpy() == true_top.astype(str)))
    return {"rows": int(len(sub)), "brier": float(brier), "mae": float(mae), "top_action_acc": acc}


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    print("=" * 72)
    print("Analyze V3 Honest OOF Predictions")
    print("=" * 72)
    print(f"Input CSV: {INPUT_PATH}")
    print(f"Rows loaded: {len(df)}")
    print("Note: redesigned V3 trains on all labels but evaluates honestly on distribution-label rows only.")
    for node in ["open_action", "facing_bet", "facing_raise"]:
        m = _node_metrics(df, node)
        print("-" * 72)
        print(node)
        print(f"rows: {m['rows']}")
        print(f"brier: {m['brier']:.4f}")
        print(f"mae: {m['mae']:.4f}")
        print(f"top_action_acc: {m['top_action_acc']:.4f}")
    print("\nBy villain:")
    for villain, sub in df.groupby("villain_type"):
        print("-" * 72)
        print(villain)
        for node in ["open_action", "facing_bet", "facing_raise"]:
            m = _node_metrics(sub, node)
            if m["rows"] == 0:
                continue
            warning = " [low rows]" if m["rows"] < 10 else ""
            print(f"  {node}: rows={m['rows']} brier={m['brier']:.4f} mae={m['mae']:.4f} top_acc={m['top_action_acc']:.4f}{warning}")


if __name__ == "__main__":
    main()
