from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from lab.v5_blend_config import MODEL_ORDER_V5, get_blend_weights_v5, get_v5_metadata

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "model_eval_predictions_v5_oof.csv"
OOF_PATHS = {
    "v1": DATA_DIR / "model_eval_predictions.csv",
    "v2": DATA_DIR / "model_eval_predictions_v2.csv",
    "v3": DATA_DIR / "model_eval_predictions_v3.csv",
    "v4": DATA_DIR / "model_eval_predictions_v4.csv",
}


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    clipped = {str(k): max(0.0, float(v)) for k, v in probs.items()}
    total = float(sum(clipped.values()))
    if total <= 0.0:
        n = len(clipped)
        return {k: 1.0 / n for k in clipped}
    return {k: v / total for k, v in clipped.items()}


def _rank_actions(probs: dict[str, float]) -> list[tuple[str, float]]:
    normalized = _normalize_probs(probs)
    order_index = {action: idx for idx, action in enumerate(normalized.keys())}
    return sorted(normalized.items(), key=lambda item: (-float(item[1]), order_index.get(item[0], 999)))


def _selection_confidence_band(top_probability: float, top_margin: float) -> str:
    if top_probability >= 0.70 or top_margin >= 0.25:
        return "clear"
    if top_margin >= 0.10:
        return "lean"
    return "mixed"


def _selection_metadata(probs: dict[str, float]) -> dict[str, object]:
    ranked = _rank_actions(probs)
    if not ranked:
        return {
            "pred_top_action": None,
            "pred_second_action": None,
            "pred_action_confidence": np.nan,
            "pred_second_action_probability": np.nan,
            "pred_top_action_margin": np.nan,
            "selection_confidence_band": None,
        }
    top_action, top_prob = ranked[0]
    second_action, second_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = float(top_prob) - float(second_prob)
    return {
        "pred_top_action": top_action,
        "pred_second_action": second_action,
        "pred_action_confidence": float(top_prob),
        "pred_second_action_probability": float(second_prob) if second_action is not None else np.nan,
        "pred_top_action_margin": float(margin),
        "selection_confidence_band": _selection_confidence_band(float(top_prob), float(margin)),
    }


def _extract_version_probs(row: pd.Series, version: str, node: str) -> dict[str, float]:
    if node == "open_action":
        if version in {"v3", "v4"}:
            return {"x": float(row["pred_p_x"]), "b": float(row["pred_p_b"])}
        return {"x": float(row["p_x"]), "b": float(row["p_b"])}
    if version in {"v3", "v4"}:
        return {"f": float(row["pred_p_f"]), "c": float(row["pred_p_c"]), "r": float(row["pred_p_r"])}
    return {"f": float(row["p_f"]), "c": float(row["p_c"]), "r": float(row["p_r"])}


def _extract_true_distribution(row: pd.Series) -> dict[str, float]:
    if row["node"] == "open_action":
        return {"x": float(row["true_p_x"]), "b": float(row["true_p_b"])}
    return {"f": float(row["true_p_f"]), "c": float(row["true_p_c"]), "r": float(row["true_p_r"])}


def main() -> None:
    metadata = get_v5_metadata()
    missing = [f"{version}:{path}" for version, path in OOF_PATHS.items() if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing required OOF CSVs for V5 honest evaluation. Run evaluate_models_oof*.py first. Missing: "
            + ", ".join(missing)
        )

    v1 = pd.read_csv(OOF_PATHS["v1"])
    v2 = pd.read_csv(OOF_PATHS["v2"])
    v3 = pd.read_csv(OOF_PATHS["v3"])
    v4 = pd.read_csv(OOF_PATHS["v4"])

    truth = v3.copy()
    if truth.empty:
        raise SystemExit("No distribution-labeled OOF rows found in model_eval_predictions_v3.csv.")

    indexed = {
        "v1": v1.set_index("spot_id", drop=False),
        "v2": v2.set_index("spot_id", drop=False),
        "v3": v3.set_index("spot_id", drop=False),
        "v4": v4.set_index("spot_id", drop=False),
    }

    records: list[dict[str, object]] = []
    missing_counts = {version: 0 for version in MODEL_ORDER_V5}

    for _, row in truth.iterrows():
        spot_id = str(row["spot_id"])
        node = str(row["node"])
        villain_type = str(row["villain_type"])
        street = str(row.get("street", ""))
        weights, scope = get_blend_weights_v5(villain_type=villain_type, node=node, street=street)
        legal_actions = ["x", "b"] if node == "open_action" else ["f", "c", "r"]

        expert_probs: dict[str, dict[str, float]] = {}
        used_weights: dict[str, float] = {}
        for version in MODEL_ORDER_V5:
            weight = float(weights.get(version, 0.0))
            if weight <= 0.0:
                continue
            df_version = indexed[version]
            if spot_id not in df_version.index:
                missing_counts[version] += 1
                continue
            raw_probs = _extract_version_probs(df_version.loc[spot_id], version, node)
            expert_probs[version] = _normalize_probs({a: raw_probs.get(a, 0.0) for a in legal_actions})
            used_weights[version] = weight

        if not expert_probs:
            continue

        total_weight = float(sum(used_weights.values()))
        blended = {a: 0.0 for a in legal_actions}
        for version, probs in expert_probs.items():
            weight = float(used_weights[version]) / total_weight
            for action in legal_actions:
                blended[action] += weight * float(probs[action])
        blended = _normalize_probs(blended)

        selection_meta = _selection_metadata(blended)
        pred_top_action = selection_meta["pred_top_action"]
        pred_action = pred_top_action
        true_dist = _extract_true_distribution(row)

        record = {
            "spot_id": spot_id,
            "node": node,
            "villain_type": villain_type,
            "street": row.get("street"),
            "scenario_id": row.get("scenario_id"),
            "labeling_mode": "distribution",
            "blend_scope": scope,
            "blend_weights": str({k: round(v, 6) for k, v in weights.items() if float(v) > 0}),
            "expert_versions": ",".join([v for v in MODEL_ORDER_V5 if float(weights.get(v, 0.0)) > 0]),
            "pred_top_action": pred_top_action,
            "pred_action": pred_action,
            "pred_second_action": selection_meta["pred_second_action"],
            "pred_action_confidence": selection_meta["pred_action_confidence"],
            "pred_second_action_probability": selection_meta["pred_second_action_probability"],
            "pred_top_action_margin": selection_meta["pred_top_action_margin"],
            "selection_confidence_band": selection_meta["selection_confidence_band"],
            "selection_mode": "deterministic_top_action_oof",
            "true_p_x": np.nan,
            "true_p_b": np.nan,
            "true_p_f": np.nan,
            "true_p_c": np.nan,
            "true_p_r": np.nan,
            "pred_p_x": np.nan,
            "pred_p_b": np.nan,
            "pred_p_f": np.nan,
            "pred_p_c": np.nan,
            "pred_p_r": np.nan,
        }
        for action, value in true_dist.items():
            record[f"true_p_{action}"] = float(value)
        for action, value in blended.items():
            record[f"pred_p_{action}"] = float(value)

        true_arr = np.array([true_dist[a] for a in legal_actions], dtype=float)
        pred_arr = np.array([blended[a] for a in legal_actions], dtype=float)
        record["avg_prob_abs_error"] = float(np.mean(np.abs(true_arr - pred_arr)))
        record["soft_brier"] = float(np.mean((true_arr - pred_arr) ** 2))
        safe_pred = np.clip(pred_arr, 1e-12, 1.0)
        record["soft_cross_entropy"] = float(-np.sum(true_arr * np.log(safe_pred)))
        records.append(record)

    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values(by=["node", "street", "villain_type", "scenario_id", "spot_id"]).reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False)

    print("=" * 72)
    print("Generating Honest OOF Predictions For V5")
    print("=" * 72)
    print("Note: this uses the honest OOF prediction files from v1/v2/v3/v4 as the expert inputs.")
    print("Blend weights come from the trained dual-target v5 config; no row-specific refitting happens here.")
    print(f"Config version:         {metadata['config_version']}")
    print(f"Config source:          {metadata['config_source']}")
    print(f"Output CSV:             {OUTPUT_PATH}")
    print(f"Rows written:           {len(out)}")
    if missing_counts:
        print(f"Missing expert rows:    {missing_counts}")


if __name__ == "__main__":
    main()
