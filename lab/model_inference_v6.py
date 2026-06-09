from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.action_model_features_v6 import (
    ACTIONS_BY_NODE_V6,
    MODEL_ORDER_V6,
    build_action_meta_features_v6,
)
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.model_inference import (
    extract_action_probabilities,
    predict_for_spot as predict_for_spot_v1,
)
from lab.model_inference_v2 import predict_for_spot_v2
from lab.model_inference_v3 import predict_for_spot_v3
from lab.model_inference_v4 import predict_for_spot_v4
from lab.model_inference_v5 import predict_for_spot_v5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models_v6"
MODEL_PATH_BY_NODE = {
    "open_action": TRAINED_MODELS_DIR / "open_action_meta_model_v6.pkl",
    "facing_bet": TRAINED_MODELS_DIR / "facing_bet_meta_model_v6.pkl",
    "facing_raise": TRAINED_MODELS_DIR / "facing_raise_meta_model_v6.pkl",
}
GUARDED_SAMPLER_TOP_PROB_LOCK = 0.75
GUARDED_SAMPLER_MIN_SAMPLE_PROB = 0.12
GUARDED_SAMPLER_MARGIN_LOCK = 0.35


@lru_cache(maxsize=None)
def load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def ensure_required_action_artifacts_exist_v6() -> None:
    missing = [str(path) for path in MODEL_PATH_BY_NODE.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing trained v6 action artifacts:\n  - " + "\n  - ".join(missing))


def _normalize_probs(probs: dict[str, float], actions: list[str]) -> dict[str, float]:
    cleaned = {action: max(0.0, float(probs.get(action, 0.0))) for action in actions}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {action: 1.0 / len(actions) for action in actions}
    return {action: value / total for action, value in cleaned.items()}


def _extract_probs_v1(spot: Any, result: dict[str, object]) -> dict[str, float] | None:
    try:
        return extract_action_probabilities(spot, result)
    except Exception:
        return None


def _extract_probs_soft(spot: Any, result: dict[str, object]) -> dict[str, float] | None:
    raw = result.get("raw_action_probs") if isinstance(result, dict) else None
    if raw:
        return {str(k): float(v) for k, v in raw.items()}
    if spot.node == "open_action":
        if result.get("p_x") is None or result.get("p_b") is None:
            return None
        return {"x": float(result["p_x"]), "b": float(result["p_b"])}
    if result.get("p_f") is None or result.get("p_c") is None or result.get("p_r") is None:
        return None
    return {"f": float(result["p_f"]), "c": float(result["p_c"]), "r": float(result["p_r"])}


def _build_one_row_frame(features: dict[str, object], artifact: dict) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))
    row: dict[str, object] = {}
    for col in feature_columns:
        value = features.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = 0.0 if value is None else value
    return pd.DataFrame([row], columns=feature_columns)


def _rank_actions(actions: list[str], probs: dict[str, float]) -> list[tuple[str, float]]:
    order = {action: idx for idx, action in enumerate(actions)}
    norm = _normalize_probs(probs, actions)
    return sorted(norm.items(), key=lambda item: (-item[1], order[item[0]]))


def _selection_metadata(actions: list[str], probs: dict[str, float]) -> dict[str, object]:
    ranked = _rank_actions(actions, probs)
    if not ranked:
        return {
            "pred_action": None,
            "pred_top_action": None,
            "pred_second_action": None,
            "pred_action_confidence": None,
            "pred_top_action_margin": None,
            "selection_action_probs": {},
        }
    top_action, top_prob = ranked[0]
    second_action, second_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
    return {
        "pred_action": top_action,
        "pred_top_action": top_action,
        "pred_second_action": second_action,
        "pred_action_confidence": float(top_prob),
        "pred_top_action_margin": float(top_prob - second_prob),
        "selection_action_probs": dict(_normalize_probs(probs, actions)),
    }


def _one_hot_selection(actions: list[str], selected_action: str) -> dict[str, float]:
    return {action: 1.0 if action == selected_action else 0.0 for action in actions}


def _guarded_sampler_metadata(
    actions: list[str],
    probs: dict[str, float],
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    ranked = _rank_actions(actions, probs)
    if not ranked:
        return {
            "pred_action": None,
            "pred_top_action": None,
            "pred_second_action": None,
            "pred_action_confidence": None,
            "pred_selected_action_probability": None,
            "pred_top_action_margin": None,
            "selection_mode": "guarded_sampler_unavailable",
            "selection_action_probs": {},
        }

    normalized = _normalize_probs(probs, actions)
    top_action, top_prob = ranked[0]
    second_action, second_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = float(top_prob - second_prob)

    if float(top_prob) >= GUARDED_SAMPLER_TOP_PROB_LOCK:
        return {
            "pred_action": top_action,
            "pred_top_action": top_action,
            "pred_second_action": second_action,
            "pred_action_confidence": float(top_prob),
            "pred_selected_action_probability": float(top_prob),
            "pred_top_action_margin": margin,
            "selection_mode": "guarded_sampler_top_prob_lock",
            "selection_action_probs": _one_hot_selection(actions, top_action),
        }

    eligible = {
        action: probability
        for action, probability in normalized.items()
        if float(probability) >= GUARDED_SAMPLER_MIN_SAMPLE_PROB
    }
    if len(eligible) <= 1:
        return {
            "pred_action": top_action,
            "pred_top_action": top_action,
            "pred_second_action": second_action,
            "pred_action_confidence": float(top_prob),
            "pred_selected_action_probability": float(top_prob),
            "pred_top_action_margin": margin,
            "selection_mode": "guarded_sampler_single_eligible",
            "selection_action_probs": _one_hot_selection(actions, top_action),
        }

    if margin >= GUARDED_SAMPLER_MARGIN_LOCK:
        return {
            "pred_action": top_action,
            "pred_top_action": top_action,
            "pred_second_action": second_action,
            "pred_action_confidence": float(top_prob),
            "pred_selected_action_probability": float(top_prob),
            "pred_top_action_margin": margin,
            "selection_mode": "guarded_sampler_margin_lock",
            "selection_action_probs": _one_hot_selection(actions, top_action),
        }

    selection_probs = _normalize_probs(eligible, list(eligible))
    selection_actions = list(selection_probs)
    weights = np.array([float(selection_probs[action]) for action in selection_actions], dtype=float)
    chooser = rng or np.random.default_rng()
    selected_action = str(chooser.choice(selection_actions, p=weights))
    return {
        "pred_action": selected_action,
        "pred_top_action": top_action,
        "pred_second_action": second_action,
        "pred_action_confidence": float(top_prob),
        "pred_selected_action_probability": float(normalized.get(selected_action, 0.0)),
        "pred_top_action_margin": margin,
        "selection_mode": "guarded_sampler",
        "selection_action_probs": {
            action: float(selection_probs.get(action, 0.0))
            for action in actions
        },
    }


def _runtime_expert_probs(spot: Any, flat_predictors: dict[str, object]) -> dict[str, dict[str, float]]:
    predictors_v4 = build_v4_feature_dict(derive_predictors_v3(spot), node=str(spot.node))
    results = {
        "v1": predict_for_spot_v1(spot, flat_predictors),
        "v2": predict_for_spot_v2(spot, predictors_v4),
        "v3": predict_for_spot_v3(spot, flat_predictors, use_temperature=False),
        "v4": predict_for_spot_v4(spot, flat_predictors),
        "v5": predict_for_spot_v5(spot, flat_predictors, action_selection_mode="deterministic_top_action"),
    }
    out: dict[str, dict[str, float]] = {}
    for version in MODEL_ORDER_V6:
        if version == "v1":
            probs = _extract_probs_v1(spot, results[version])
        else:
            probs = _extract_probs_soft(spot, results[version])
        if probs is None:
            raise FileNotFoundError(f"Missing {version} expert probabilities for v6.")
        out[version] = probs
    return out


def predict_for_spot_v6(
    spot: Any,
    flat_predictors: dict[str, object] | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    flat_predictors = dict(flat_predictors or flatten_predictors_for_model(derive_predictors(spot)))
    node = str(spot.node)
    actions = ACTIONS_BY_NODE_V6[node]
    artifact = load_artifact(MODEL_PATH_BY_NODE[node])
    result: dict[str, object] = {
        "p_x": None, "p_b": None, "p_f": None, "p_c": None, "p_r": None,
        "p_continue": None, "p_raise_given_continue": None, "p_reraise_given_continue": None,
        "pred_action": None, "pred_top_action": None, "pred_second_action": None,
        "pred_action_confidence": None, "pred_selected_action_probability": None,
        "pred_top_action_margin": None,
        "selection_mode": "guarded_sampler",
        "raw_action_probs": None, "selection_action_probs": None,
        "selection_policy": {
            "top_prob_lock": GUARDED_SAMPLER_TOP_PROB_LOCK,
            "min_sample_prob": GUARDED_SAMPLER_MIN_SAMPLE_PROB,
            "margin_lock": GUARDED_SAMPLER_MARGIN_LOCK,
        },
        "status": "ok", "unavailable_reason": None,
        "model_version": "v6",
        "expert_versions": list(MODEL_ORDER_V6),
    }
    if artifact is None:
        result["status"] = "unavailable"
        result["unavailable_reason"] = f"missing v6 artifact for node {node}"
        return result
    try:
        version_probs = _runtime_expert_probs(spot, flat_predictors)
        meta_features = build_action_meta_features_v6(
            node=node,
            raw_context=flat_predictors,
            version_probs=version_probs,
        )
        frame = _build_one_row_frame(meta_features, artifact)
        pred = np.asarray(artifact["model"].predict(frame), dtype=float).reshape(-1)
        raw = _normalize_probs({action: float(value) for action, value in zip(actions, pred)}, actions)
        legal_actions = [
            action
            for action in list(getattr(spot, "legal_actions", []) or [])
            if action in actions
        ]
        if legal_actions and set(legal_actions) != set(actions):
            raw = _normalize_probs(
                {action: raw.get(action, 0.0) if action in legal_actions else 0.0 for action in actions},
                actions,
            )
        meta = _guarded_sampler_metadata(actions, raw, rng=rng)
        result.update(meta)
        result["raw_action_probs"] = dict(raw)
        if node == "open_action":
            result["p_x"] = raw.get("x", 0.0)
            result["p_b"] = raw.get("b", 0.0)
        else:
            p_f = raw.get("f", 0.0)
            p_c = raw.get("c", 0.0)
            p_r = raw.get("r", 0.0)
            p_continue = p_c + p_r
            result["p_f"] = p_f
            result["p_c"] = p_c
            result["p_r"] = p_r
            result["p_continue"] = p_continue
            if node == "facing_bet":
                result["p_raise_given_continue"] = 0.0 if p_continue <= 1e-9 else p_r / p_continue
            else:
                result["p_reraise_given_continue"] = 0.0 if p_continue <= 1e-9 else p_r / p_continue
        try:
            from lab.model_inference_size_v3 import predict_size_v3_for_spot
            size_result = predict_size_v3_for_spot(spot, flat_predictors)
            result.update(size_result)
            result["pred_open_bet_size_pct_pot"] = size_result.get("pred_open_bet_size_pct_pot_v3")
            result["pred_open_bet_size_raw"] = size_result.get("pred_open_bet_size_raw_v3")
            result["pred_raise_multiple_vs_facing"] = size_result.get("pred_raise_multiple_vs_facing_v3")
            result["pred_reraise_multiple_vs_facing"] = size_result.get("pred_reraise_multiple_vs_facing_v3")
            result["pred_raise_to_raw"] = size_result.get("pred_raise_to_raw_v3")
        except Exception:
            pass
        return result
    except Exception as exc:
        result["status"] = "unavailable"
        result["unavailable_reason"] = str(exc)
        return result
