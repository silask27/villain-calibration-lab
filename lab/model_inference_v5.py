from __future__ import annotations

from functools import lru_cache
import hashlib
from typing import Any

import numpy as np

from lab.features import derive_predictors, flatten_predictors_for_model
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict
from lab.model_inference import (
    predict_for_spot as predict_for_spot_v1,
    extract_action_probabilities,
    ensure_required_action_artifacts_exist as ensure_required_action_artifacts_exist_v1,
)
from lab.model_inference_v2 import (
    predict_for_spot_v2,
    ensure_required_action_artifacts_exist_v2,
)
from lab.model_inference_v3 import (
    predict_for_spot_v3,
    ensure_required_action_artifacts_exist_v3,
)
from lab.model_inference_v4 import (
    predict_for_spot_v4,
    ensure_required_action_artifacts_exist_v4,
)
from lab.v5_blend_config import MODEL_ORDER_V5, get_blend_weights_v5, get_v5_metadata


def ensure_required_action_artifacts_exist_v5() -> None:
    ensure_required_action_artifacts_exist_v1()
    ensure_required_action_artifacts_exist_v2()
    ensure_required_action_artifacts_exist_v3()
    ensure_required_action_artifacts_exist_v4()


@lru_cache(maxsize=None)
def _version_order_index() -> dict[str, int]:
    return {version: idx for idx, version in enumerate(MODEL_ORDER_V5)}


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(v)) for v in probs.values()))
    if total <= 0.0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: max(0.0, float(v)) / total for k, v in probs.items()}



def _rng_for_spot(spot: Any, *, salt: str) -> np.random.Generator:
    spot_id = str(getattr(spot, "spot_id", ""))
    raw = f"{salt}:{spot_id}".encode("utf-8")
    seed = int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**63 - 1)
    return np.random.default_rng(seed)



def _action_order_for_spot(spot: Any, probs: dict[str, float]) -> list[str]:
    legal_actions = [action for action in getattr(spot, "legal_actions", []) if action in probs]
    if legal_actions:
        return legal_actions
    if str(getattr(spot, "node", "")) == "open_action":
        return [action for action in ["x", "b"] if action in probs] or list(probs.keys())
    return [action for action in ["f", "c", "r"] if action in probs] or list(probs.keys())


def _rank_actions_for_spot(spot: Any, probs: dict[str, float]) -> list[tuple[str, float]]:
    action_order = _action_order_for_spot(spot, probs)
    order_index = {action: idx for idx, action in enumerate(action_order)}
    normalized = _normalize_probs({a: float(probs.get(a, 0.0)) for a in action_order})
    return sorted(normalized.items(), key=lambda item: (-float(item[1]), order_index.get(item[0], 999)))


def _selection_confidence_band(top_probability: float, top_margin: float) -> str:
    if top_probability >= 0.70 or top_margin >= 0.25:
        return "clear"
    if top_margin >= 0.10:
        return "lean"
    return "mixed"


def _selection_metadata(spot: Any, probs: dict[str, float]) -> dict[str, object]:
    ranked = _rank_actions_for_spot(spot, probs)
    if not ranked:
        return {
            "pred_top_action": None,
            "pred_second_action": None,
            "pred_action_confidence": None,
            "pred_second_action_probability": None,
            "pred_top_action_margin": None,
            "selection_confidence_band": None,
            "selection_action_probs": {},
        }

    top_action, top_prob = ranked[0]
    second_action, second_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = float(top_prob) - float(second_prob)
    return {
        "pred_top_action": top_action,
        "pred_second_action": second_action,
        "pred_action_confidence": float(top_prob),
        "pred_second_action_probability": float(second_prob) if second_action is not None else None,
        "pred_top_action_margin": float(margin),
        "selection_confidence_band": _selection_confidence_band(float(top_prob), float(margin)),
        "selection_action_probs": dict(_normalize_probs({a: float(probs.get(a, 0.0)) for a, _ in ranked})),
    }


def _sample_from_probs(spot: Any, probs: dict[str, float]) -> tuple[str, dict[str, float]]:
    """Legacy optional selection mode retained for experiments and comparisons."""
    legal_actions = _action_order_for_spot(spot, probs)
    normalized = _normalize_probs({a: float(probs[a]) for a in legal_actions})
    rng = _rng_for_spot(spot, salt="v5_action_sample")
    labels = list(normalized.keys())
    weights = np.array([normalized[a] for a in labels], dtype=float)
    idx = int(rng.choice(len(labels), p=weights))
    return labels[idx], normalized


def _select_action_from_probs(spot: Any, probs: dict[str, float], *, mode: str = "deterministic_top_action") -> tuple[str | None, dict[str, float], str]:
    if mode in {"weighted_sample", "raw_weighted_sample", "dual_target_weighted_blend"}:
        selected, selection_probs = _sample_from_probs(spot, probs)
        return selected, selection_probs, "weighted_sample"

    selection_probs = _selection_metadata(spot, probs)["selection_action_probs"]
    ranked = _rank_actions_for_spot(spot, probs)
    selected = ranked[0][0] if ranked else None
    return selected, dict(selection_probs), "deterministic_top_action"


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
        px = result.get("p_x")
        pb = result.get("p_b")
        if px is None or pb is None:
            return None
        return {"x": float(px), "b": float(pb)}
    pf = result.get("p_f")
    pc = result.get("p_c")
    pr = result.get("p_r")
    if pf is None or pc is None or pr is None:
        return None
    return {"f": float(pf), "c": float(pc), "r": float(pr)}



def _blend_probs(*, spot: Any, version_probs: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    active_versions = [v for v in MODEL_ORDER_V5 if float(weights.get(v, 0.0)) > 0.0]
    if not active_versions:
        raise ValueError("No active versions found for V5 blend.")

    legal_actions = list(getattr(spot, "legal_actions", []) or [])
    if not legal_actions:
        legal_actions = ["x", "b"] if str(getattr(spot, "node", "")) == "open_action" else ["f", "c", "r"]

    blended = {action: 0.0 for action in legal_actions}
    total_weight = 0.0
    for version in active_versions:
        probs = version_probs.get(version)
        weight = float(weights.get(version, 0.0))
        if probs is None:
            raise FileNotFoundError(f"V5 requires {version} predictions for this spot, but they were unavailable.")
        norm = _normalize_probs({a: float(probs.get(a, 0.0)) for a in legal_actions})
        for action in legal_actions:
            blended[action] += weight * norm[action]
        total_weight += weight

    if total_weight <= 0.0:
        return _normalize_probs({a: 1.0 for a in legal_actions})
    blended = {a: float(v) / total_weight for a, v in blended.items()}
    return _normalize_probs(blended)



def predict_for_spot_v5(
    spot: Any,
    flat_predictors: dict[str, object] | None = None,
    *,
    action_selection_mode: str = "deterministic_top_action",
) -> dict[str, object]:
    metadata = get_v5_metadata()
    flat_predictors = dict(flat_predictors or flatten_predictors_for_model(derive_predictors(spot)))
    predictors_v4 = build_v4_feature_dict(derive_predictors_v3(spot), node=str(spot.node))

    result: dict[str, object] = {
        "p_x": None,
        "p_b": None,
        "p_f": None,
        "p_c": None,
        "p_r": None,
        "p_continue": None,
        "p_raise_given_continue": None,
        "p_reraise_given_continue": None,
        "pred_action": None,
        "pred_top_action": None,
        "pred_second_action": None,
        "pred_action_confidence": None,
        "pred_second_action_probability": None,
        "pred_top_action_margin": None,
        "selection_confidence_band": None,
        "selection_mode": action_selection_mode,
        "temperature": None,
        "raw_action_probs": None,
        "selection_action_probs": None,
        "pred_open_bet_size_pct_pot": None,
        "pred_open_bet_size_raw": None,
        "pred_raise_multiple_vs_facing": None,
        "pred_reraise_multiple_vs_facing": None,
        "pred_raise_to_raw": None,
        "status": "ok",
        "unavailable_reason": None,
        "blend_config_version": metadata["config_version"],
        "blend_config_source": metadata["config_source"],
        "size_model_stack": metadata["size_model_stack"],
        "blend_scope": None,
        "blend_weights": None,
        "expert_versions": None,
        "expert_raw_action_probs": None,
    }

    try:
        weights, scope = get_blend_weights_v5(
            villain_type=str(spot.villain_type),
            node=str(spot.node),
            street=str(getattr(spot, "street", "")),
        )
        active_versions = [version for version in MODEL_ORDER_V5 if float(weights.get(version, 0.0)) > 0.0]

        version_results = {
            "v1": predict_for_spot_v1(spot, flat_predictors),
            "v2": predict_for_spot_v2(spot, predictors_v4),
            "v3": predict_for_spot_v3(spot, flat_predictors, use_temperature=False),
            "v4": predict_for_spot_v4(spot, flat_predictors),
        }
        version_probs: dict[str, dict[str, float] | None] = {
            "v1": _extract_probs_v1(spot, version_results["v1"]),
            "v2": _extract_probs_soft(spot, version_results["v2"]),
            "v3": _extract_probs_soft(spot, version_results["v3"]),
            "v4": _extract_probs_soft(spot, version_results["v4"]),
        }

        raw = _blend_probs(spot=spot, version_probs=version_probs, weights=weights)
        selected_action, selection_probs, resolved_selection_mode = _select_action_from_probs(
            spot,
            raw,
            mode=action_selection_mode,
        )
        selection_meta = _selection_metadata(spot, raw)

        result["raw_action_probs"] = dict(raw)
        result["selection_action_probs"] = dict(selection_probs)
        result["pred_action"] = selected_action
        result["pred_top_action"] = selection_meta["pred_top_action"]
        result["pred_second_action"] = selection_meta["pred_second_action"]
        result["pred_action_confidence"] = selection_meta["pred_action_confidence"]
        result["pred_second_action_probability"] = selection_meta["pred_second_action_probability"]
        result["pred_top_action_margin"] = selection_meta["pred_top_action_margin"]
        result["selection_confidence_band"] = selection_meta["selection_confidence_band"]
        result["selection_mode"] = resolved_selection_mode
        result["blend_scope"] = scope
        result["blend_weights"] = dict(weights)
        result["expert_versions"] = list(active_versions)
        result["expert_raw_action_probs"] = {
            version: dict(_normalize_probs({a: float(version_probs[version].get(a, 0.0)) for a in raw.keys()}))
            for version in active_versions
            if version_probs.get(version) is not None
        }

        if str(spot.node) == "open_action":
            result["p_x"] = float(raw.get("x", 0.0))
            result["p_b"] = float(raw.get("b", 0.0))
        else:
            p_f = float(raw.get("f", 0.0))
            p_c = float(raw.get("c", 0.0))
            p_r = float(raw.get("r", 0.0))
            p_continue = float(p_c + p_r)
            result["p_f"] = p_f
            result["p_c"] = p_c
            result["p_r"] = p_r
            result["p_continue"] = p_continue
            if str(spot.node) == "facing_bet":
                result["p_raise_given_continue"] = float(0.0 if p_continue <= 1e-9 else p_r / p_continue)
            else:
                result["p_reraise_given_continue"] = float(0.0 if p_continue <= 1e-9 else p_r / p_continue)

        try:
            from lab.model_inference_size_v2 import predict_size_v2_for_spot
            size_result = predict_size_v2_for_spot(spot, flat_predictors)
        except Exception:
            size_result = {}
        result["pred_open_bet_size_pct_pot"] = size_result.get("pred_open_bet_size_pct_pot_v2")
        result["pred_open_bet_size_raw"] = size_result.get("pred_open_bet_size_raw_v2")
        result["pred_raise_multiple_vs_facing"] = size_result.get("pred_raise_multiple_vs_facing_v2")
        result["pred_reraise_multiple_vs_facing"] = size_result.get("pred_reraise_multiple_vs_facing_v2")
        result["pred_raise_to_raw"] = size_result.get("pred_raise_to_raw_v2")
        return result
    except Exception as exc:
        result["status"] = "unavailable"
        result["unavailable_reason"] = str(exc)
        return result
