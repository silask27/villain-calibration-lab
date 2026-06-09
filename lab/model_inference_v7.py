from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.action_model_features_v7 import ACTIONS_BY_NODE_V7, build_action_features_v7
from lab.features import derive_predictors, flatten_predictors_for_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models_v7"
MODEL_PATH_BY_NODE = {
    "open_action": TRAINED_MODELS_DIR / "open_action_model_v7.pkl",
    "facing_bet": TRAINED_MODELS_DIR / "facing_bet_model_v7.pkl",
    "facing_raise": TRAINED_MODELS_DIR / "facing_raise_model_v7.pkl",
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


def ensure_required_action_artifacts_exist_v7() -> None:
    missing = [str(path) for path in MODEL_PATH_BY_NODE.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing trained v7 action artifacts:\n  - " + "\n  - ".join(missing))


def _normalize_probs(probs: dict[str, float], actions: list[str]) -> dict[str, float]:
    cleaned = {action: max(0.0, float(probs.get(action, 0.0))) for action in actions}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {action: 1.0 / len(actions) for action in actions}
    return {action: value / total for action, value in cleaned.items()}


def _build_one_row_frame(spot: Any, flat_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))
    features = build_action_features_v7(spot=spot, raw_context=flat_predictors)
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


def _with_v6_prior_features(spot: Any, flat_predictors: dict[str, object]) -> dict[str, object]:
    out = dict(flat_predictors)
    node = str(getattr(spot, "node", ""))
    actions = ACTIONS_BY_NODE_V7.get(node, [])
    if actions and all(out.get(f"v6_prior_p_{action}") is not None for action in actions):
        return out
    try:
        from lab.model_inference_v4 import predict_for_spot_v4

        prior = predict_for_spot_v4(spot, flat_predictors)
        probs = dict(prior.get("raw_action_probs") or {})
        for action in actions:
            out[f"v6_prior_p_{action}"] = probs.get(action)
        out["v6_prior_top_action"] = prior.get("pred_top_action")
    except Exception:
        pass
    return out


def _rank_actions(actions: list[str], probs: dict[str, float]) -> list[tuple[str, float]]:
    order = {action: idx for idx, action in enumerate(actions)}
    norm = _normalize_probs(probs, actions)
    return sorted(norm.items(), key=lambda item: (-item[1], order[item[0]]))


def _one_hot_selection(actions: list[str], selected_action: str) -> dict[str, float]:
    return {action: 1.0 if action == selected_action else 0.0 for action in actions}


def _guarded_sampler_metadata(actions: list[str], probs: dict[str, float], *, rng: np.random.Generator | None = None) -> dict[str, object]:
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
        mode = "guarded_sampler_top_prob_lock"
        selected = top_action
        selection_probs = _one_hot_selection(actions, top_action)
    else:
        eligible = {action: probability for action, probability in normalized.items() if float(probability) >= GUARDED_SAMPLER_MIN_SAMPLE_PROB}
        if len(eligible) <= 1:
            mode = "guarded_sampler_single_eligible"
            selected = top_action
            selection_probs = _one_hot_selection(actions, top_action)
        elif margin >= GUARDED_SAMPLER_MARGIN_LOCK:
            mode = "guarded_sampler_margin_lock"
            selected = top_action
            selection_probs = _one_hot_selection(actions, top_action)
        else:
            selection_probs = _normalize_probs(eligible, list(eligible))
            selection_actions = list(selection_probs)
            weights = np.array([float(selection_probs[action]) for action in selection_actions], dtype=float)
            chooser = rng or np.random.default_rng()
            selected = str(chooser.choice(selection_actions, p=weights))
            selection_probs = {action: float(selection_probs.get(action, 0.0)) for action in actions}
            mode = "guarded_sampler"
    return {
        "pred_action": selected,
        "pred_top_action": top_action,
        "pred_second_action": second_action,
        "pred_action_confidence": float(top_prob),
        "pred_selected_action_probability": float(normalized.get(selected, 0.0)),
        "pred_top_action_margin": margin,
        "selection_mode": mode,
        "selection_action_probs": selection_probs,
    }


def predict_for_spot_v7(
    spot: Any,
    flat_predictors: dict[str, object] | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    flat_predictors = dict(flat_predictors or flatten_predictors_for_model(derive_predictors(spot)))
    flat_predictors = _with_v6_prior_features(spot, flat_predictors)
    node = str(spot.node)
    actions = ACTIONS_BY_NODE_V7[node]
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
        "status": "ok", "unavailable_reason": None, "model_version": "v7",
    }
    if artifact is None:
        result["status"] = "unavailable"
        result["unavailable_reason"] = f"missing v7 artifact for node {node}"
        return result
    try:
        frame = _build_one_row_frame(spot, flat_predictors, artifact)
        pred = np.asarray(artifact["model"].predict(frame), dtype=float).reshape(-1)
        raw = _normalize_probs({action: float(value) for action, value in zip(actions, pred)}, actions)
        alpha = float(artifact.get("prior_blend_alpha") or 0.0)
        if alpha > 0.0:
            prior_probs = _normalize_probs({action: float(flat_predictors.get(f"v6_prior_p_{action}") or 0.0) for action in actions}, actions)
            raw = _normalize_probs({action: (1.0 - alpha) * raw[action] + alpha * prior_probs[action] for action in actions}, actions)
        legal_actions = [action for action in list(getattr(spot, "legal_actions", []) or []) if action in actions]
        if legal_actions and set(legal_actions) != set(actions):
            raw = _normalize_probs(
                {action: raw.get(action, 0.0) if action in legal_actions else 0.0 for action in actions},
                actions,
            )
        result.update(_guarded_sampler_metadata(actions, raw, rng=rng))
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
            from lab.model_inference_size_v4 import predict_size_v4_for_spot
            size_result = predict_size_v4_for_spot(spot, flat_predictors)
            result.update(size_result)
            result["pred_open_bet_size_pct_pot"] = size_result.get("pred_open_bet_size_pct_pot_v4")
            result["pred_open_bet_size_raw"] = size_result.get("pred_open_bet_size_raw_v4")
            result["pred_raise_multiple_vs_facing"] = size_result.get("pred_raise_multiple_vs_facing_v4")
            result["pred_reraise_multiple_vs_facing"] = size_result.get("pred_reraise_multiple_vs_facing_v4")
            result["pred_raise_to_raw"] = size_result.get("pred_raise_to_raw_v4")
        except Exception:
            pass
        return result
    except Exception as exc:
        result["status"] = "unavailable"
        result["unavailable_reason"] = str(exc)
        return result
