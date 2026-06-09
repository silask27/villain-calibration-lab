from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.action_model_features_v7 import ACTIONS_BY_NODE_V7, build_action_features_v7
from lab.features import derive_predictors, flatten_predictors_for_model
from lab import model_inference as shared_model_inference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V4 = PROJECT_ROOT / "data" / "trained_models_v4"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR_V4 / "open_action_prob_model_v4.pkl"
FACING_BET_STAGE1_MODEL_FILE = TRAINED_MODELS_DIR_V4 / "facing_bet_continue_prob_model_v4.pkl"
FACING_BET_STAGE2_MODEL_FILE = TRAINED_MODELS_DIR_V4 / "facing_bet_raise_given_continue_prob_model_v4.pkl"
FACING_RAISE_STAGE1_MODEL_FILE = TRAINED_MODELS_DIR_V4 / "facing_raise_continue_prob_model_v4.pkl"
FACING_RAISE_STAGE2_MODEL_FILE = TRAINED_MODELS_DIR_V4 / "facing_raise_reraise_given_continue_prob_model_v4.pkl"

REQUIRED_ACTION_MODEL_PATHS_V4 = [
    OPEN_ACTION_MODEL_FILE,
    FACING_BET_STAGE1_MODEL_FILE,
    FACING_BET_STAGE2_MODEL_FILE,
    FACING_RAISE_STAGE1_MODEL_FILE,
    FACING_RAISE_STAGE2_MODEL_FILE,
]


@lru_cache(maxsize=None)
def load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def ensure_required_action_artifacts_exist_v4() -> None:
    missing = [str(path) for path in REQUIRED_ACTION_MODEL_PATHS_V4 if not path.exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing trained V4 action model artifacts. Train V4 models first.\n"
            f"  - {joined}"
        )


def _prepare_encoded_frame(flat_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    raw_columns = list(artifact["feature_columns_raw"])
    categorical_columns = list(artifact.get("categorical_feature_columns", []))
    data: dict[str, object] = {}
    for col in raw_columns:
        value = flat_predictors.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            data[col] = "NA" if value is None else str(value)
        else:
            data[col] = 0.0 if value is None else value
    frame_raw = pd.DataFrame([data], columns=raw_columns)
    frame_enc = pd.get_dummies(frame_raw, columns=categorical_columns, dummy_na=False)
    frame_enc = frame_enc.reindex(columns=artifact["feature_columns_encoded"], fill_value=0.0).astype(float)
    return frame_enc


def _predict_regression_value(flat_predictors: dict[str, object], artifact: dict) -> float:
    frame = _prepare_encoded_frame(flat_predictors, artifact)
    model = artifact["model"]
    pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)[0]
    return float(pred)


def _clip_prob(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(v)) for v in probs.values()))
    if total <= 0.0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: max(0.0, float(v)) / total for k, v in probs.items()}


def _with_v3_prior_features(spot: Any, flat_predictors: dict[str, object]) -> dict[str, object]:
    out = dict(flat_predictors)
    node = str(getattr(spot, "node", ""))
    actions = ACTIONS_BY_NODE_V7.get(node, [])
    if actions and all(out.get(f"v6_prior_p_{action}") is not None for action in actions):
        return out
    try:
        from lab.features_v3 import derive_predictors_v3
        from lab.model_features_v4 import build_v4_feature_dict
        from lab.model_inference import extract_action_probabilities, predict_for_spot as predict_for_spot_v1
        from lab.model_inference_v2 import predict_for_spot_v2
        from lab.model_inference_v3 import predict_for_spot_v3

        version_probs: dict[str, dict[str, float]] = {}
        try:
            version_probs["v1"] = extract_action_probabilities(spot, predict_for_spot_v1(spot, flat_predictors))
        except Exception:
            version_probs["v1"] = {}
        try:
            predictors_v2 = build_v4_feature_dict(derive_predictors_v3(spot), node=node)
            version_probs["v2"] = dict(predict_for_spot_v2(spot, predictors_v2).get("raw_action_probs") or {})
        except Exception:
            version_probs["v2"] = {}
        try:
            version_probs["v3"] = dict(predict_for_spot_v3(spot, flat_predictors, use_temperature=False).get("raw_action_probs") or {})
        except Exception:
            version_probs["v3"] = {}
        prior_weights = {"v1": 0.40, "v2": 0.50, "v3": 0.10}
        probs = {action: 0.0 for action in actions}
        for version, weight in prior_weights.items():
            norm = _normalize_probs({action: float(version_probs.get(version, {}).get(action, 0.0)) for action in actions})
            for action in actions:
                probs[action] += float(weight) * norm[action]
        probs = _normalize_probs(probs)
        for action in actions:
            out[f"v6_prior_p_{action}"] = probs.get(action)
        out["v6_prior_top_action"] = max(probs, key=probs.get)
    except Exception:
        pass
    return out


def _prepare_direct_frame(spot: Any, flat_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    source = build_action_features_v7(spot=spot, raw_context=_with_v3_prior_features(spot, flat_predictors))
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))
    row: dict[str, object] = {}
    for col in feature_columns:
        value = source.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = 0.0 if value is None else value
    return pd.DataFrame([row], columns=feature_columns)


def _predict_direct_probs(spot: Any, flat_predictors: dict[str, object], artifact: dict) -> dict[str, float]:
    actions = list(artifact["actions"])
    frame = _prepare_direct_frame(spot, flat_predictors, artifact)
    pred = np.asarray(artifact["model"].predict(frame), dtype=float).reshape(-1)
    raw = _normalize_probs({action: float(value) for action, value in zip(actions, pred)})
    alpha = float(artifact.get("prior_blend_alpha") or 0.0)
    if alpha > 0.0:
        prior_features = _with_v3_prior_features(spot, flat_predictors)
        priors = _normalize_probs({action: float(prior_features.get(f"v6_prior_p_{action}") or 0.0) for action in actions})
        raw = _normalize_probs({action: (1.0 - alpha) * raw[action] + alpha * priors[action] for action in actions})
    legal_actions = [action for action in list(getattr(spot, "legal_actions", []) or []) if action in actions]
    if legal_actions and set(legal_actions) != set(actions):
        raw = _normalize_probs({action: raw.get(action, 0.0) if action in legal_actions else 0.0 for action in actions})
    return raw


def _rank_actions(actions: list[str], probs: dict[str, float]) -> list[tuple[str, float]]:
    order = {action: idx for idx, action in enumerate(actions)}
    norm = _normalize_probs({action: probs.get(action, 0.0) for action in actions})
    return sorted(norm.items(), key=lambda item: (-item[1], order[item[0]]))


def _guarded_select(actions: list[str], probs: dict[str, float]) -> dict[str, object]:
    ranked = _rank_actions(actions, probs)
    top_action, top_prob = ranked[0]
    second_action, second_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = float(top_prob - second_prob)
    if top_prob >= 0.75:
        selected = top_action
        mode = "guarded_sampler_top_prob_lock"
        selection_probs = {action: 1.0 if action == top_action else 0.0 for action in actions}
    else:
        eligible = {action: probability for action, probability in _normalize_probs(probs).items() if probability >= 0.12}
        if len(eligible) <= 1:
            selected = top_action
            mode = "guarded_sampler_single_eligible"
            selection_probs = {action: 1.0 if action == top_action else 0.0 for action in actions}
        elif margin >= 0.35:
            selected = top_action
            mode = "guarded_sampler_margin_lock"
            selection_probs = {action: 1.0 if action == top_action else 0.0 for action in actions}
        else:
            selection_probs = _normalize_probs(eligible)
            labels = list(selection_probs)
            weights = np.array([selection_probs[label] for label in labels], dtype=float)
            selected = str(np.random.default_rng().choice(labels, p=weights))
            mode = "guarded_sampler"
            selection_probs = {action: float(selection_probs.get(action, 0.0)) for action in actions}
    return {
        "pred_action": selected,
        "pred_top_action": top_action,
        "pred_action_confidence": float(top_prob),
        "pred_second_action": second_action,
        "pred_top_action_margin": margin,
        "selection_mode": mode,
        "selection_action_probs": selection_probs,
    }


def _rng_for_spot(spot: Any, *, salt: str) -> np.random.Generator:
    spot_id = str(getattr(spot, "spot_id", ""))
    raw = f"{salt}:{spot_id}".encode("utf-8")
    seed = int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**63 - 1)
    return np.random.default_rng(seed)


def _sample_from_probs(spot: Any, probs: dict[str, float]) -> tuple[str, dict[str, float]]:
    legal_actions = [action for action in getattr(spot, "legal_actions", []) if action in probs]
    if not legal_actions:
        legal_actions = list(probs.keys())
    normalized = _normalize_probs({a: float(probs[a]) for a in legal_actions})
    rng = _rng_for_spot(spot, salt="v4_action_sample")
    labels = list(normalized.keys())
    weights = np.array([normalized[a] for a in labels], dtype=float)
    idx = int(rng.choice(len(labels), p=weights))
    return labels[idx], normalized


def _shared_size_prediction(spot: Any) -> dict[str, object]:
    shared_predictors = flatten_predictors_for_model(derive_predictors(spot))
    return shared_model_inference.predict_for_spot(spot, shared_predictors)


def predict_for_spot_v4(spot: Any, flat_predictors: dict[str, object]) -> dict[str, object]:
    result = {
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
        "pred_action_confidence": None,
        "selection_mode": "raw_weighted_sample",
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
    }
    primary_path = {
        "open_action": OPEN_ACTION_MODEL_FILE,
        "facing_bet": FACING_BET_STAGE1_MODEL_FILE,
        "facing_raise": FACING_RAISE_STAGE1_MODEL_FILE,
    }.get(str(spot.node))
    direct_artifact = load_artifact(primary_path) if primary_path is not None else None
    if isinstance(direct_artifact, dict) and direct_artifact.get("model_type") == "direct_action_distribution_v4_optimized":
        actions = list(direct_artifact["actions"])
        raw = _predict_direct_probs(spot, flat_predictors, direct_artifact)
        result.update(_guarded_select(actions, raw))
        result["raw_action_probs"] = dict(raw)
        if spot.node == "open_action":
            result["p_x"] = raw.get("x", 0.0)
            result["p_b"] = raw.get("b", 0.0)
            shared_size = _shared_size_prediction(spot)
            result["pred_open_bet_size_pct_pot"] = shared_size.get("pred_open_bet_size_pct_pot")
            result["pred_open_bet_size_raw"] = shared_size.get("pred_open_bet_size_raw")
        else:
            p_f = raw.get("f", 0.0)
            p_c = raw.get("c", 0.0)
            p_r = raw.get("r", 0.0)
            p_continue = p_c + p_r
            result["p_f"] = p_f
            result["p_c"] = p_c
            result["p_r"] = p_r
            result["p_continue"] = p_continue
            if spot.node == "facing_bet":
                result["p_raise_given_continue"] = 0.0 if p_continue <= 1e-9 else p_r / p_continue
                shared_size = _shared_size_prediction(spot)
                result["pred_raise_multiple_vs_facing"] = shared_size.get("pred_raise_multiple_vs_facing")
                result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
            else:
                result["p_reraise_given_continue"] = 0.0 if p_continue <= 1e-9 else p_r / p_continue
                shared_size = _shared_size_prediction(spot)
                result["pred_reraise_multiple_vs_facing"] = shared_size.get("pred_reraise_multiple_vs_facing")
                result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        result["model_version"] = "v4_optimized"
        return result

    if spot.node == "open_action":
        artifact = load_artifact(OPEN_ACTION_MODEL_FILE)
        if artifact is None:
            result["status"] = "unavailable"
            result["unavailable_reason"] = f"Missing V4 artifact: {OPEN_ACTION_MODEL_FILE.name}"
            return result
        p_b = _clip_prob(_predict_regression_value(flat_predictors, artifact))
        p_x = float(1.0 - p_b)
        raw = _normalize_probs({"x": p_x, "b": p_b})
        selected, selection_probs = _sample_from_probs(spot, raw)
        top = max(raw, key=raw.get)
        result["p_x"] = raw["x"]
        result["p_b"] = raw["b"]
        result["raw_action_probs"] = dict(raw)
        result["selection_action_probs"] = dict(selection_probs)
        result["pred_action"] = selected
        result["pred_top_action"] = top
        result["pred_action_confidence"] = raw[top]
        shared_size = _shared_size_prediction(spot)
        result["pred_open_bet_size_pct_pot"] = shared_size.get("pred_open_bet_size_pct_pot")
        result["pred_open_bet_size_raw"] = shared_size.get("pred_open_bet_size_raw")
        return result

    if spot.node == "facing_bet":
        stage1 = load_artifact(FACING_BET_STAGE1_MODEL_FILE)
        stage2 = load_artifact(FACING_BET_STAGE2_MODEL_FILE)
        if stage1 is None or stage2 is None:
            result["status"] = "unavailable"
            missing = []
            if stage1 is None:
                missing.append(FACING_BET_STAGE1_MODEL_FILE.name)
            if stage2 is None:
                missing.append(FACING_BET_STAGE2_MODEL_FILE.name)
            result["unavailable_reason"] = "Missing V4 artifact(s): " + ", ".join(missing)
            return result
        p_continue = _clip_prob(_predict_regression_value(flat_predictors, stage1))
        p_rgc = _clip_prob(_predict_regression_value(flat_predictors, stage2))
        raw = _normalize_probs({"f": 1.0 - p_continue, "c": max(0.0, p_continue - (p_continue * p_rgc)), "r": p_continue * p_rgc})
        selected, selection_probs = _sample_from_probs(spot, raw)
        top = max(raw, key=raw.get)
        result.update({
            "p_f": raw["f"],
            "p_c": raw["c"],
            "p_r": raw["r"],
            "p_continue": p_continue,
            "p_raise_given_continue": p_rgc,
            "raw_action_probs": dict(raw),
            "selection_action_probs": dict(selection_probs),
            "pred_action": selected,
            "pred_top_action": top,
            "pred_action_confidence": raw[top],
        })
        shared_size = _shared_size_prediction(spot)
        result["pred_raise_multiple_vs_facing"] = shared_size.get("pred_raise_multiple_vs_facing")
        result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        return result

    if spot.node == "facing_raise":
        stage1 = load_artifact(FACING_RAISE_STAGE1_MODEL_FILE)
        stage2 = load_artifact(FACING_RAISE_STAGE2_MODEL_FILE)
        if stage1 is None or stage2 is None:
            result["status"] = "unavailable"
            missing = []
            if stage1 is None:
                missing.append(FACING_RAISE_STAGE1_MODEL_FILE.name)
            if stage2 is None:
                missing.append(FACING_RAISE_STAGE2_MODEL_FILE.name)
            result["unavailable_reason"] = "Missing V4 artifact(s): " + ", ".join(missing)
            return result
        p_continue = _clip_prob(_predict_regression_value(flat_predictors, stage1))
        p_rrgc = _clip_prob(_predict_regression_value(flat_predictors, stage2))
        raw = _normalize_probs({"f": 1.0 - p_continue, "c": max(0.0, p_continue - (p_continue * p_rrgc)), "r": p_continue * p_rrgc})
        selected, selection_probs = _sample_from_probs(spot, raw)
        top = max(raw, key=raw.get)
        result.update({
            "p_f": raw["f"],
            "p_c": raw["c"],
            "p_r": raw["r"],
            "p_continue": p_continue,
            "p_reraise_given_continue": p_rrgc,
            "raw_action_probs": dict(raw),
            "selection_action_probs": dict(selection_probs),
            "pred_action": selected,
            "pred_top_action": top,
            "pred_action_confidence": raw[top],
        })
        shared_size = _shared_size_prediction(spot)
        result["pred_reraise_multiple_vs_facing"] = shared_size.get("pred_reraise_multiple_vs_facing")
        result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        return result

    return result
