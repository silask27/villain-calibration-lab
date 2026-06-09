from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import FEATURE_VERSION_V4, build_v4_feature_dict
from lab import model_inference as shared_model_inference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models_v2"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model_v2.pkl"
FACING_BET_STAGE1_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model_v2.pkl"
FACING_BET_STAGE2_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model_v2.pkl"
FACING_RAISE_STAGE1_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model_v2.pkl"
FACING_RAISE_STAGE2_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model_v2.pkl"

REQUIRED_ACTION_MODEL_PATHS = [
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


def ensure_required_action_artifacts_exist_v2() -> None:
    missing = [str(path) for path in REQUIRED_ACTION_MODEL_PATHS if not path.exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing trained V2 action model artifacts. Train V2 models first.\n"
            f"  - {joined}"
        )


def _build_one_row_frame(raw_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))
    row: dict[str, object] = {}
    for col in feature_columns:
        value = raw_predictors.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = value
    return pd.DataFrame([row], columns=feature_columns)


def _predict_binary_probs(raw_predictors: dict[str, object], artifact: dict) -> dict[str, float]:
    frame = _build_one_row_frame(raw_predictors, artifact)
    model = artifact["model"]
    probs = np.asarray(model.predict_proba(frame), dtype=float).reshape(-1)
    classes = list(artifact["classes"])
    return {label: float(probs[classes.index(label)]) for label in classes}


def _prepare_feature_dict(spot: Any, raw_predictors: dict[str, object]) -> dict[str, object]:
    if str(raw_predictors.get("feature_version")) == FEATURE_VERSION_V4:
        return dict(raw_predictors)
    predictors_v3 = derive_predictors_v3(spot)
    return build_v4_feature_dict(predictors_v3, node=str(spot.node))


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


def sample_action_from_probabilities_v2(spot: Any, model_result: dict[str, object], rng: np.random.Generator | None = None) -> tuple[str, dict[str, float]]:
    probs = extract_action_probabilities_v2(spot, model_result)
    legal_actions = [action for action in getattr(spot, "legal_actions", []) if action in probs]
    if not legal_actions:
        legal_actions = list(probs.keys())
    normalized = _normalize_probs({a: float(probs[a]) for a in legal_actions})
    rng = rng or _rng_for_spot(spot, salt="v2_action_sample")
    labels = list(normalized.keys())
    weights = np.array([normalized[a] for a in labels], dtype=float)
    idx = int(rng.choice(len(labels), p=weights))
    return labels[idx], normalized


def _shared_size_prediction(spot: Any) -> dict[str, object]:
    from lab.features import derive_predictors, flatten_predictors_for_model
    shared_predictors = flatten_predictors_for_model(derive_predictors(spot))
    return shared_model_inference.predict_for_spot(spot, shared_predictors)


def predict_for_spot_v2(spot: Any, raw_predictors: dict[str, object]) -> dict[str, object]:
    prepared = _prepare_feature_dict(spot, raw_predictors)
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
        "selection_mode": None,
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

    if spot.node == "open_action":
        artifact = load_artifact(OPEN_ACTION_MODEL_FILE)
        if artifact is None:
            result["status"] = "unavailable"
            result["unavailable_reason"] = f"Missing V2 artifact: {OPEN_ACTION_MODEL_FILE.name}"
            return result
        probs = _predict_binary_probs(prepared, artifact)
        norm = _normalize_probs({"x": float(probs.get("x", 0.0)), "b": float(probs.get("b", 0.0))})
        top = max(norm, key=norm.get)
        selected, selection_probs = sample_action_from_probabilities_v2(
            spot,
            {"p_x": norm["x"], "p_b": norm["b"]},
        )
        result.update({
            "p_x": norm["x"],
            "p_b": norm["b"],
            "pred_action": selected,
            "pred_top_action": top,
            "pred_action_confidence": norm[top],
            "selection_mode": "raw_weighted_sample",
            "raw_action_probs": dict(norm),
            "selection_action_probs": dict(selection_probs),
        })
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
            result["unavailable_reason"] = "Missing V2 artifact(s): " + ", ".join(missing)
            return result
        stage1_probs = _predict_binary_probs(prepared, stage1)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))
        stage2_probs = _predict_binary_probs(prepared, stage2)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))
        norm = _normalize_probs({
            "f": p_f,
            "c": p_continue * p_c_given_continue,
            "r": p_continue * p_r_given_continue,
        })
        top = max(norm, key=norm.get)
        selected, selection_probs = sample_action_from_probabilities_v2(
            spot,
            {"p_f": norm["f"], "p_c": norm["c"], "p_r": norm["r"]},
        )
        result.update({
            "p_f": norm["f"],
            "p_c": norm["c"],
            "p_r": norm["r"],
            "p_continue": p_continue,
            "p_raise_given_continue": p_r_given_continue,
            "pred_action": selected,
            "pred_top_action": top,
            "pred_action_confidence": norm[top],
            "selection_mode": "raw_weighted_sample",
            "raw_action_probs": dict(norm),
            "selection_action_probs": dict(selection_probs),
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
            result["unavailable_reason"] = "Missing V2 artifact(s): " + ", ".join(missing)
            return result
        stage1_probs = _predict_binary_probs(prepared, stage1)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))
        stage2_probs = _predict_binary_probs(prepared, stage2)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))
        norm = _normalize_probs({
            "f": p_f,
            "c": p_continue * p_c_given_continue,
            "r": p_continue * p_r_given_continue,
        })
        top = max(norm, key=norm.get)
        selected, selection_probs = sample_action_from_probabilities_v2(
            spot,
            {"p_f": norm["f"], "p_c": norm["c"], "p_r": norm["r"]},
        )
        result.update({
            "p_f": norm["f"],
            "p_c": norm["c"],
            "p_r": norm["r"],
            "p_continue": p_continue,
            "p_reraise_given_continue": p_r_given_continue,
            "pred_action": selected,
            "pred_top_action": top,
            "pred_action_confidence": norm[top],
            "selection_mode": "raw_weighted_sample",
            "raw_action_probs": dict(norm),
            "selection_action_probs": dict(selection_probs),
        })
        shared_size = _shared_size_prediction(spot)
        result["pred_reraise_multiple_vs_facing"] = shared_size.get("pred_reraise_multiple_vs_facing")
        result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        return result

    return result


def extract_action_probabilities_v2(spot: Any, model_result: dict[str, object]) -> dict[str, float]:
    if spot.node == "open_action":
        return {"x": float(model_result.get("p_x") or 0.0), "b": float(model_result.get("p_b") or 0.0)}
    return {
        "f": float(model_result.get("p_f") or 0.0),
        "c": float(model_result.get("p_c") or 0.0),
        "r": float(model_result.get("p_r") or 0.0),
    }
