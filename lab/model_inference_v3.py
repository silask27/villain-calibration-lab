from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.features import derive_predictors, flatten_predictors_for_model
from lab import model_inference as shared_model_inference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V3 = PROJECT_ROOT / "data" / "trained_models_v3"

OPEN_ACTION_PROB_MODEL_FILE = TRAINED_MODELS_DIR_V3 / "open_action_prob_model_v3.pkl"
FACING_BET_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR_V3 / "facing_bet_continue_prob_model_v3.pkl"
FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR_V3 / "facing_bet_raise_given_continue_prob_model_v3.pkl"
FACING_RAISE_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR_V3 / "facing_raise_continue_prob_model_v3.pkl"
FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR_V3 / "facing_raise_reraise_given_continue_prob_model_v3.pkl"

REQUIRED_ACTION_MODEL_PATHS_V3 = [
    OPEN_ACTION_PROB_MODEL_FILE,
    FACING_BET_CONTINUE_MODEL_FILE,
    FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE,
    FACING_RAISE_CONTINUE_MODEL_FILE,
    FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE,
]


@lru_cache(maxsize=None)
def load_artifact_v3(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def ensure_required_action_artifacts_exist_v3() -> None:
    missing = [str(path) for path in REQUIRED_ACTION_MODEL_PATHS_V3 if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required v3 action model artifacts:\n  - " + "\n  - ".join(missing))


def _clip_prob(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(v)) for v in probs.values()))
    if total <= 0.0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: max(0.0, float(v)) / total for k, v in probs.items()}


def _prepare_feature_dict(raw_predictors: dict[str, object], *, node: str) -> dict[str, object]:
    _ = node
    return dict(raw_predictors)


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
            row[col] = 0.0 if value is None else value
    return pd.DataFrame([row], columns=feature_columns)


def _predict_regression_value(raw_predictors: dict[str, object], artifact: dict) -> float:
    frame = _build_one_row_frame(raw_predictors, artifact)
    pred = np.asarray(artifact["model"].predict(frame), dtype=float).reshape(-1)[0]
    return float(pred)


def _rng_for_spot(spot: Any, *, salt: str) -> np.random.Generator:
    spot_id = str(getattr(spot, "spot_id", ""))
    raw = f"{salt}:{spot_id}".encode("utf-8")
    seed = int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**63 - 1)
    return np.random.default_rng(seed)


def sample_action_from_probs_v3(
    *,
    raw_probs: dict[str, float],
    rng: np.random.Generator | None = None,
    spot: Any | None = None,
) -> dict[str, object]:
    rng = rng or (_rng_for_spot(spot, salt="v3_action_sample") if spot is not None else np.random.default_rng())
    normalized = _normalize_probs(raw_probs)
    labels = list(normalized.keys())
    probs = np.asarray([normalized[label] for label in labels], dtype=float)
    idx = int(rng.choice(len(labels), p=probs))
    return {
        "selected_action": labels[idx],
        "selection_mode": "raw_weighted_sample",
        "raw_action_probs": normalized,
        "selection_action_probs": normalized,
        "temperature": None,
    }


def _shared_size_prediction(spot: Any) -> dict[str, object]:
    shared_predictors = flatten_predictors_for_model(derive_predictors(spot))
    return shared_model_inference.predict_for_spot(spot, shared_predictors)


def predict_for_spot_v3(
    spot: Any,
    flat_predictors: dict[str, object],
    *,
    rng: np.random.Generator | None = None,
    use_temperature: bool = False,
) -> dict[str, object]:
    _ = use_temperature

    prepared = _prepare_feature_dict(flat_predictors, node=str(spot.node))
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
        artifact = load_artifact_v3(OPEN_ACTION_PROB_MODEL_FILE)
        if artifact is None:
            result["status"] = "unavailable"
            result["unavailable_reason"] = f"Missing v3 artifact: {OPEN_ACTION_PROB_MODEL_FILE.name}"
            return result
        p_b = _clip_prob(_predict_regression_value(prepared, artifact))
        p_x = float(1.0 - p_b)
        norm = _normalize_probs({"x": p_x, "b": p_b})
        selection = sample_action_from_probs_v3(raw_probs=norm, rng=rng, spot=spot)
        result.update(
            {
                "p_x": norm["x"],
                "p_b": norm["b"],
                "pred_action": selection["selected_action"],
                "pred_top_action": max(norm, key=norm.get),
                "pred_action_confidence": max(norm.values()),
                "selection_mode": selection["selection_mode"],
                "temperature": None,
                "raw_action_probs": selection["raw_action_probs"],
                "selection_action_probs": selection["selection_action_probs"],
            }
        )
        shared_size = _shared_size_prediction(spot)
        result["pred_open_bet_size_pct_pot"] = shared_size.get("pred_open_bet_size_pct_pot")
        result["pred_open_bet_size_raw"] = shared_size.get("pred_open_bet_size_raw")
        return result

    if spot.node == "facing_bet":
        stage1 = load_artifact_v3(FACING_BET_CONTINUE_MODEL_FILE)
        stage2 = load_artifact_v3(FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE)
        if stage1 is None or stage2 is None:
            missing = []
            if stage1 is None:
                missing.append(FACING_BET_CONTINUE_MODEL_FILE.name)
            if stage2 is None:
                missing.append(FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE.name)
            result["status"] = "unavailable"
            result["unavailable_reason"] = "Missing v3 artifact(s): " + ", ".join(missing)
            return result
        p_continue = _clip_prob(_predict_regression_value(prepared, stage1))
        p_raise_given_continue = _clip_prob(_predict_regression_value(prepared, stage2))
        p_f = 1.0 - p_continue
        p_r = p_continue * p_raise_given_continue
        p_c = max(0.0, p_continue - p_r)
        norm = _normalize_probs({"f": p_f, "c": p_c, "r": p_r})
        selection = sample_action_from_probs_v3(raw_probs=norm, rng=rng, spot=spot)
        result.update(
            {
                "p_f": norm["f"],
                "p_c": norm["c"],
                "p_r": norm["r"],
                "p_continue": float(p_continue),
                "p_raise_given_continue": float(p_raise_given_continue),
                "pred_action": selection["selected_action"],
                "pred_top_action": max(norm, key=norm.get),
                "pred_action_confidence": max(norm.values()),
                "selection_mode": selection["selection_mode"],
                "temperature": None,
                "raw_action_probs": selection["raw_action_probs"],
                "selection_action_probs": selection["selection_action_probs"],
            }
        )
        shared_size = _shared_size_prediction(spot)
        result["pred_raise_multiple_vs_facing"] = shared_size.get("pred_raise_multiple_vs_facing")
        result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        return result

    if spot.node == "facing_raise":
        stage1 = load_artifact_v3(FACING_RAISE_CONTINUE_MODEL_FILE)
        stage2 = load_artifact_v3(FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE)
        if stage1 is None or stage2 is None:
            missing = []
            if stage1 is None:
                missing.append(FACING_RAISE_CONTINUE_MODEL_FILE.name)
            if stage2 is None:
                missing.append(FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE.name)
            result["status"] = "unavailable"
            result["unavailable_reason"] = "Missing v3 artifact(s): " + ", ".join(missing)
            return result
        p_continue = _clip_prob(_predict_regression_value(prepared, stage1))
        p_reraise_given_continue = _clip_prob(_predict_regression_value(prepared, stage2))
        p_f = 1.0 - p_continue
        p_r = p_continue * p_reraise_given_continue
        p_c = max(0.0, p_continue - p_r)
        norm = _normalize_probs({"f": p_f, "c": p_c, "r": p_r})
        selection = sample_action_from_probs_v3(raw_probs=norm, rng=rng, spot=spot)
        result.update(
            {
                "p_f": norm["f"],
                "p_c": norm["c"],
                "p_r": norm["r"],
                "p_continue": float(p_continue),
                "p_reraise_given_continue": float(p_reraise_given_continue),
                "pred_action": selection["selected_action"],
                "pred_top_action": max(norm, key=norm.get),
                "pred_action_confidence": max(norm.values()),
                "selection_mode": selection["selection_mode"],
                "temperature": None,
                "raw_action_probs": selection["raw_action_probs"],
                "selection_action_probs": selection["selection_action_probs"],
            }
        )
        shared_size = _shared_size_prediction(spot)
        result["pred_reraise_multiple_vs_facing"] = shared_size.get("pred_reraise_multiple_vs_facing")
        result["pred_raise_to_raw"] = shared_size.get("pred_raise_to_raw")
        return result

    return result
