from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from lab.model_inference import clip_open_bet_pct_pot, clip_raise_multiple, clip_reraise_multiple
from lab.size_model_features_v3 import build_size_feature_dict_by_space
from lab.size_model_features_v4 import build_size_feature_dict_v4
from lab.sizing import apply_all_in_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models_size_v4"

OPEN_BET_SIZE_MODEL_V4_FILE = TRAINED_MODELS_DIR / "open_bet_size_model_v4.pkl"
RAISE_VS_BET_SIZE_MODEL_V4_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model_v4.pkl"
RERAISE_VS_RAISE_SIZE_MODEL_V4_FILE = TRAINED_MODELS_DIR / "reraise_vs_raise_size_model_v4.pkl"


@lru_cache(maxsize=None)
def load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def _build_one_row_frame(spot: Any, flat_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))
    feature_profile = str(artifact.get("feature_profile", "semantic"))
    if feature_profile == "v3_only":
        source = build_size_feature_dict_by_space(flat_predictors, str(artifact["model_kind"]), "villain_context_v3")
    else:
        source = build_size_feature_dict_v4(flat_predictors, str(artifact["model_kind"]), spot)
    row: dict[str, object] = {}
    for col in feature_columns:
        value = source.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = value
    return pd.DataFrame([row], columns=feature_columns)


def _bucket(model_kind: str, value: float) -> str:
    if model_kind == "open_bet":
        cuts = [0.34, 0.67, 1.01, 1.51]
        labels = ["tiny", "small", "medium", "large", "overbet"]
    else:
        cuts = [2.5, 3.5, 5.0, 7.0]
        labels = ["minish", "standard", "large", "huge", "allin_like"]
    for cut, label in zip(cuts, labels):
        if float(value) < cut:
            return label
    return labels[-1]


def _with_v3_size_prior(spot: Any, flat_predictors: dict[str, object], model_kind: str) -> dict[str, object]:
    out = dict(flat_predictors)
    if out.get("v3_size_prior_target") is not None:
        return out
    try:
        from lab.model_inference_size_v3 import predict_size_v3_for_spot

        prior = predict_size_v3_for_spot(spot, flat_predictors)
        if model_kind == "open_bet":
            value = prior.get("pred_open_bet_size_pct_pot_v3")
        elif model_kind == "raise_vs_bet":
            value = prior.get("pred_raise_multiple_vs_facing_v3")
        else:
            value = prior.get("pred_reraise_multiple_vs_facing_v3")
        if value is not None:
            out["v3_size_prior_target"] = float(value)
            out["v3_size_prior_bucket"] = _bucket(model_kind, float(value))
            out["v3_size_prior_model_kind"] = model_kind
    except Exception:
        pass
    return out


def _predict_value(spot: Any, flat_predictors: dict[str, object], artifact: dict) -> float:
    if "v3_size_prior_target" in set(artifact.get("feature_columns", [])):
        flat_predictors = _with_v3_size_prior(spot, flat_predictors, str(artifact["model_kind"]))
    frame = _build_one_row_frame(spot, flat_predictors, artifact)
    pred = np.asarray(artifact["model"].predict(frame), dtype=float).reshape(-1)[0]
    if artifact.get("target_transform") == "log":
        pred = float(np.exp(pred))
    return float(pred)


def _stack_adjusted_open_bet(spot: Any, pred_pct_pot: float) -> tuple[float, float]:
    pot_size = float(getattr(spot, "pot_size", 0.0) or 0.0)
    raw_size = float(pred_pct_pot) * pot_size
    adjusted_raw = apply_all_in_threshold(raw_size, getattr(spot, "effective_stack_size", None))
    adjusted_pct = adjusted_raw / pot_size if pot_size > 0 else float(pred_pct_pot)
    return float(adjusted_pct), float(adjusted_raw)


def _stack_adjusted_raise(spot: Any, pred_multiple: float) -> tuple[float, float]:
    facing_amount = float(getattr(getattr(spot, "facing_action", None), "amount", 0.0) or 0.0)
    raw_size = float(pred_multiple) * facing_amount
    adjusted_raw = apply_all_in_threshold(raw_size, getattr(spot, "effective_stack_size", None))
    adjusted_multiple = adjusted_raw / facing_amount if facing_amount > 0 else float(pred_multiple)
    return float(adjusted_multiple), float(adjusted_raw)


def predict_size_v4_for_spot(spot: Any, flat_predictors: dict[str, object]) -> dict[str, object]:
    result = {
        "pred_open_bet_size_pct_pot_v4": None,
        "pred_open_bet_size_raw_v4": None,
        "pred_raise_multiple_vs_facing_v4": None,
        "pred_reraise_multiple_vs_facing_v4": None,
        "pred_raise_to_raw_v4": None,
    }
    if spot.node == "open_action":
        artifact = load_artifact(OPEN_BET_SIZE_MODEL_V4_FILE)
        if artifact is None:
            return result
        pred_pct = clip_open_bet_pct_pot(_predict_value(spot, flat_predictors, artifact))
        pred_pct, pred_raw = _stack_adjusted_open_bet(spot, pred_pct)
        result["pred_open_bet_size_pct_pot_v4"] = pred_pct
        result["pred_open_bet_size_raw_v4"] = pred_raw
        return result
    if spot.node == "facing_bet":
        artifact = load_artifact(RAISE_VS_BET_SIZE_MODEL_V4_FILE)
        if artifact is None:
            return result
        pred_mult = clip_raise_multiple(_predict_value(spot, flat_predictors, artifact))
        pred_mult, pred_raw = _stack_adjusted_raise(spot, pred_mult)
        result["pred_raise_multiple_vs_facing_v4"] = pred_mult
        result["pred_raise_to_raw_v4"] = pred_raw
        return result
    if spot.node == "facing_raise":
        artifact = load_artifact(RERAISE_VS_RAISE_SIZE_MODEL_V4_FILE)
        if artifact is None:
            return result
        pred_mult = clip_reraise_multiple(_predict_value(spot, flat_predictors, artifact))
        pred_mult, pred_raw = _stack_adjusted_raise(spot, pred_mult)
        result["pred_reraise_multiple_vs_facing_v4"] = pred_mult
        result["pred_raise_to_raw_v4"] = pred_raw
        return result
    return result
