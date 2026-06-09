# File: lab/model_inference.py
# Purpose: Shared helpers for loading trained artifacts and running one-spot
# inference for the standalone villain calibration lab.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any

from lab.size_model_features import build_size_feature_dict
from lab.sizing import apply_all_in_threshold

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "lab/model_inference.py requires pandas and numpy."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model.pkl"

OPEN_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model.pkl"
RERAISE_VS_RAISE_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "reraise_vs_raise_size_model.pkl"


REQUIRED_ACTION_MODEL_PATHS = [
    OPEN_ACTION_MODEL_FILE,
    FACING_BET_FOLD_CONTINUE_MODEL_FILE,
    FACING_BET_CALL_RAISE_MODEL_FILE,
    FACING_RAISE_FOLD_CONTINUE_MODEL_FILE,
    FACING_RAISE_CALL_RERAISE_MODEL_FILE,
]


@lru_cache(maxsize=None)
def load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def ensure_required_action_artifacts_exist() -> None:
    missing = [str(path) for path in REQUIRED_ACTION_MODEL_PATHS if not path.exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing trained action model artifacts. Train models first.\n"
            f"  - {joined}"
        )


def _safe_prob_for_label(classes: list[str], probs: np.ndarray, label: str) -> float:
    if label not in classes:
        return 0.0
    idx = classes.index(label)
    return float(probs[idx])


def _build_one_row_frame(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))

    if artifact.get("feature_space") == "size_model":
        source = build_size_feature_dict(flat_predictors, str(artifact.get("size_model_kind")))
    else:
        source = flat_predictors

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


def _predict_binary_probs(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> dict[str, float]:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    probs = np.asarray(model.predict_proba(frame), dtype=float).reshape(-1)
    classes = list(artifact["classes"])
    return {label: _safe_prob_for_label(classes, probs, label) for label in classes}


def _predict_regression_value(
    flat_predictors: dict[str, object],
    artifact: dict,
) -> float:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)[0]
    return float(pred)


def clip_open_bet_pct_pot(value: float) -> float:
    return float(np.clip(value, 0.25, 2.00))


def clip_raise_multiple(value: float) -> float:
    return float(np.clip(value, 2.00, 7.00))


def clip_reraise_multiple(value: float) -> float:
    return float(np.clip(value, 2.00, 8.00))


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


def predict_for_spot(spot: Any, flat_predictors: dict[str, object]) -> dict[str, object]:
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
        "pred_action_confidence": None,
        "pred_open_bet_size_pct_pot": None,
        "pred_open_bet_size_raw": None,
        "pred_raise_multiple_vs_facing": None,
        "pred_reraise_multiple_vs_facing": None,
        "pred_raise_to_raw": None,
    }

    if spot.node == "open_action":
        artifact = load_artifact(OPEN_ACTION_MODEL_FILE)
        if artifact is None:
            return result

        probs = _predict_binary_probs(flat_predictors, artifact)
        p_x = float(probs.get("x", 0.0))
        p_b = float(probs.get("b", 0.0))

        result["p_x"] = p_x
        result["p_b"] = p_b
        if p_b >= p_x:
            result["pred_action"] = "b"
            result["pred_action_confidence"] = p_b
        else:
            result["pred_action"] = "x"
            result["pred_action_confidence"] = p_x

        size_artifact = load_artifact(OPEN_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_pct = clip_open_bet_pct_pot(_predict_regression_value(flat_predictors, size_artifact))
            pred_pct, pred_raw = _stack_adjusted_open_bet(spot, pred_pct)
            result["pred_open_bet_size_pct_pot"] = pred_pct
            result["pred_open_bet_size_raw"] = pred_raw

        return result

    if spot.node == "facing_bet":
        stage1_artifact = load_artifact(FACING_BET_FOLD_CONTINUE_MODEL_FILE)
        stage2_artifact = load_artifact(FACING_BET_CALL_RAISE_MODEL_FILE)
        if stage1_artifact is None or stage2_artifact is None:
            return result

        stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))

        stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        result["p_f"] = p_f
        result["p_c"] = p_c
        result["p_r"] = p_r
        result["p_continue"] = p_continue
        result["p_raise_given_continue"] = p_r_given_continue

        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result["pred_action"] = labels[best_idx]
        result["pred_action_confidence"] = probs[best_idx]

        size_artifact = load_artifact(RAISE_VS_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_mult = clip_raise_multiple(_predict_regression_value(flat_predictors, size_artifact))
            pred_mult, pred_raw = _stack_adjusted_raise(spot, pred_mult)
            result["pred_raise_multiple_vs_facing"] = pred_mult
            result["pred_raise_to_raw"] = pred_raw

        return result

    if spot.node == "facing_raise":
        stage1_artifact = load_artifact(FACING_RAISE_FOLD_CONTINUE_MODEL_FILE)
        stage2_artifact = load_artifact(FACING_RAISE_CALL_RERAISE_MODEL_FILE)
        if stage1_artifact is None or stage2_artifact is None:
            return result

        stage1_probs = _predict_binary_probs(flat_predictors, stage1_artifact)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))

        stage2_probs = _predict_binary_probs(flat_predictors, stage2_artifact)
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))

        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue

        result["p_f"] = p_f
        result["p_c"] = p_c
        result["p_r"] = p_r
        result["p_continue"] = p_continue
        result["p_reraise_given_continue"] = p_r_given_continue

        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result["pred_action"] = labels[best_idx]
        result["pred_action_confidence"] = probs[best_idx]

        size_artifact = load_artifact(RERAISE_VS_RAISE_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_mult = clip_reraise_multiple(_predict_regression_value(flat_predictors, size_artifact))
            pred_mult, pred_raw = _stack_adjusted_raise(spot, pred_mult)
            result["pred_reraise_multiple_vs_facing"] = pred_mult
            result["pred_raise_to_raw"] = pred_raw

        return result

    return result


def extract_action_probabilities(spot: Any, model_result: dict[str, object]) -> dict[str, float]:
    if spot.node == "open_action":
        return {
            "x": float(model_result.get("p_x") or 0.0),
            "b": float(model_result.get("p_b") or 0.0),
        }
    return {
        "f": float(model_result.get("p_f") or 0.0),
        "c": float(model_result.get("p_c") or 0.0),
        "r": float(model_result.get("p_r") or 0.0),
    }
