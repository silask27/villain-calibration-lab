from __future__ import annotations

from math import log, sqrt
from pathlib import Path
import json
import pickle
import random
import sqlite3
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.all_in_spots import force_facing_all_in as force_spot_facing_all_in
from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.model_inference_v6 import predict_for_spot_v6
from lab.pot_utils import decision_pot_before_latest_action

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError("lab.active_queue requires numpy and pandas.") from exc

TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"
CYCLE_SUMMARIES_DIR = PROJECT_ROOT / "data" / "cycle_summaries"

OPEN_ACTION_MODEL_FILE = TRAINED_MODELS_DIR / "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = TRAINED_MODELS_DIR / "facing_raise_call_reraise_model.pkl"
OPEN_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = TRAINED_MODELS_DIR / "raise_vs_bet_size_model.pkl"


def _load_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def _safe_prob_for_label(classes: list[str], probs: np.ndarray, label: str) -> float:
    if label not in classes:
        return 0.0
    idx = classes.index(label)
    return float(probs[idx])


def _build_one_row_frame(flat_predictors: dict[str, object], artifact: dict) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    categorical_columns = set(artifact.get("categorical_feature_columns", []))

    row: dict[str, object] = {}
    for col in feature_columns:
        value = flat_predictors.get(col)
        if isinstance(value, bool):
            value = int(value)
        if col in categorical_columns:
            row[col] = "NA" if value is None else str(value)
        else:
            row[col] = value
    return pd.DataFrame([row], columns=feature_columns)


def _predict_binary_probs(flat_predictors: dict[str, object], artifact: dict) -> dict[str, float]:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    probs = np.asarray(model.predict_proba(frame), dtype=float).reshape(-1)
    classes = list(artifact["classes"])
    return {label: _safe_prob_for_label(classes, probs, label) for label in classes}


def _predict_regression_value(flat_predictors: dict[str, object], artifact: dict) -> float:
    frame = _build_one_row_frame(flat_predictors, artifact)
    model = artifact["model"]
    pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)[0]
    return float(pred)


def _clip_open_bet_pct_pot(value: float) -> float:
    return float(np.clip(value, 0.25, 2.00))


def _clip_raise_multiple(value: float) -> float:
    return float(np.clip(value, 2.00, 7.00))


def _size_bucket_from_pct_pot(node: str, facing_size_pct_pot: float) -> str:
    if node not in {"facing_bet", "facing_raise"}:
        return "na"
    if facing_size_pct_pot < 0.50:
        return "small"
    if facing_size_pct_pot <= 1.00:
        return "medium"
    return "big"


def _normalized_entropy(probs: list[float]) -> float:
    probs = [max(0.0, float(p)) for p in probs]
    total = sum(probs)
    if total <= 0:
        return 0.0
    norm = [p / total for p in probs if p > 0]
    if len(norm) <= 1:
        return 0.0
    ent = -sum(p * log(p) for p in norm)
    max_ent = log(len(probs))
    return float(ent / max_ent) if max_ent > 0 else 0.0


def _top_two_gap(probs: list[float]) -> float:
    ordered = sorted([float(p) for p in probs], reverse=True)
    if len(ordered) < 2:
        return 1.0
    return float(ordered[0] - ordered[1])


def _build_balanced_schedule(values: list[Any], count: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _predict_for_spot_legacy(spot, flat_predictors: dict[str, object]) -> dict[str, object]:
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
        "pred_raise_to_raw": None,
        "action_labels": [],
        "action_probs": [],
    }

    if spot.node == "open_action":
        artifact = _load_artifact(OPEN_ACTION_MODEL_FILE)
        if artifact is None:
            return result
        probs = _predict_binary_probs(flat_predictors, artifact)
        p_x = float(probs.get("x", 0.0))
        p_b = float(probs.get("b", 0.0))
        result.update({
            "p_x": p_x,
            "p_b": p_b,
            "action_labels": ["x", "b"],
            "action_probs": [p_x, p_b],
            "pred_action": "b" if p_b >= p_x else "x",
            "pred_action_confidence": max(p_x, p_b),
        })
        size_artifact = _load_artifact(OPEN_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_pct = _clip_open_bet_pct_pot(_predict_regression_value(flat_predictors, size_artifact))
            result["pred_open_bet_size_pct_pot"] = pred_pct
            result["pred_open_bet_size_raw"] = pred_pct * float(spot.pot_size)
        return result

    if spot.node == "facing_bet":
        stage1 = _load_artifact(FACING_BET_FOLD_CONTINUE_MODEL_FILE)
        stage2 = _load_artifact(FACING_BET_CALL_RAISE_MODEL_FILE)
        if stage1 is None or stage2 is None:
            return result
        stage1_probs = _predict_binary_probs(flat_predictors, stage1)
        stage2_probs = _predict_binary_probs(flat_predictors, stage2)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))
        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue
        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result.update({
            "p_f": p_f,
            "p_c": p_c,
            "p_r": p_r,
            "p_continue": p_continue,
            "p_raise_given_continue": p_r_given_continue,
            "action_labels": labels,
            "action_probs": probs,
            "pred_action": labels[best_idx],
            "pred_action_confidence": probs[best_idx],
        })
        size_artifact = _load_artifact(RAISE_VS_BET_SIZE_MODEL_FILE)
        if size_artifact is not None:
            pred_mult = _clip_raise_multiple(_predict_regression_value(flat_predictors, size_artifact))
            result["pred_raise_multiple_vs_facing"] = pred_mult
            result["pred_raise_to_raw"] = pred_mult * float(spot.facing_action.amount or 0.0)
        return result

    if spot.node == "facing_raise":
        stage1 = _load_artifact(FACING_RAISE_FOLD_CONTINUE_MODEL_FILE)
        stage2 = _load_artifact(FACING_RAISE_CALL_RERAISE_MODEL_FILE)
        if stage1 is None or stage2 is None:
            return result
        stage1_probs = _predict_binary_probs(flat_predictors, stage1)
        stage2_probs = _predict_binary_probs(flat_predictors, stage2)
        p_f = float(stage1_probs.get("f", 0.0))
        p_continue = float(stage1_probs.get("continue", 0.0))
        p_c_given_continue = float(stage2_probs.get("c", 0.0))
        p_r_given_continue = float(stage2_probs.get("r", 0.0))
        p_c = p_continue * p_c_given_continue
        p_r = p_continue * p_r_given_continue
        labels = ["f", "c", "r"]
        probs = [p_f, p_c, p_r]
        best_idx = int(np.argmax(np.array(probs, dtype=float)))
        result.update({
            "p_f": p_f,
            "p_c": p_c,
            "p_r": p_r,
            "p_continue": p_continue,
            "p_reraise_given_continue": p_r_given_continue,
            "action_labels": labels,
            "action_probs": probs,
            "pred_action": labels[best_idx],
            "pred_action_confidence": probs[best_idx],
        })
        return result

    return result


def _predict_for_spot(spot, flat_predictors: dict[str, object]) -> dict[str, object]:
    try:
        latest = predict_for_spot_v6(spot, flat_predictors)
    except Exception:
        latest = {}

    raw_probs = latest.get("raw_action_probs") if isinstance(latest, dict) else None
    if latest.get("status") == "ok" and isinstance(raw_probs, dict) and raw_probs:
        labels = ["x", "b"] if spot.node == "open_action" else ["f", "c", "r"]
        probs = [float(raw_probs.get(label, 0.0)) for label in labels]
        return {
            **latest,
            "action_labels": labels,
            "action_probs": probs,
            "model_version": "v6",
        }

    fallback = _predict_for_spot_legacy(spot, flat_predictors)
    fallback["model_version"] = "legacy_v1"
    if isinstance(latest, dict) and latest.get("unavailable_reason"):
        fallback["latest_unavailable_reason"] = latest.get("unavailable_reason")
    return fallback


def _existing_distribution_coverage_stats(db: CalibrationDB) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    villain_node_counts: dict[tuple[str, str], int] = {}
    size_bucket_counts: dict[tuple[str, str], int] = {}
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT s.villain_type, s.node, s.predictors_json, l.label_json
            FROM labels l
            JOIN spots s ON s.spot_id = l.spot_id
            """
        ).fetchall()
    for row in rows:
        try:
            label_payload = json.loads(str(row["label_json"]))
        except Exception:
            continue
        if label_payload.get("labeling_mode") != "distribution":
            continue
        villain_type = str(row["villain_type"])
        node = str(row["node"])
        villain_node_counts[(villain_type, node)] = villain_node_counts.get((villain_type, node), 0) + 1
        try:
            predictors_payload = json.loads(str(row["predictors_json"])) if row["predictors_json"] else {}
        except Exception:
            predictors_payload = {}
        facing_size_pct_pot = float(predictors_payload.get("facing_size_pct_pot") or 0.0)
        size_bucket = _size_bucket_from_pct_pot(node=node, facing_size_pct_pot=facing_size_pct_pot)
        size_bucket_counts[(node, size_bucket)] = size_bucket_counts.get((node, size_bucket), 0) + 1
    return villain_node_counts, size_bucket_counts


def _parse_cycle_number(cycle_id: str | None) -> int | None:
    if not cycle_id:
        return None
    cycle_id = str(cycle_id).strip()
    if not cycle_id.startswith("cycle_"):
        return None
    try:
        return int(cycle_id.split("_", 1)[1])
    except Exception:
        return None


def _find_previous_cycle_summary(current_cycle_id: str | None) -> str | None:
    current_num = _parse_cycle_number(current_cycle_id)
    if current_num is None or current_num <= 1:
        return None
    prev_id = f"cycle_{current_num - 1}"
    prev_dir = CYCLE_SUMMARIES_DIR / prev_id
    return prev_id if prev_dir.exists() else None


def _load_cycle_priority_maps(previous_cycle_id: str | None) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str, str, str], float]]:
    slice_map: dict[tuple[str, str], float] = {}
    spot_map: dict[tuple[str, str, str, str], float] = {}
    if not previous_cycle_id:
        return slice_map, spot_map

    summary_dir = CYCLE_SUMMARIES_DIR / previous_cycle_id
    if not summary_dir.exists():
        return slice_map, spot_map

    slice_files = sorted(summary_dir.glob("*_priority_slices.csv"))
    spot_files = sorted(summary_dir.glob("*_priority_spots.csv"))
    if slice_files:
        df = pd.read_csv(slice_files[-1])
        if not df.empty:
            total = max(len(df), 1)
            for rank, (_, row) in enumerate(df.iterrows(), start=1):
                key = (str(row.get("node")), str(row.get("villain_type")))
                slice_map[key] = max(slice_map.get(key, 0.0), 1.0 - ((rank - 1) / total))
    if spot_files:
        df = pd.read_csv(spot_files[-1])
        if not df.empty:
            total = max(len(df), 1)
            for rank, (_, row) in enumerate(df.iterrows(), start=1):
                key = (
                    str(row.get("scenario_id")),
                    str(row.get("villain_type")),
                    str(row.get("street")),
                    str(row.get("node")),
                )
                spot_map[key] = max(spot_map.get(key, 0.0), 1.0 - ((rank - 1) / total))
    return slice_map, spot_map


def _candidate_score(
    *,
    spot,
    predictors,
    model_result: dict[str, object],
    villain_node_counts: dict[tuple[str, str], int],
    size_bucket_counts: dict[tuple[str, str], int],
    slice_priority_map: dict[tuple[str, str], float],
    spot_priority_map: dict[tuple[str, str, str, str], float],
) -> dict[str, object]:
    probs = list(model_result["action_probs"])
    labels = list(model_result["action_labels"])
    entropy = _normalized_entropy(probs)
    gap = _top_two_gap(probs)
    closeness = 1.0 - gap
    villain_node_count = villain_node_counts.get((spot.villain_type, spot.node), 0)
    villain_node_bonus = 1.0 / sqrt(villain_node_count + 1.0)
    size_bucket = _size_bucket_from_pct_pot(node=spot.node, facing_size_pct_pot=float(predictors.facing_size_pct_pot))
    size_bucket_count = size_bucket_counts.get((spot.node, size_bucket), 0)
    size_bucket_bonus = 1.0 / sqrt(size_bucket_count + 1.0)

    slice_priority_bonus = float(slice_priority_map.get((str(spot.node), str(spot.villain_type)), 0.0))
    spot_priority_bonus = float(
        spot_priority_map.get((str(spot.scenario_id), str(spot.villain_type), str(spot.street), str(spot.node)), 0.0)
    )

    node_bonus = {"open_action": 0.00, "facing_bet": 0.03, "facing_raise": 0.05}.get(spot.node, 0.0)
    total_score = (
        0.42 * entropy
        + 0.24 * closeness
        + 0.12 * villain_node_bonus
        + 0.08 * size_bucket_bonus
        + 0.09 * slice_priority_bonus
        + 0.05 * spot_priority_bonus
        + node_bonus
    )
    ordered = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
    top_label, top_prob = ordered[0]
    second_label, second_prob = ordered[1] if len(ordered) > 1 else ("NA", 0.0)
    return {
        "uncertainty_entropy": entropy,
        "uncertainty_top_gap": gap,
        "uncertainty_closeness": closeness,
        "villain_node_bonus": villain_node_bonus,
        "size_bucket_bonus": size_bucket_bonus,
        "size_bucket": size_bucket,
        "slice_priority_bonus": slice_priority_bonus,
        "spot_priority_bonus": spot_priority_bonus,
        "candidate_score": float(total_score),
        "top_label": top_label,
        "top_prob": float(top_prob),
        "second_label": second_label,
        "second_prob": float(second_prob),
    }


def _select_diverse_top_candidates(candidates: list[dict[str, object]], *, count: int) -> list[dict[str, object]]:
    ordered = sorted(candidates, key=lambda c: float(c["candidate_score"]), reverse=True)
    selected: list[dict[str, object]] = []
    villain_counts: dict[str, int] = {}
    scenario_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    street_counts: dict[str, int] = {}
    size_bucket_counts: dict[str, int] = {}
    while ordered and len(selected) < count:
        best_idx = None
        best_value = None
        for idx, cand in enumerate(ordered):
            spot = cand["spot"]
            bucket = str(cand["size_bucket"])
            adjusted = float(cand["candidate_score"])
            adjusted -= 0.08 * villain_counts.get(str(spot.villain_type), 0)
            adjusted -= 0.06 * scenario_counts.get(str(spot.scenario_id), 0)
            adjusted -= 0.07 * node_counts.get(str(spot.node), 0)
            adjusted -= 0.05 * street_counts.get(str(spot.street), 0)
            adjusted -= 0.03 * size_bucket_counts.get(bucket, 0)
            if best_value is None or adjusted > best_value:
                best_idx = idx
                best_value = adjusted
        chosen = ordered.pop(best_idx)  # type: ignore[arg-type]
        selected.append(chosen)
        spot = chosen["spot"]
        bucket = str(chosen["size_bucket"])
        villain_counts[str(spot.villain_type)] = villain_counts.get(str(spot.villain_type), 0) + 1
        scenario_counts[str(spot.scenario_id)] = scenario_counts.get(str(spot.scenario_id), 0) + 1
        node_counts[str(spot.node)] = node_counts.get(str(spot.node), 0) + 1
        street_counts[str(spot.street)] = street_counts.get(str(spot.street), 0) + 1
        size_bucket_counts[bucket] = size_bucket_counts.get(bucket, 0) + 1
    return selected


def _weighted_diverse_exploration(
    candidates: list[dict[str, object]], *, count: int, rng: random.Random
) -> list[dict[str, object]]:
    remaining = list(candidates)
    selected: list[dict[str, object]] = []
    villain_counts: dict[str, int] = {}
    scenario_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    street_counts: dict[str, int] = {}
    while remaining and len(selected) < count:
        adjusted_weights: list[float] = []
        for cand in remaining:
            spot = cand["spot"]
            weight = max(float(cand["candidate_score"]), 1e-6)
            weight *= 1.0 / (1.0 + 0.35 * villain_counts.get(str(spot.villain_type), 0))
            weight *= 1.0 / (1.0 + 0.25 * scenario_counts.get(str(spot.scenario_id), 0))
            weight *= 1.0 / (1.0 + 0.35 * node_counts.get(str(spot.node), 0))
            weight *= 1.0 / (1.0 + 0.20 * street_counts.get(str(spot.street), 0))
            adjusted_weights.append(max(weight, 1e-6))
        choice_idx = rng.choices(range(len(remaining)), weights=adjusted_weights, k=1)[0]
        chosen = remaining.pop(choice_idx)
        selected.append(chosen)
        spot = chosen["spot"]
        villain_counts[str(spot.villain_type)] = villain_counts.get(str(spot.villain_type), 0) + 1
        scenario_counts[str(spot.scenario_id)] = scenario_counts.get(str(spot.scenario_id), 0) + 1
        node_counts[str(spot.node)] = node_counts.get(str(spot.node), 0) + 1
        street_counts[str(spot.street)] = street_counts.get(str(spot.street), 0) + 1
    return selected


def build_active_queue(
    *,
    db: CalibrationDB,
    generator: CalibrationSpotGenerator,
    count: int,
    pool_size: int,
    seed: int | None = None,
    villain_type: str | None = None,
    scenario_id: str | None = None,
    street: str | None = None,
    node: str | None = None,
    current_cycle_id: str | None = None,
    exploration_ratio: float = 0.35,
    force_facing_all_in: bool = False,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    villain_node_counts, size_bucket_counts = _existing_distribution_coverage_stats(db)

    previous_cycle_id = _find_previous_cycle_summary(current_cycle_id)
    slice_priority_map, spot_priority_map = _load_cycle_priority_maps(previous_cycle_id)

    scenarios = [scenario_id] if scenario_id else [scenario.id for scenario in list_scenarios()]
    villain_types = [villain_type] if villain_type else [getattr(profile.meta, "display_name", str(profile)) for profile in list_villain_profiles()]
    streets = [street] if street else ["flop", "turn", "river"]
    if force_facing_all_in and node is None:
        nodes = ["facing_bet", "facing_raise"]
    else:
        nodes = [node] if node else ["open_action", "facing_bet", "facing_raise"]

    scenario_schedule = _build_balanced_schedule(scenarios, pool_size, rng)
    villain_schedule = _build_balanced_schedule(villain_types, pool_size, rng)
    street_schedule = _build_balanced_schedule(streets, pool_size, rng)
    node_schedule = _build_balanced_schedule(nodes, pool_size, rng)

    candidates: list[dict[str, object]] = []
    for i in range(pool_size):
        spot = generator.generate_spot(
            scenario_id=scenario_schedule[i],
            villain_type=villain_schedule[i],
            street=street_schedule[i],
            node=node_schedule[i],
        )
        if force_facing_all_in and spot.node in {"facing_bet", "facing_raise"}:
            if not force_spot_facing_all_in(spot, rng=random.Random(f"active_all_in:{seed}:{i}:{spot.spot_id}")):
                continue
        spot.pot_size = decision_pot_before_latest_action(spot)
        predictors = derive_predictors(spot)
        flat_predictors = flatten_predictors_for_model(predictors)
        model_result = _predict_for_spot(spot, flat_predictors)
        if not model_result["action_probs"]:
            continue
        meta = _candidate_score(
            spot=spot,
            predictors=predictors,
            model_result=model_result,
            villain_node_counts=villain_node_counts,
            size_bucket_counts=size_bucket_counts,
            slice_priority_map=slice_priority_map,
            spot_priority_map=spot_priority_map,
        )
        candidates.append({
            "spot": spot,
            "predictors": predictors,
            "model_result": model_result,
            "queue_source_cycle": previous_cycle_id,
            **meta,
        })

    if not candidates:
        return []

    exploration_ratio = min(max(float(exploration_ratio), 0.0), 0.50)
    targeted_count = max(1, int(round(count * (1.0 - exploration_ratio))))
    targeted_count = min(targeted_count, count)
    targeted = _select_diverse_top_candidates(candidates, count=targeted_count)
    selected_ids = {item["spot"].spot_id for item in targeted}
    remaining = [cand for cand in candidates if cand["spot"].spot_id not in selected_ids]
    exploration_count = max(0, count - len(targeted))
    exploratory = _weighted_diverse_exploration(remaining, count=exploration_count, rng=rng)
    final_queue = targeted + exploratory

    for item in final_queue:
        item["exploration_ratio"] = exploration_ratio
        item["targeting_cycle_id"] = previous_cycle_id
    return final_queue
