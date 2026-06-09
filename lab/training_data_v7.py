from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from lab.db import CalibrationDB, from_json
from lab.schemas import ActionLabel, FacingAction, GeneratedSpot, PriorActionEvent
from lab.sizing import apply_all_in_threshold

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIOR_CACHE_PATH = PROJECT_ROOT / "data" / "v7_prior_predictions.csv"
SIZE_V4_PRIOR_CACHE_PATH = PROJECT_ROOT / "data" / "size_v4_prior_predictions.csv"


@dataclass(slots=True)
class ActionTrainingRowV7:
    spot: GeneratedSpot
    raw_features: dict[str, object]
    target_distribution: dict[str, float]
    action: str
    labeling_mode: str
    is_distribution_label: bool
    sample_weight: float


@dataclass(slots=True)
class SizeTrainingRowV4:
    spot: GeneratedSpot
    raw_features: dict[str, object]
    action: str
    size_raw: float | None
    size_pct_pot: float | None
    raise_multiple_vs_facing: float | None
    reraise_multiple_vs_facing: float | None


def spot_from_payload(payload: dict[str, Any]) -> GeneratedSpot:
    return GeneratedSpot(
        spot_id=payload["spot_id"],
        created_at=payload["created_at"],
        villain_type=payload["villain_type"],
        scenario_id=payload["scenario_id"],
        scenario_name=payload["scenario_name"],
        hero_position=payload["hero_position"],
        villain_position=payload["villain_position"],
        villain_is_ip=bool(payload["villain_is_ip"]),
        hero_is_aggressor_preflop=bool(payload["hero_is_aggressor_preflop"]),
        street=payload["street"],
        node=payload["node"],
        open_action_type=payload["open_action_type"],
        pot_size=float(payload["pot_size"]),
        effective_stack_size=float(payload["effective_stack_size"]),
        board=list(payload["board"]),
        villain_hand=list(payload["villain_hand"]),
        prior_actions=[PriorActionEvent(**event) for event in payload["prior_actions"]],
        facing_action=FacingAction(**payload["facing_action"]),
        legal_actions=list(payload["legal_actions"]),
    )


def _flatten_stored_predictors(payload: dict[str, Any]) -> dict[str, object]:
    out = dict(payload)
    board_state = dict(out.pop("board_state", {}) or {})
    out.update(
        {
            "board_paired": bool(board_state.get("paired", False)),
            "board_rainbow": bool(board_state.get("rainbow", False)),
            "board_monotone": bool(board_state.get("monotone", False)),
            "board_two_tone": bool(board_state.get("two_tone", False)),
            "board_flush_completed": bool(board_state.get("flush_completed", False)),
            "board_straight_completed": bool(board_state.get("straight_completed", False)),
            "board_connected": bool(board_state.get("connected", False)),
        }
    )
    return out


def _normalize_distribution(distribution: dict[str, float], actions: list[str]) -> dict[str, float]:
    cleaned = {action: max(0.0, float(distribution.get(action, 0.0))) for action in actions}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {action: 1.0 / len(actions) for action in actions}
    return {action: value / total for action, value in cleaned.items()}


def _actions_for_node(node: str) -> list[str]:
    return ["x", "b"] if node == "open_action" else ["f", "c", "r"]


def _load_prior_cache() -> dict[str, dict[str, object]]:
    if not PRIOR_CACHE_PATH.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_csv(PRIOR_CACHE_PATH)
    except Exception:
        return {}
    if "spot_id" not in df.columns:
        return {}
    out: dict[str, dict[str, object]] = {}
    for _, row in df.iterrows():
        spot_id = str(row["spot_id"])
        out[spot_id] = {
            col: row[col]
            for col in df.columns
            if col not in {"spot_id", "node"} and not pd.isna(row[col])
        }
    return out


def _load_size_prior_cache() -> dict[str, dict[str, object]]:
    if not SIZE_V4_PRIOR_CACHE_PATH.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_csv(SIZE_V4_PRIOR_CACHE_PATH)
    except Exception:
        return {}
    if "spot_id" not in df.columns:
        return {}
    out: dict[str, dict[str, object]] = {}
    for _, row in df.iterrows():
        out[str(row["spot_id"])] = {
            col: row[col]
            for col in df.columns
            if col != "spot_id" and not pd.isna(row[col])
        }
    return out


def _latest_raw_spots(db: CalibrationDB) -> dict[str, GeneratedSpot]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id, raw_spot_json
            FROM spots
            WHERE is_labeled = 1
            """
        ).fetchall()
    out: dict[str, GeneratedSpot] = {}
    for row in rows:
        try:
            out[str(row["spot_id"])] = spot_from_payload(from_json(str(row["raw_spot_json"])))
        except Exception:
            continue
    return out


def load_action_training_rows_v7(db: CalibrationDB | None = None) -> list[ActionTrainingRowV7]:
    db = db or CalibrationDB()
    prior_cache = _load_prior_cache()
    with db.connect() as conn:
        records = conn.execute(
            """
            SELECT s.raw_spot_json, s.predictors_json, l.label_json
            FROM spots s
            JOIN labels l ON l.spot_id = s.spot_id
            WHERE s.is_labeled = 1
              AND s.predictors_json IS NOT NULL
              AND l.created_at = (
                SELECT MAX(l2.created_at)
                FROM labels l2
                WHERE l2.spot_id = s.spot_id
              )
            ORDER BY s.created_at ASC
            """
        ).fetchall()
    rows: list[ActionTrainingRowV7] = []
    for record in records:
        try:
            spot = spot_from_payload(from_json(str(record["raw_spot_json"])))
            raw_features = _flatten_stored_predictors(from_json(str(record["predictors_json"])))
            raw_features.update(prior_cache.get(str(spot.spot_id), {}))
            label_payload = json.loads(str(record["label_json"]))
        except Exception:
            continue
        actions = _actions_for_node(spot.node)
        action = str(label_payload.get("action"))
        distribution = dict(label_payload.get("action_distribution") or {})
        if not distribution:
            distribution = {candidate: 1.0 if candidate == action else 0.0 for candidate in actions}
        distribution = _normalize_distribution(distribution, actions)
        labeling_mode = str(label_payload.get("labeling_mode", "hard"))
        rows.append(
            ActionTrainingRowV7(
                spot=spot,
                raw_features=raw_features,
                target_distribution=distribution,
                action=action,
                labeling_mode=labeling_mode,
                is_distribution_label=labeling_mode == "distribution",
                sample_weight=1.35 if labeling_mode == "distribution" else 0.90,
            )
        )
    return rows


def load_size_training_rows_v4(db: CalibrationDB | None = None) -> list[SizeTrainingRowV4]:
    db = db or CalibrationDB()
    prior_cache = _load_size_prior_cache()
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT s.raw_spot_json, s.predictors_json, l.label_json
            FROM spots s
            JOIN labels l ON l.spot_id = s.spot_id
            WHERE s.is_labeled = 1
              AND s.predictors_json IS NOT NULL
              AND l.created_at = (
                SELECT MAX(l2.created_at)
                FROM labels l2
                WHERE l2.spot_id = s.spot_id
              )
            ORDER BY s.created_at ASC
            """
        ).fetchall()
    out: list[SizeTrainingRowV4] = []
    for row in rows:
        try:
            spot = spot_from_payload(from_json(str(row["raw_spot_json"])))
            label_payload = json.loads(str(row["label_json"]))
            label = ActionLabel(
                label_id=label_payload["label_id"],
                spot_id=label_payload["spot_id"],
                created_at=label_payload["created_at"],
                action=label_payload["action"],
                size=label_payload.get("size"),
                note=label_payload.get("note"),
                action_distribution=dict(label_payload.get("action_distribution") or {}),
                labeling_mode=label_payload.get("labeling_mode", "hard"),
            )
        except Exception:
            continue
        try:
            predictor_payload = from_json(str(row["predictors_json"]))
        except Exception:
            predictor_payload = {}
        raw_features = _flatten_stored_predictors(predictor_payload)
        raw_features.update(prior_cache.get(str(spot.spot_id), {}))
        normalized_size = apply_all_in_threshold(label.size, spot.effective_stack_size)
        size_pct_pot = None
        if normalized_size is not None and float(raw_features.get("pot_size") or 0.0) > 0.0:
            size_pct_pot = float(normalized_size) / float(raw_features["pot_size"])
        raise_multiple = None
        reraise_multiple = None
        if normalized_size is not None and spot.facing_action.amount is not None and float(spot.facing_action.amount) > 0.0:
            multiple = float(normalized_size) / float(spot.facing_action.amount)
            if spot.node == "facing_bet":
                raise_multiple = multiple
            elif spot.node == "facing_raise":
                reraise_multiple = multiple
        out.append(
            SizeTrainingRowV4(
                spot=spot,
                raw_features=raw_features,
                action=label.action,
                size_raw=None if normalized_size is None else float(normalized_size),
                size_pct_pot=size_pct_pot,
                raise_multiple_vs_facing=raise_multiple,
                reraise_multiple_vs_facing=reraise_multiple,
            )
        )
    return out
