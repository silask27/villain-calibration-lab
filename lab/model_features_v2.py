from __future__ import annotations

from typing import Any

BASE_CORE_CATEGORICAL_COLUMNS_V2 = [
    "villain_type",
    "hand_subgroup",
    "hand_equity_bucket",
    "previous_action_summary",
    "opponent_perceived_strength_bucket",
    "scenario_id",
]

BASE_INTERACTION_CATEGORICAL_COLUMNS_V2 = [
    "villain_type__hand_subgroup",
    "villain_type__hand_equity_bucket",
    "villain_type__previous_action_summary",
    "villain_type__opponent_perceived_strength_bucket",
    "villain_type__scenario_id",
]

OPEN_ACTION_EXTRA_CORE_CATEGORICAL_COLUMNS_V2 = [
    "current_aggressor",
]

OPEN_ACTION_EXTRA_INTERACTION_CATEGORICAL_COLUMNS_V2 = [
    "villain_type__current_aggressor",
    "current_aggressor__previous_action_summary",
    "current_aggressor__scenario_id",
]

SUPPORT_CATEGORICAL_COLUMNS_V2 = [
    "street",
    "current_aggressor",
    "board_type_compact",
    "open_action_type",
]

SUPPORT_NUMERIC_COLUMNS_V2 = [
    "villain_is_ip",
    "spr",
    "facing_size_raw",
    "facing_size_pct_pot",
    "board_paired",
    "board_rainbow",
    "board_monotone",
    "board_two_tone",
    "board_flush_completed",
    "board_straight_completed",
    "board_connected",
    "draw_missed",
]

NUMERIC_CORE_COLUMNS_V2 = [
    "hand_equity",
    "opponent_perceived_strength",
]


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _bool_to_int(value: object) -> object:
    if isinstance(value, bool):
        return int(value)
    return value


def _hand_equity_bucket(hand_equity: float) -> str:
    if hand_equity < 0.12:
        return "very_low"
    if hand_equity < 0.30:
        return "low"
    if hand_equity < 0.52:
        return "medium"
    if hand_equity < 0.75:
        return "high"
    return "very_high"


def _enhanced_opponent_perceived_strength(raw_features: dict[str, object], *, node: str) -> float:
    score = float(raw_features.get("opponent_perceived_strength") or 0.0)

    last_action = str(raw_features.get("hero_prev_street_last_action_type") or "NA")
    score += {
        "raise": 0.65,
        "bet": 0.35,
        "call_raise": 0.25,
        "call_bet": 0.08,
        "check": -0.08,
        "NA": 0.0,
    }.get(last_action, 0.0)

    score += 0.38 * float(raw_features.get("hero_prev_street_last_aggressive_size_pct_pot") or 0.0)
    score += 0.18 * float(raw_features.get("hero_prev_street_total_investment_pct_pot") or 0.0)

    if bool(raw_features.get("hero_prev_street_called_raise")):
        score += 0.16
    if bool(raw_features.get("previous_street_ended_aggressive")):
        score += 0.08

    current_aggressor = str(raw_features.get("current_aggressor") or "NA")
    if current_aggressor == "hero":
        score += 0.38 if node == "open_action" else 0.20
    elif current_aggressor == "villain":
        score -= 0.12 if node == "open_action" else 0.04

    facing_pct_pot = float(raw_features.get("facing_size_pct_pot") or 0.0)
    facing_pct_stack = float(raw_features.get("facing_size_pct_stack") or 0.0)
    score += 0.28 * facing_pct_pot
    score += 0.12 * facing_pct_stack

    return round(_clamp(score, -3.0, 3.0), 6)


def _opponent_perceived_strength_bucket(value: float) -> str:
    if value <= -0.75:
        return "very_weak"
    if value <= -0.15:
        return "weak"
    if value < 0.35:
        return "neutral"
    if value < 1.0:
        return "strong"
    return "very_strong"


def _board_type_compact(raw_features: dict[str, object]) -> str:
    paired = bool(raw_features.get("board_paired"))
    monotone = bool(raw_features.get("board_monotone"))
    two_tone = bool(raw_features.get("board_two_tone"))
    rainbow = bool(raw_features.get("board_rainbow"))
    flush_completed = bool(raw_features.get("board_flush_completed"))
    straight_completed = bool(raw_features.get("board_straight_completed"))
    connected = bool(raw_features.get("board_connected"))

    if flush_completed and straight_completed:
        return "flush_and_straight_complete"
    if flush_completed:
        return "flush_complete"
    if straight_completed:
        return "straight_complete"

    pair_tag = "paired" if paired else "unpaired"
    if monotone:
        tone_tag = "monotone"
    elif two_tone:
        tone_tag = "two_tone"
    elif rainbow:
        tone_tag = "rainbow"
    else:
        tone_tag = "mixed"
    conn_tag = "connected" if connected else "disconnected"
    return f"{pair_tag}_{tone_tag}_{conn_tag}"


def _draw_missed(raw_features: dict[str, object]) -> int:
    street = str(raw_features.get("street") or "")
    if street != "river":
        return 0
    board_two_tone = bool(raw_features.get("board_two_tone"))
    flush_completed = bool(raw_features.get("board_flush_completed"))
    board_connected = bool(raw_features.get("board_connected"))
    straight_completed = bool(raw_features.get("board_straight_completed"))
    if board_two_tone and not flush_completed:
        return 1
    if board_connected and not straight_completed:
        return 1
    return 0


def feature_columns_for_node_v2(node: str) -> list[str]:
    columns = [
        "villain_type",
        "hand_subgroup",
        "hand_equity",
        "hand_equity_bucket",
        "previous_action_summary",
        "opponent_perceived_strength",
        "opponent_perceived_strength_bucket",
        "scenario_id",
    ]
    if node == "open_action":
        columns.extend([
            "current_aggressor",
            "villain_type__current_aggressor",
            "current_aggressor__previous_action_summary",
            "current_aggressor__scenario_id",
        ])
    columns.extend([
        "villain_type__hand_subgroup",
        "villain_type__hand_equity_bucket",
        "villain_type__previous_action_summary",
        "villain_type__opponent_perceived_strength_bucket",
        "villain_type__scenario_id",
        "street",
        "villain_is_ip",
        "spr",
        "facing_size_raw",
        "facing_size_pct_pot",
        "board_type_compact",
        "board_paired",
        "board_rainbow",
        "board_monotone",
        "board_two_tone",
        "board_flush_completed",
        "board_straight_completed",
        "board_connected",
        "draw_missed",
    ])
    if node != "open_action":
        columns.insert(13, "current_aggressor")
    if node == "open_action":
        columns.insert(16, "open_action_type")

    deduped: list[str] = []
    seen: set[str] = set()
    for col in columns:
        if col not in seen:
            deduped.append(col)
            seen.add(col)
    return deduped


def categorical_columns_for_node_v2(node: str) -> list[str]:
    cols = list(BASE_CORE_CATEGORICAL_COLUMNS_V2 + BASE_INTERACTION_CATEGORICAL_COLUMNS_V2 + SUPPORT_CATEGORICAL_COLUMNS_V2)
    if node == "open_action":
        cols.extend(OPEN_ACTION_EXTRA_CORE_CATEGORICAL_COLUMNS_V2)
        cols.extend(OPEN_ACTION_EXTRA_INTERACTION_CATEGORICAL_COLUMNS_V2)
    if node != "open_action":
        cols = [col for col in cols if col != "open_action_type"]
    deduped: list[str] = []
    seen: set[str] = set()
    for col in cols:
        if col not in seen:
            deduped.append(col)
            seen.add(col)
    return deduped


def build_v2_feature_dict(raw_features: dict[str, object], *, node: str) -> dict[str, object]:
    hand_equity = float(raw_features.get("hand_equity") or 0.0)
    hand_equity_bucket = _hand_equity_bucket(hand_equity)
    opp_strength = _enhanced_opponent_perceived_strength(raw_features, node=node)
    opp_strength_bucket = _opponent_perceived_strength_bucket(opp_strength)
    board_type_compact = _board_type_compact(raw_features)
    draw_missed = _draw_missed(raw_features)
    villain_type = raw_features.get("villain_type") or "NA"
    hand_subgroup = raw_features.get("hand_subgroup") or "NA"
    previous_action_summary = raw_features.get("previous_action_summary") or "NA"
    scenario_id = raw_features.get("scenario_id") or "NA"
    current_aggressor = raw_features.get("current_aggressor") or "NA"

    values: dict[str, Any] = {
        "villain_type": villain_type,
        "hand_subgroup": hand_subgroup,
        "hand_equity": hand_equity,
        "hand_equity_bucket": hand_equity_bucket,
        "previous_action_summary": previous_action_summary,
        "opponent_perceived_strength": opp_strength,
        "opponent_perceived_strength_bucket": opp_strength_bucket,
        "scenario_id": scenario_id,
        "villain_type__hand_subgroup": f"{villain_type}__{hand_subgroup}",
        "villain_type__hand_equity_bucket": f"{villain_type}__{hand_equity_bucket}",
        "villain_type__previous_action_summary": f"{villain_type}__{previous_action_summary}",
        "villain_type__opponent_perceived_strength_bucket": f"{villain_type}__{opp_strength_bucket}",
        "villain_type__scenario_id": f"{villain_type}__{scenario_id}",
        "villain_type__current_aggressor": f"{villain_type}__{current_aggressor}",
        "current_aggressor__previous_action_summary": f"{current_aggressor}__{previous_action_summary}",
        "current_aggressor__scenario_id": f"{current_aggressor}__{scenario_id}",
        "street": raw_features.get("street"),
        "villain_is_ip": raw_features.get("villain_is_ip"),
        "spr": raw_features.get("spr"),
        "facing_size_raw": raw_features.get("facing_size_raw"),
        "facing_size_pct_pot": raw_features.get("facing_size_pct_pot"),
        "current_aggressor": current_aggressor,
        "board_type_compact": board_type_compact,
        "board_paired": raw_features.get("board_paired"),
        "board_rainbow": raw_features.get("board_rainbow"),
        "board_monotone": raw_features.get("board_monotone"),
        "board_two_tone": raw_features.get("board_two_tone"),
        "board_flush_completed": raw_features.get("board_flush_completed"),
        "board_straight_completed": raw_features.get("board_straight_completed"),
        "board_connected": raw_features.get("board_connected"),
        "draw_missed": draw_missed,
        "open_action_type": raw_features.get("open_action_type"),
    }

    out: dict[str, object] = {}
    cat_cols = set(categorical_columns_for_node_v2(node))
    for col in feature_columns_for_node_v2(node):
        value = values.get(col)
        value = _bool_to_int(value)
        if col in cat_cols:
            out[col] = "NA" if value is None else str(value)
        else:
            out[col] = 0.0 if value is None else value
    return out
