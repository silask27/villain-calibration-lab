from __future__ import annotations

from typing import Any

from lab.features import (
    derive_board_high_card_bucket,
    derive_current_aggressor,
    derive_hero_prev_street_called_raise,
    derive_hero_prev_street_last_action_type,
    derive_hero_prev_street_last_aggressive_size_pct_pot,
    derive_hero_prev_street_total_investment_pct_pot,
    derive_previous_street_ended_aggressive,
    derive_previous_street_villain_last_action,
    derive_predictors as derive_predictors_v1,
    summarize_previous_action,
)
from lab.schemas import GeneratedSpot

FEATURE_VERSION_V3 = "v3"


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _equity_bucket(hand_equity: float) -> str:
    cuts = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    labels = [
        "eq_00_15",
        "eq_15_30",
        "eq_30_45",
        "eq_45_60",
        "eq_60_75",
        "eq_75_90",
        "eq_90_100",
    ]
    value = float(hand_equity)
    for idx, cut in enumerate(cuts):
        if value < cut:
            return labels[idx]
    return labels[-1]


def _opponent_perceived_strength_bucket(score: float) -> str:
    if score <= -0.75:
        return "very_weak"
    if score <= -0.15:
        return "weak"
    if score < 0.35:
        return "neutral"
    if score < 0.95:
        return "strong"
    return "very_strong"


def _spr_bucket(spr: float) -> str:
    value = float(spr)
    if value < 2.0:
        return "spr_lt_2"
    if value < 4.0:
        return "spr_2_4"
    if value < 8.0:
        return "spr_4_8"
    return "spr_ge_8"


def _facing_size_bucket(facing_size_pct_pot: float) -> str:
    value = float(facing_size_pct_pot)
    if value <= 0.33:
        return "tiny"
    if value <= 0.66:
        return "small"
    if value <= 1.00:
        return "medium"
    if value <= 1.50:
        return "large"
    return "overbet"


def _board_type_compact(
    *,
    paired: bool,
    rainbow: bool,
    monotone: bool,
    two_tone: bool,
    flush_completed: bool,
    straight_completed: bool,
    connected: bool,
) -> str:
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


def _derive_draw_missed(
    *,
    street: str,
    board_two_tone: bool,
    board_flush_completed: bool,
    board_connected: bool,
    board_straight_completed: bool,
) -> bool:
    if street != "river":
        return False
    missed_flush = bool(board_two_tone and not board_flush_completed)
    missed_straight = bool(board_connected and not board_straight_completed)
    return bool(missed_flush or missed_straight)


def _vulnerability_bucket(vulnerability_score: float, hand_subgroup: str) -> str:
    subgroup = str(hand_subgroup or "NA")
    if subgroup in {"Air", "Gutshot", "Straight Draw", "Flush Draw", "Combo Draw"} or "Draw" in subgroup:
        return "not_applicable"
    value = float(vulnerability_score)
    if value <= 0.05:
        return "very_low"
    if value <= 0.20:
        return "low"
    if value <= 0.40:
        return "medium"
    if value <= 0.65:
        return "high"
    return "very_high"


def derive_opponent_perceived_strength_v3(spot: GeneratedSpot) -> float:
    last_action_type = derive_hero_prev_street_last_action_type(spot)
    if last_action_type == "NA":
        return 0.0

    last_aggr_size_pct_pot = derive_hero_prev_street_last_aggressive_size_pct_pot(spot)
    total_invest_pct_pot = derive_hero_prev_street_total_investment_pct_pot(spot)
    called_raise = derive_hero_prev_street_called_raise(spot)
    ended_aggressive = derive_previous_street_ended_aggressive(spot)
    current_aggressor = derive_current_aggressor(spot)

    base = {
        "check": -0.80,
        "call_bet": 0.08,
        "call_raise": 0.58,
        "bet": 0.80,
        "raise": 1.18,
    }.get(last_action_type, 0.0)

    size_bonus = _clamp(0.55 * float(last_aggr_size_pct_pot), 0.0, 0.85)
    invest_bonus = _clamp(0.18 * float(total_invest_pct_pot), 0.0, 0.45)

    facing_bonus = 0.0
    if spot.node == "facing_bet":
        facing_bonus += 0.18
    elif spot.node == "facing_raise":
        facing_bonus += 0.42

    aggressor_bonus = 0.15 if current_aggressor == "hero" else 0.0
    line_bonus = 0.10 if ended_aggressive and last_action_type in {"bet", "raise"} else 0.0
    call_raise_bonus = 0.14 if called_raise else 0.0

    score = base
    if last_action_type in {"bet", "raise"}:
        score += size_bonus
    score += invest_bonus + facing_bonus + aggressor_bonus + line_bonus + call_raise_bonus

    if last_action_type == "check" and not ended_aggressive:
        score -= 0.08

    return round(_clamp(score, -2.5, 2.5), 6)


def derive_predictors_v3(spot: GeneratedSpot) -> dict[str, Any]:
    base = derive_predictors_v1(spot)
    current_aggressor = derive_current_aggressor(spot)
    previous_action_summary = summarize_previous_action(spot)
    ops = derive_opponent_perceived_strength_v3(spot)
    hand_equity_bucket = _equity_bucket(base.hand_equity)
    current_strength_bucket = _equity_bucket(base.current_strength)
    ops_bucket = _opponent_perceived_strength_bucket(ops)
    spr_bucket = _spr_bucket(base.spr)
    facing_size_bucket = _facing_size_bucket(base.facing_size_pct_pot)
    board_type_compact = _board_type_compact(
        paired=base.board_state.paired,
        rainbow=base.board_state.rainbow,
        monotone=base.board_state.monotone,
        two_tone=base.board_state.two_tone,
        flush_completed=base.board_state.flush_completed,
        straight_completed=base.board_state.straight_completed,
        connected=base.board_state.connected,
    )
    draw_missed = _derive_draw_missed(
        street=base.street,
        board_two_tone=base.board_state.two_tone,
        board_flush_completed=base.board_state.flush_completed,
        board_connected=base.board_state.connected,
        board_straight_completed=base.board_state.straight_completed,
    )
    vulnerability_bucket = _vulnerability_bucket(base.vulnerability_score, base.hand_subgroup)

    is_flop_turn = base.street in {"flop", "turn"}
    is_river = base.street == "river"

    vulnerability_ft = float(base.vulnerability_score) if is_flop_turn else 0.0
    vulnerability_ft_bucket = vulnerability_bucket if is_flop_turn else "not_applicable"
    spr_ft = float(base.spr) if is_flop_turn else 0.0
    spr_ft_bucket = spr_bucket if is_flop_turn else "not_applicable"
    river_facing_size_pct_pot = float(base.facing_size_pct_pot) if is_river else 0.0
    river_facing_size_raw = float(base.facing_size_raw) if is_river else 0.0
    river_facing_size_bucket = facing_size_bucket if is_river else "not_applicable"
    river_previous_action_summary = previous_action_summary if is_river else "not_applicable"

    villain_type = str(base.villain_type)

    return {
        "feature_version": FEATURE_VERSION_V3,
        "villain_type": villain_type,
        "scenario_id": base.scenario_id,
        "street": base.street,
        "node": base.node,
        "open_action_type": base.open_action_type,
        "villain_is_ip": base.villain_is_ip,
        "hand_equity": base.hand_equity,
        "hand_equity_bucket": hand_equity_bucket,
        "current_strength": base.current_strength,
        "current_strength_bucket": current_strength_bucket,
        "hand_subgroup": base.hand_subgroup,
        "previous_action_summary": previous_action_summary,
        "current_aggressor": current_aggressor,
        "opponent_perceived_strength": ops,
        "opponent_perceived_strength_bucket": ops_bucket,
        "spr": base.spr,
        "spr_bucket": spr_bucket,
        "facing_size_raw": base.facing_size_raw,
        "facing_size_pct_pot": base.facing_size_pct_pot,
        "facing_size_pct_stack": base.facing_size_pct_stack,
        "facing_size_bucket": facing_size_bucket,
        "board_high_card_bucket": derive_board_high_card_bucket(spot.board),
        "board_type_compact": board_type_compact,
        "draw_missed": draw_missed,
        "vulnerability_score": base.vulnerability_score,
        "vulnerability_bucket": vulnerability_bucket,
        "vulnerability_ft": vulnerability_ft,
        "vulnerability_ft_bucket": vulnerability_ft_bucket,
        "spr_ft": spr_ft,
        "spr_ft_bucket": spr_ft_bucket,
        "river_facing_size_pct_pot": river_facing_size_pct_pot,
        "river_facing_size_raw": river_facing_size_raw,
        "river_facing_size_bucket": river_facing_size_bucket,
        "river_previous_action_summary": river_previous_action_summary,
        "vx_current_aggressor": f"{villain_type}__{current_aggressor}",
        "vx_hand_subgroup": f"{villain_type}__{base.hand_subgroup}",
        "vx_hand_equity_bucket": f"{villain_type}__{hand_equity_bucket}",
        "vx_current_strength_bucket": f"{villain_type}__{current_strength_bucket}",
        "vx_previous_action_summary": f"{villain_type}__{previous_action_summary}",
        "vx_opponent_perceived_strength_bucket": f"{villain_type}__{ops_bucket}",
        "vx_scenario_id": f"{villain_type}__{base.scenario_id}",
        "vx_vulnerability_ft_bucket": f"{villain_type}__{vulnerability_ft_bucket}",
        "vx_spr_ft_bucket": f"{villain_type}__{spr_ft_bucket}",
        "vx_facing_size_bucket": f"{villain_type}__{facing_size_bucket}",
        "vx_river_facing_size_bucket": f"{villain_type}__{river_facing_size_bucket}",
        "vx_river_previous_action_summary": f"{villain_type}__{river_previous_action_summary}",
    }


OPEN_ACTION_FEATURE_COLUMNS_V3 = [
    "villain_type",
    "current_aggressor",
    "hand_subgroup",
    "hand_equity",
    "hand_equity_bucket",
    "current_strength",
    "current_strength_bucket",
    "previous_action_summary",
    "opponent_perceived_strength",
    "opponent_perceived_strength_bucket",
    "scenario_id",
    "street",
    "open_action_type",
    "villain_is_ip",
    "board_type_compact",
    "vx_current_aggressor",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_opponent_perceived_strength_bucket",
    "vx_scenario_id",
]

FACING_ACTION_FEATURE_COLUMNS_V3 = [
    "villain_type",
    "current_aggressor",
    "hand_subgroup",
    "hand_equity",
    "hand_equity_bucket",
    "current_strength",
    "current_strength_bucket",
    "previous_action_summary",
    "opponent_perceived_strength",
    "opponent_perceived_strength_bucket",
    "scenario_id",
    "street",
    "villain_is_ip",
    "board_type_compact",
    "draw_missed",
    "spr",
    "spr_bucket",
    "spr_ft",
    "spr_ft_bucket",
    "facing_size_raw",
    "facing_size_pct_pot",
    "facing_size_bucket",
    "vulnerability_score",
    "vulnerability_bucket",
    "vulnerability_ft",
    "vulnerability_ft_bucket",
    "river_facing_size_pct_pot",
    "river_facing_size_raw",
    "river_facing_size_bucket",
    "river_previous_action_summary",
    "vx_current_aggressor",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_opponent_perceived_strength_bucket",
    "vx_scenario_id",
    "vx_vulnerability_ft_bucket",
    "vx_spr_ft_bucket",
    "vx_facing_size_bucket",
    "vx_river_facing_size_bucket",
    "vx_river_previous_action_summary",
]

OPEN_ACTION_CATEGORICAL_COLUMNS_V3 = [
    "villain_type",
    "current_aggressor",
    "hand_subgroup",
    "hand_equity_bucket",
    "current_strength_bucket",
    "previous_action_summary",
    "opponent_perceived_strength_bucket",
    "scenario_id",
    "street",
    "open_action_type",
    "board_type_compact",
    "vx_current_aggressor",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_opponent_perceived_strength_bucket",
    "vx_scenario_id",
]

FACING_ACTION_CATEGORICAL_COLUMNS_V3 = [
    "villain_type",
    "current_aggressor",
    "hand_subgroup",
    "hand_equity_bucket",
    "current_strength_bucket",
    "previous_action_summary",
    "opponent_perceived_strength_bucket",
    "scenario_id",
    "street",
    "board_type_compact",
    "draw_missed",
    "spr_bucket",
    "spr_ft_bucket",
    "facing_size_bucket",
    "vulnerability_bucket",
    "vulnerability_ft_bucket",
    "river_facing_size_bucket",
    "river_previous_action_summary",
    "vx_current_aggressor",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_opponent_perceived_strength_bucket",
    "vx_scenario_id",
    "vx_vulnerability_ft_bucket",
    "vx_spr_ft_bucket",
    "vx_facing_size_bucket",
    "vx_river_facing_size_bucket",
    "vx_river_previous_action_summary",
]


def feature_columns_for_node_v3(node: str) -> list[str]:
    if node == "open_action":
        return list(OPEN_ACTION_FEATURE_COLUMNS_V3)
    return list(FACING_ACTION_FEATURE_COLUMNS_V3)


def categorical_feature_columns_for_node_v3(node: str) -> list[str]:
    if node == "open_action":
        return list(OPEN_ACTION_CATEGORICAL_COLUMNS_V3)
    return list(FACING_ACTION_CATEGORICAL_COLUMNS_V3)
