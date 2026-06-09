# File: lab/features.py
# Purpose: Derive stored predictor variables for the standalone villain calibration lab.
#
# This file reads a GeneratedSpot and produces the exact predictor set we locked:
# - villain_type
# - scenario_id
# - street
# - node
# - open_action_type
# - villain_is_ip
# - pot_size
# - effective_stack_size
# - spr
# - facing_size_raw
# - facing_size_pct_pot
# - facing_size_pct_stack
# - hand_equity
# - hand_subgroup
# - previous_action_summary
# - current_aggressor
# - previous_street_villain_last_action
# - hero_prev_street_last_action_type
# - hero_prev_street_last_aggressive_size_pct_pot
# - hero_prev_street_total_investment_pct_pot
# - hero_prev_street_called_raise
# - previous_street_ended_aggressive
# - opponent_perceived_strength
# - board_high_card_bucket
# - board_state flags
# - vulnerability_score
#
# Equity / subgroup rule:
# - use bucketizer.py directly
# - hand equity is villain hand equity vs the v7 scenario/fixed hero comparison mix
# - current strength is villain's current made-hand score vs the same comparison mix
# - hand subgroup is determined by bucketizer.subgroup_of(...)
#
# Board-state rule:
# - store primitive board flags only
# - do NOT hard-store "dry" / "wet"
# - those can be derived later during training / feature engineering
#
# Vulnerability rule:
# - a simple nonnegative interaction-style metric
# - only applies to made hands on flop / turn
# - river vulnerability is always 0.0
# - intended to capture how likely a strong/high-equity made hand is to lose equity
#   on future cards, especially OOP and on dynamic textures

from __future__ import annotations

import hashlib

from api.app.engine import bucketizer as bz
from api.app.engine.board_texture import evaluate_board_texture
from api.app.data.catalog import get_scenario
from api.app.engine.cards import normalize_cards
from lab.pot_utils import (
    decision_pot_before_latest_action,
    events_for_street,
    facing_raise_multiple,
    previous_bet_before_facing_raise,
    previous_street_name,
    street_start_pot,
    sum_action_amounts,
)
from lab.schemas import BoardStateFlags, DerivedPredictors, GeneratedSpot


FEATURE_VERSION = "v8"


def _stable_seed_from_spot(spot: GeneratedSpot) -> int:
    """
    Build a stable deterministic seed from the raw spot so MC equity is reproducible.
    """
    raw = "|".join(
        [
            spot.spot_id,
            spot.villain_type,
            spot.scenario_id,
            spot.street,
            "".join(spot.board),
            "".join(spot.villain_hand),
        ]
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _scenario_hero_range_tokens(spot: GeneratedSpot) -> tuple[str, ...]:
    try:
        scenario = get_scenario(spot.scenario_id)
    except Exception:
        return ()
    return tuple(getattr(scenario, "hero_range_tokens", ()) or ())


def _compute_hand_metrics_and_subgroup(spot: GeneratedSpot) -> tuple[float, float, str]:
    """
    Compute villain hand equity, current strength, and subgroup using bucketizer.py directly.
    """
    board = normalize_cards(spot.board)
    hole_cards = normalize_cards(spot.villain_hand)
    hole = tuple(sorted((hole_cards[0], hole_cards[1])))

    subgroup = bz.subgroup_of(hole, board)
    hero_mix = bz.selected_hero_range_mix(
        villain_profile_id=spot.villain_type,
        scenario_hero_range_tokens=_scenario_hero_range_tokens(spot),
    )
    current_strength = bz.current_score_vs_hybrid_hero_range_exact(hole, board, hero_mix)

    if len(board) == 5:
        equity = bz.equity_vs_hybrid_hero_range_river_exact(hole, board, hero_mix)
    else:
        iters = bz.resolve_iters(board, None)
        equity = bz.equity_vs_hybrid_hero_range_mc(
            villain_hole=hole,
            board=board,
            hero_mix=hero_mix,
            iters=iters,
            equity_base_seed=_stable_seed_from_spot(spot),
            purpose="features_hand_equity",
        )

    return float(equity), float(current_strength), subgroup


def _derive_board_state_flags(board: list[str]) -> BoardStateFlags:
    """
    Convert board_texture.py output into the primitive board-state flags we want to store.

    Stored flags:
    - paired
    - rainbow
    - monotone
    - two_tone
    - flush_completed
    - straight_completed
    - connected

    Notes:
    - "connected" here means the board itself presents straight-draw pressure
      while a straight is not already completed on board
    - "rainbow" is defined functionally as:
        no live flush draw and no completed flush and not monotone
      This is more useful than a strict flop-only suit-count definition
    - "two_tone" is defined functionally as:
        live flush-draw pressure exists, but flush is not already complete, and
        the board is not monotone
    """
    texture = evaluate_board_texture(board)

    monotone = bool(texture.board_is_monotone)
    flush_completed = bool(texture.flush_completed)
    two_tone = bool(texture.flush_draw_present and not flush_completed and not monotone)
    rainbow = bool((not texture.flush_draw_present) and (not flush_completed) and (not monotone))
    connected = bool(texture.straight_draw_present and not texture.straight_completed)

    return BoardStateFlags(
        paired=bool(texture.paired_board),
        rainbow=rainbow,
        monotone=monotone,
        two_tone=two_tone,
        flush_completed=flush_completed,
        straight_completed=bool(texture.straight_completed),
        connected=connected,
    )


def _street_order_value(street: str) -> int:
    return {"flop": 1, "turn": 2, "river": 3}[street]


def _previous_street_name(street: str) -> str | None:
    return previous_street_name(street)


def _events_for_street(spot: GeneratedSpot, street_name: str) -> list:
    return events_for_street(spot.prior_actions, street_name)


def _sum_action_amounts(events: list) -> float:
    return sum_action_amounts(events)


def _street_start_pot_for(spot: GeneratedSpot, target_street: str) -> float:
    return street_start_pot(
        scenario_id=spot.scenario_id,
        prior_actions=spot.prior_actions,
        target_street=target_street,
    )


def derive_current_aggressor(spot: GeneratedSpot) -> str:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return "NA"

    last_aggressor: str | None = None
    for event in _events_for_street(spot, previous_street):
        if event.action in {"bet", "raise"}:
            last_aggressor = event.actor

    return last_aggressor or "none"


def derive_previous_street_villain_last_action(spot: GeneratedSpot) -> str:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return "NA"

    villain_events = [
        event for event in _events_for_street(spot, previous_street)
        if event.actor == "villain"
    ]
    if not villain_events:
        return "NA"

    last_action = villain_events[-1].action
    return last_action if last_action in {"check", "call", "bet", "raise"} else "NA"



def derive_hero_prev_street_last_action_type(spot: GeneratedSpot) -> str:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return "NA"

    hero_events = [
        event for event in _events_for_street(spot, previous_street)
        if event.actor == "hero"
    ]
    if not hero_events:
        return "NA"

    last_event = hero_events[-1]
    if last_event.action == "check":
        return "check"
    if last_event.action == "bet":
        return "bet"
    if last_event.action == "raise":
        return "raise"
    if last_event.action == "call":
        had_previous_raise = any(
            event.action == "raise" for event in _events_for_street(spot, previous_street)
        )
        return "call_raise" if had_previous_raise else "call_bet"
    return "NA"


def derive_hero_prev_street_last_aggressive_size_pct_pot(spot: GeneratedSpot) -> float:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return 0.0

    street_start_pot = _street_start_pot_for(spot, previous_street)
    if street_start_pot <= 0:
        return 0.0

    hero_aggressive_events = [
        event for event in _events_for_street(spot, previous_street)
        if event.actor == "hero" and event.action in {"bet", "raise"}
    ]
    if not hero_aggressive_events:
        return 0.0

    last_aggressive = hero_aggressive_events[-1]
    return float(round(float(last_aggressive.amount or 0.0) / street_start_pot, 6))


def derive_hero_prev_street_total_investment_pct_pot(spot: GeneratedSpot) -> float:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return 0.0

    street_start_pot = _street_start_pot_for(spot, previous_street)
    if street_start_pot <= 0:
        return 0.0

    hero_total = sum(
        float(event.amount or 0.0)
        for event in _events_for_street(spot, previous_street)
        if event.actor == "hero" and event.action in {"bet", "raise", "call"}
    )
    return float(round(hero_total / street_start_pot, 6))


def derive_hero_prev_street_called_raise(spot: GeneratedSpot) -> bool:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return False

    events = _events_for_street(spot, previous_street)
    for idx, event in enumerate(events):
        if event.actor == "hero" and event.action == "call":
            if any(prior.action == "raise" for prior in events[:idx]):
                return True
    return False


def derive_previous_street_ended_aggressive(spot: GeneratedSpot) -> bool:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return False
    return any(event.action in {"bet", "raise"} for event in _events_for_street(spot, previous_street))


def derive_board_high_card_bucket(board: list[str]) -> str:
    high_ranks = {"Q", "K", "A"}
    max_rank = max((card[0] for card in board), key=lambda rank: bz.RANK_TO_VALUE[rank])
    return "high" if max_rank in high_ranks else "low"




def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _action_size_strength_multiplier(*, amount: float | None, street_start_pot: float) -> float:
    if amount is None or street_start_pot <= 0:
        return 1.0

    ratio = float(amount) / float(street_start_pot)
    return _clamp(0.80 + (0.60 * ratio), 0.75, 1.90)


def derive_opponent_perceived_strength(spot: GeneratedSpot) -> float:
    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return 0.0

    last_action_type = derive_hero_prev_street_last_action_type(spot)
    if last_action_type == "NA":
        return 0.0

    last_aggressive_size_pct_pot = derive_hero_prev_street_last_aggressive_size_pct_pot(spot)
    total_investment_pct_pot = derive_hero_prev_street_total_investment_pct_pot(spot)
    called_raise = derive_hero_prev_street_called_raise(spot)
    ended_aggressive = derive_previous_street_ended_aggressive(spot)
    current_aggressor = derive_current_aggressor(spot)

    size_multiplier = _clamp(0.85 + (0.35 * last_aggressive_size_pct_pot), 0.80, 1.80)
    investment_bonus = _clamp(0.15 * total_investment_pct_pot, 0.0, 0.45)

    score_map = {
        "check": -0.70,
        "call_bet": 0.10,
        "call_raise": 0.55,
        "bet": 0.70 * size_multiplier,
        "raise": 1.05 * size_multiplier,
    }
    score = float(score_map.get(last_action_type, 0.0))
    score += investment_bonus

    if called_raise:
        score += 0.15
    if current_aggressor == "hero":
        score += 0.15
    if ended_aggressive and last_action_type in {"bet", "raise"}:
        score += 0.10
    if (not ended_aggressive) and last_action_type == "check":
        score -= 0.10

    return float(round(_clamp(score, -2.5, 2.5), 6))


def summarize_previous_action(spot: GeneratedSpot) -> str:
    """
    Build a compact categorical summary of the previous street's action line.

    We intentionally keep this simple and low-cardinality:
    - only the immediately previous street is summarized
    - bet / raise sizes are NOT embedded in the summary string
    - if there is no previous-street action, return 'NA'

    Examples:
      "hero_bet>villain_call"
      "hero_bet>villain_raise>hero_call"
      "hero_check>villain_check"
      "NA"
    """
    if spot.street == "flop":
        return "NA"

    current_street_value = _street_order_value(spot.street)
    previous_street = None
    for name, value in {"flop": 1, "turn": 2, "river": 3}.items():
        if value == current_street_value - 1:
            previous_street = name
            break

    if previous_street is None:
        return "NA"

    previous_events = [event for event in spot.prior_actions if event.street == previous_street]
    if not previous_events:
        return "NA"

    return ">".join(f"{event.actor}_{event.action}" for event in previous_events)


def _is_made_hand_subgroup(subgroup: str) -> bool:
    """
    Made hands that can reasonably carry vulnerability on flop / turn.

    We exclude draws and pure air. We include both one-pair+ and stronger made hands.
    """
    return subgroup in {
        "Overpair",
        "Top Pair",
        "Mid Pair",
        "Low Pair",
        "Two Pair",
        "Trips",
        "Set",
        "Straight",
        "Flush",
        "Full House",
        "Quads",
        "Straight Flush",
    }


def _compute_vulnerability_score(
    *,
    spot: GeneratedSpot,
    hand_equity: float,
    hand_subgroup: str,
    board_state: BoardStateFlags,
) -> float:
    """
    Simple interaction-style vulnerability metric.

    Design goals:
    - 0.0 on river
    - 0.0 for draws / air
    - larger when:
        * made hand has meaningful equity
        * board is connected
        * board is two-tone
        * villain is OOP

    This is intentionally lightweight and transparent.
    """
    if spot.street == "river":
        return 0.0

    if not _is_made_hand_subgroup(hand_subgroup):
        return 0.0

    texture_pressure = (0.65 * float(board_state.connected)) + (0.35 * float(board_state.two_tone))
    if texture_pressure <= 0.0:
        return 0.0

    position_multiplier = 1.00 if spot.villain_is_ip else 1.10

    vulnerability = hand_equity * texture_pressure * position_multiplier
    return float(round(max(0.0, vulnerability), 6))


def derive_predictors(spot: GeneratedSpot) -> DerivedPredictors:
    """
    Derive the finalized predictor variables for one generated spot.
    """
    hand_equity, current_strength, hand_subgroup = _compute_hand_metrics_and_subgroup(spot)
    board_state = _derive_board_state_flags(spot.board)

    current_decision_pot = decision_pot_before_latest_action(spot)
    current_street_start_pot = _street_start_pot_for(spot, spot.street)
    facing_previous_bet_raw = previous_bet_before_facing_raise(spot)
    facing_raise_multiple_value = facing_raise_multiple(spot)

    facing_size_raw = float(spot.facing_action.amount or 0.0)
    facing_size_pct_pot = float(facing_size_raw / current_decision_pot) if current_decision_pot > 0 else 0.0
    facing_size_pct_stack = float(facing_size_raw / spot.effective_stack_size) if spot.effective_stack_size > 0 else 0.0
    spr = float(spot.effective_stack_size / current_decision_pot) if current_decision_pot > 0 else 0.0

    current_aggressor = derive_current_aggressor(spot)
    previous_street_villain_last_action = derive_previous_street_villain_last_action(spot)
    hero_prev_street_last_action_type = derive_hero_prev_street_last_action_type(spot)
    hero_prev_street_last_aggressive_size_pct_pot = derive_hero_prev_street_last_aggressive_size_pct_pot(spot)
    hero_prev_street_total_investment_pct_pot = derive_hero_prev_street_total_investment_pct_pot(spot)
    hero_prev_street_called_raise = derive_hero_prev_street_called_raise(spot)
    previous_street_ended_aggressive = derive_previous_street_ended_aggressive(spot)
    board_high_card_bucket = derive_board_high_card_bucket(spot.board)

    vulnerability_score = _compute_vulnerability_score(
        spot=spot,
        hand_equity=hand_equity,
        hand_subgroup=hand_subgroup,
        board_state=board_state,
    )

    return DerivedPredictors(
        feature_version=FEATURE_VERSION,
        villain_type=spot.villain_type,
        scenario_id=spot.scenario_id,
        street=spot.street,
        node=spot.node,
        open_action_type=spot.open_action_type,
        villain_is_ip=spot.villain_is_ip,
        pot_size=float(current_decision_pot),
        effective_stack_size=float(spot.effective_stack_size),
        spr=float(spr),
        facing_size_raw=float(facing_size_raw),
        facing_size_pct_pot=float(facing_size_pct_pot),
        facing_size_pct_stack=float(facing_size_pct_stack),
        hand_equity=float(hand_equity),
        current_strength=float(current_strength),
        hand_subgroup=hand_subgroup,
        previous_action_summary=summarize_previous_action(spot),
        current_aggressor=current_aggressor,
        previous_street_villain_last_action=previous_street_villain_last_action,
        hero_prev_street_last_action_type=hero_prev_street_last_action_type,
        hero_prev_street_last_aggressive_size_pct_pot=float(hero_prev_street_last_aggressive_size_pct_pot),
        hero_prev_street_total_investment_pct_pot=float(hero_prev_street_total_investment_pct_pot),
        hero_prev_street_called_raise=bool(hero_prev_street_called_raise),
        previous_street_ended_aggressive=bool(previous_street_ended_aggressive),
        board_high_card_bucket=board_high_card_bucket,
        board_state=board_state,
        opponent_perceived_strength=derive_opponent_perceived_strength(spot),
        vulnerability_score=float(vulnerability_score),
        street_start_pot=float(current_street_start_pot),
        facing_pot_before_action=float(current_decision_pot),
        facing_previous_bet_raw=float(facing_previous_bet_raw),
        facing_raise_multiple=float(facing_raise_multiple_value),
    )


def flatten_predictors_for_model(predictors: DerivedPredictors) -> dict[str, object]:
    """
    Flatten predictors into a plain dict suitable for later model-training code.

    We keep this helper here so the trainer can consume one stable shape.
    """
    return {
        "feature_version": predictors.feature_version,
        "villain_type": predictors.villain_type,
        "scenario_id": predictors.scenario_id,
        "street": predictors.street,
        "node": predictors.node,
        "open_action_type": predictors.open_action_type,
        "villain_is_ip": predictors.villain_is_ip,
        "pot_size": predictors.pot_size,
        "street_start_pot": predictors.street_start_pot,
        "facing_pot_before_action": predictors.facing_pot_before_action,
        "effective_stack_size": predictors.effective_stack_size,
        "spr": predictors.spr,
        "facing_size_raw": predictors.facing_size_raw,
        "facing_size_pct_pot": predictors.facing_size_pct_pot,
        "facing_size_pct_stack": predictors.facing_size_pct_stack,
        "facing_previous_bet_raw": predictors.facing_previous_bet_raw,
        "facing_raise_multiple": predictors.facing_raise_multiple,
        "hand_equity": predictors.hand_equity,
        "current_strength": predictors.current_strength,
        "hand_subgroup": predictors.hand_subgroup,
        "previous_action_summary": predictors.previous_action_summary,
        "current_aggressor": predictors.current_aggressor,
        "previous_street_villain_last_action": predictors.previous_street_villain_last_action,
        "hero_prev_street_last_action_type": predictors.hero_prev_street_last_action_type,
        "hero_prev_street_last_aggressive_size_pct_pot": predictors.hero_prev_street_last_aggressive_size_pct_pot,
        "hero_prev_street_total_investment_pct_pot": predictors.hero_prev_street_total_investment_pct_pot,
        "hero_prev_street_called_raise": predictors.hero_prev_street_called_raise,
        "previous_street_ended_aggressive": predictors.previous_street_ended_aggressive,
        "opponent_perceived_strength": predictors.opponent_perceived_strength,
        "board_high_card_bucket": predictors.board_high_card_bucket,
        "board_paired": predictors.board_state.paired,
        "board_rainbow": predictors.board_state.rainbow,
        "board_monotone": predictors.board_state.monotone,
        "board_two_tone": predictors.board_state.two_tone,
        "board_flush_completed": predictors.board_state.flush_completed,
        "board_straight_completed": predictors.board_state.straight_completed,
        "board_connected": predictors.board_state.connected,
        "vulnerability_score": predictors.vulnerability_score,
    }
