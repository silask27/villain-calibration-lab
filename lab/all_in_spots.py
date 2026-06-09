from __future__ import annotations

import random

from lab.pot_utils import (
    decision_pot_before_latest_action,
    latest_facing_event_index,
    previous_bet_before_facing_raise,
)
from lab.schemas import FacingAction, GeneratedSpot


FACING_BET_ALL_IN_POT_RATIO_RANGE: tuple[float, float] = (0.75, 3.00)
FACING_RAISE_ALL_IN_MULTIPLE_RANGE: tuple[float, float] = (4.00, 8.00)


def is_facing_all_in(spot: GeneratedSpot) -> bool:
    return (
        spot.node in {"facing_bet", "facing_raise"}
        and spot.facing_action.amount is not None
        and float(spot.facing_action.amount) >= float(spot.effective_stack_size) - 1e-6
    )


def _set_latest_facing_amount(spot: GeneratedSpot, amount: float) -> bool:
    idx = latest_facing_event_index(spot)
    if idx is None:
        return False
    current_indices = [i for i, event in enumerate(spot.prior_actions) if event.street == spot.street]
    if idx >= len(current_indices):
        return False
    event = spot.prior_actions[current_indices[idx]]
    event.amount = round(float(amount), 1)
    spot.facing_action = FacingAction(kind=spot.facing_action.kind, amount=round(float(amount), 1))
    spot.pot_size = decision_pot_before_latest_action(spot)
    return True


def _facing_bet_all_in_amount(spot: GeneratedSpot, rng: random.Random) -> float:
    decision_pot = decision_pot_before_latest_action(spot)
    low, high = FACING_BET_ALL_IN_POT_RATIO_RANGE
    ratio = rng.uniform(low, high)
    return round(max(1.0, decision_pot * ratio), 1)


def _facing_raise_all_in_amount(spot: GeneratedSpot, rng: random.Random) -> float:
    previous_bet = previous_bet_before_facing_raise(spot)
    if previous_bet <= 0.0:
        return round(max(1.0, float(spot.facing_action.amount or spot.effective_stack_size)), 1)
    low, high = FACING_RAISE_ALL_IN_MULTIPLE_RANGE
    multiple = rng.uniform(low, high)
    return round(max(previous_bet + 0.5, previous_bet * multiple), 1)


def force_facing_all_in(spot: GeneratedSpot, rng: random.Random | None = None) -> bool:
    if spot.node not in {"facing_bet", "facing_raise"}:
        return False

    local_rng = rng or random.Random(f"force_all_in:{spot.spot_id}")
    if spot.node == "facing_bet":
        amount = _facing_bet_all_in_amount(spot, local_rng)
    else:
        amount = _facing_raise_all_in_amount(spot, local_rng)

    spot.effective_stack_size = round(max(1.0, amount), 1)
    spot.legal_actions = ["f", "c"]
    if not _set_latest_facing_amount(spot, amount):
        return False
    spot.pot_size = decision_pot_before_latest_action(spot)
    try:
        spot.__post_init__()
    except Exception:
        return False
    return True
