from __future__ import annotations

from typing import Iterable

from lab.schemas import GeneratedSpot, PriorActionEvent


POSTFLOP_STARTING_POT_BY_FAMILY: dict[str, float] = {
    "srp": 8.0,
    "limp_iso": 12.0,
    "3bet": 30.0,
    "4bet": 80.0,
}


def scenario_family(scenario_id: str) -> str:
    raw = str(scenario_id).lower()
    if "4bet" in raw:
        return "4bet"
    if "3bet" in raw:
        return "3bet"
    if "limp" in raw or "iso" in raw:
        return "limp_iso"
    return "srp"


def scenario_starting_pot(scenario_id: str) -> float:
    return POSTFLOP_STARTING_POT_BY_FAMILY[scenario_family(scenario_id)]


def sum_action_amounts(events: Iterable[PriorActionEvent], *, actor: str | None = None) -> float:
    """
    Return chip contributions represented by a street action log.

    Bet/raise amounts are stored as the total size the actor has moved to on
    that street, while call events often omit an amount. For pot and stack
    progression, a call still contributes the amount needed to match the current
    bet/raise. Tracking committed chips by street keeps 4bet/SRP/etc. starting
    pots plus prior calls consistent.
    """
    committed_by_street: dict[str, dict[str, float]] = {}
    highest_by_street: dict[str, float] = {}
    total = 0.0
    for event in events:
        street = str(event.street)
        committed = committed_by_street.setdefault(street, {"hero": 0.0, "villain": 0.0})
        highest = highest_by_street.get(street, 0.0)
        action = str(event.action)
        amount = None if event.amount is None else float(event.amount)
        contribution = 0.0

        if action in {"bet", "raise"} and amount is not None:
            contribution = max(0.0, amount - committed[event.actor])
            committed[event.actor] += contribution
            highest = max(highest, committed[event.actor])
            highest_by_street[street] = highest
        elif action == "call":
            if amount is None:
                contribution = max(0.0, highest - committed[event.actor])
            else:
                contribution = max(0.0, amount)
            committed[event.actor] += contribution
            highest = max(highest, committed[event.actor])
            highest_by_street[street] = highest

        if actor is None or event.actor == actor:
            total += contribution
    return round(total, 1)


def previous_street_name(street: str) -> str | None:
    return {"turn": "flop", "river": "turn"}.get(str(street))


def events_for_street(events: Iterable[PriorActionEvent], street: str) -> list[PriorActionEvent]:
    return [event for event in events if event.street == street]


def street_start_pot(
    *,
    scenario_id: str,
    prior_actions: Iterable[PriorActionEvent],
    target_street: str,
) -> float:
    pot = scenario_starting_pot(scenario_id)
    for street_name in ("flop", "turn", "river"):
        if street_name == target_street:
            return round(max(1.0, pot), 1)
        pot = round(max(1.0, pot + sum_action_amounts(events_for_street(prior_actions, street_name))), 1)
    return round(max(1.0, pot), 1)


def latest_facing_event_index(spot: GeneratedSpot) -> int | None:
    current_events = events_for_street(spot.prior_actions, spot.street)
    if spot.node == "open_action":
        return None

    target_action = "bet" if spot.node == "facing_bet" else "raise"
    target_actor = "hero"
    target_amount = float(spot.facing_action.amount or 0.0)
    fallback_idx: int | None = None

    for idx, event in enumerate(current_events):
        if event.actor == target_actor and event.action == target_action:
            fallback_idx = idx
            if event.amount is not None and abs(float(event.amount) - target_amount) < 1e-6:
                return idx
    return fallback_idx


def decision_pot_before_latest_action(spot: GeneratedSpot) -> float:
    base = street_start_pot(
        scenario_id=spot.scenario_id,
        prior_actions=spot.prior_actions,
        target_street=spot.street,
    )
    current_events = events_for_street(spot.prior_actions, spot.street)
    latest_idx = latest_facing_event_index(spot)
    if latest_idx is None:
        return round(max(1.0, base + sum_action_amounts(current_events)), 1)
    return round(max(1.0, base + sum_action_amounts(current_events[:latest_idx])), 1)


def previous_bet_before_facing_raise(spot: GeneratedSpot) -> float:
    if spot.node != "facing_raise":
        return 0.0
    current_events = events_for_street(spot.prior_actions, spot.street)
    latest_idx = latest_facing_event_index(spot)
    search_events = current_events if latest_idx is None else current_events[:latest_idx]
    for event in reversed(search_events):
        if event.action == "bet" and event.amount is not None:
            return float(event.amount)
    return 0.0


def facing_raise_multiple(spot: GeneratedSpot) -> float:
    previous_bet = previous_bet_before_facing_raise(spot)
    if previous_bet <= 0.0 or spot.facing_action.amount is None:
        return 0.0
    return float(spot.facing_action.amount) / previous_bet
