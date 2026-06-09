from __future__ import annotations

from lab.labeling import ACTION_DISPLAY
from lab.schemas import GeneratedSpot, PriorActionEvent

SCENARIO_ID_VILLAIN_UI_MAP = {
    "srp_ip_btn_vs_bb": "BB Defend",
    "srp_oop_utg_vs_btn": "BTN Defend",
    "3bet_ip_co_vs_hj": "3Bet Defend OOP",
    "3bet_oop_sb_vs_co": "3Bet Defend IP",
    "4bet_ip_co_vs_sb": "4Bet Defend OOP",
    "4bet_oop_hj_vs_co": "4Bet Defend IP",
    "bb_defend_oop_bb_vs_btn": "BTN Open IP",
    "btn_defend_ip_btn_vs_utg": "UTG Open OOP",
    "3bet_defend_oop_hj_vs_co": "3Bet IP",
    "3bet_defend_ip_co_vs_sb": "3Bet OOP",
    "4bet_defend_oop_sb_vs_co": "4Bet IP",
    "4bet_defend_ip_co_vs_hj": "4Bet OOP",
    "limp_iso_ip_co_vs_hj": "Limp Call OOP",
    "limp_iso_oop_sb_vs_hj": "Limp Call IP",
}


def scenario_id_for_villain_ui(scenario_id: str) -> str:
    return SCENARIO_ID_VILLAIN_UI_MAP.get(scenario_id, scenario_id)


def actor_name_for_villain_ui(actor: str) -> str:
    if actor == "villain":
        return "we"
    if actor == "hero":
        return "they"
    return str(actor)


def format_action_events_for_villain_ui(events: list[PriorActionEvent]) -> str:
    parts: list[str] = []
    for event in events:
        actor = actor_name_for_villain_ui(event.actor)
        if event.amount is None:
            parts.append(f"{actor} {event.action}")
        else:
            parts.append(f"{actor} {event.action} {event.amount}")
    return ", ".join(parts)


def _allowed_response_display(legal_actions: list[str]) -> str:
    return " / ".join(f"{action}({ACTION_DISPLAY[action]})" for action in legal_actions)


def format_spot_for_cli(spot: GeneratedSpot) -> str:
    lines: list[str] = [
        f"Scenario: {scenario_id_for_villain_ui(spot.scenario_id)}",
        f"Villain type: {spot.villain_type}",
        f"Street: {spot.street}",
        f"Node: {spot.node}",
        f"Pot size: {spot.pot_size}",
        f"Effective stack size: {spot.effective_stack_size}",
        f"Board: {' '.join(spot.board)}",
        f"Our hand: {' '.join(spot.villain_hand)}",
    ]

    previous_street_events = [event for event in spot.prior_actions if event.street != spot.street]
    current_street_prefix = [event for event in spot.prior_actions if event.street == spot.street]

    if previous_street_events:
        lines.append(f"Previous action: {format_action_events_for_villain_ui(previous_street_events)}")
    else:
        lines.append("Previous action: NA")

    if spot.node == "open_action":
        if spot.open_action_type == "first_to_act":
            lines.append("Action facing: we are first to act")
        else:
            lines.append("Action facing: they check")
    else:
        prefix_text = format_action_events_for_villain_ui(current_street_prefix)
        if spot.facing_action.kind == "bet":
            if prefix_text:
                lines.append(f"Action facing: {prefix_text} | facing bet {spot.facing_action.amount}")
            else:
                lines.append(f"Action facing: facing bet {spot.facing_action.amount}")
        elif spot.facing_action.kind == "raise":
            if prefix_text:
                lines.append(f"Action facing: {prefix_text} | facing raise {spot.facing_action.amount}")
            else:
                lines.append(f"Action facing: facing raise {spot.facing_action.amount}")

    lines.append(f"Allowed responses: {_allowed_response_display(spot.legal_actions)}")
    return "\n".join(lines)
