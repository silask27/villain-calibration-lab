from __future__ import annotations

from typing import Iterable

from lab.schemas import ActionLabelCode

VALID_ACTIONS: tuple[ActionLabelCode, ...] = ("x", "b", "f", "c", "r")
ACTION_DISPLAY = {
    "x": "check",
    "b": "bet",
    "f": "fold",
    "c": "call",
    "r": "raise",
}
QUIT_ACTIONS: set[str] = {"q", "quit"}


def one_hot_distribution(action: ActionLabelCode, legal_actions: list[ActionLabelCode] | None = None) -> dict[str, float]:
    keys = list(legal_actions) if legal_actions is not None else (["x", "b"] if action in {"x", "b"} else ["f", "c", "r"])
    return {key: (1.0 if key == action else 0.0) for key in keys}


def percentages_to_distribution(
    legal_actions: list[ActionLabelCode],
    percentages: dict[str, int | float],
) -> dict[str, float]:
    ordered = [str(action) for action in legal_actions]
    out: dict[str, float] = {}
    total = 0.0

    for action in ordered:
        value = float(percentages.get(action, 0))
        if value < 0 or value > 100:
            raise ValueError(f"Percentage for {action} must be between 0 and 100.")
        if round(value) % 5 != 0:
            raise ValueError(f"Percentage for {action} must be in 5% increments.")
        out[action] = value / 100.0
        total += value

    if round(total) != 100:
        raise ValueError(f"Action percentages must sum to 100, got {total}.")

    return out


def distribution_to_top_action(
    distribution: dict[str, float],
    legal_actions: list[ActionLabelCode],
) -> ActionLabelCode:
    best_action = legal_actions[0]
    best_value = float(distribution.get(best_action, 0.0))

    for action in legal_actions[1:]:
        value = float(distribution.get(action, 0.0))
        if value > best_value:
            best_action = action
            best_value = value

    return best_action


def distribution_to_percentages(
    distribution: dict[str, float],
    legal_actions: list[ActionLabelCode],
) -> dict[str, int]:
    out: dict[str, int] = {}
    running = 0
    for idx, action in enumerate(legal_actions):
        if idx == len(legal_actions) - 1:
            pct = 100 - running
        else:
            pct = int(round(float(distribution.get(action, 0.0)) * 100))
            running += pct
        out[action] = pct
    return out


def action_display_pairs(legal_actions: list[ActionLabelCode]) -> str:
    return " / ".join(f"{action}={ACTION_DISPLAY[action]}" for action in legal_actions)


def format_distribution_for_cli(
    distribution: dict[str, float],
    legal_actions: list[ActionLabelCode],
) -> str:
    pcts = distribution_to_percentages(distribution, legal_actions)
    return " | ".join(f"{ACTION_DISPLAY[action]} {pcts[action]}%" for action in legal_actions)


def parse_percentage_input(raw: str, legal_actions: list[ActionLabelCode]) -> dict[str, int]:
    cleaned = raw.replace(",", " ").replace("/", " ").replace("%", " ")
    tokens = [token for token in cleaned.split() if token]

    if len(tokens) != len(legal_actions):
        raise ValueError(
            f"Enter {len(legal_actions)} percentages in order: {action_display_pairs(legal_actions)}"
        )

    values: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError("Percentages must be whole numbers in 5% increments.") from exc
        values.append(value)

    out = {action: value for action, value in zip(legal_actions, values)}
    percentages_to_distribution(legal_actions, out)
    return out


def prompt_action_distribution(legal_actions: list[ActionLabelCode]) -> dict[str, float] | None:
    print(f"Enter percentages in 5% increments: {action_display_pairs(legal_actions)}")
    while True:
        raw = input("dist % > ").strip().lower()
        if raw in QUIT_ACTIONS:
            return None
        try:
            percentages = parse_percentage_input(raw, legal_actions)
            return percentages_to_distribution(legal_actions, percentages)
        except ValueError as exc:
            print(str(exc))


def prompt_size_if_needed(action: ActionLabelCode) -> float | None:
    if action not in {"b", "r"}:
        return None

    while True:
        raw = input("size > ").strip().lower()
        if raw in QUIT_ACTIONS:
            raise KeyboardInterrupt("User quit during size prompt.")
        try:
            value = float(raw)
        except ValueError:
            print("Size must be a number.")
            continue
        if value <= 0:
            print("Size must be greater than 0.")
            continue
        return round(value, 2)


def normalize_distribution_for_actions(
    distribution: dict[str, float],
    legal_actions: Iterable[ActionLabelCode],
) -> dict[str, float]:
    ordered = [str(action) for action in legal_actions]
    total = sum(float(distribution.get(action, 0.0)) for action in ordered)
    if total <= 0:
        raise ValueError("Distribution total must be positive.")
    return {action: float(distribution.get(action, 0.0)) / total for action in ordered}
