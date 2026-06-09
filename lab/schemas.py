# File: lab/schemas.py
# Purpose: Canonical typed data contracts for the standalone villain calibration lab.
# This file defines:
# - the raw generated poker spot shown to the user
# - the derived predictor variables stored for training
# - the user label (action + optional size)
# - the combined training example row
#
# The calibration lab is intentionally independent from the main app flow.
# We save full raw state first, then derived predictors, then the user label.

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4


# ----------------------------
# Type aliases / constants
# ----------------------------

Street = Literal["flop", "turn", "river"]
DecisionNode = Literal["open_action", "facing_bet", "facing_raise"]
OpenActionType = Literal["first_to_act", "checked_to"]
ActionLabelCode = Literal["x", "b", "f", "c", "r"]

VALID_STREETS: set[str] = {"flop", "turn", "river"}
VALID_NODES: set[str] = {"open_action", "facing_bet", "facing_raise"}
VALID_OPEN_ACTION_TYPES: set[str] = {"first_to_act", "checked_to"}
VALID_ACTION_CODES: set[str] = {"x", "b", "f", "c", "r"}
VALID_CURRENT_AGGRESSORS: set[str] = {"NA", "hero", "villain", "none"}
VALID_PREVIOUS_STREET_VILLAIN_ACTIONS: set[str] = {"NA", "check", "call", "bet", "raise"}
VALID_PREVIOUS_HERO_ACTION_TYPES: set[str] = {"NA", "check", "call_bet", "call_raise", "bet", "raise"}
VALID_BOARD_HIGH_CARD_BUCKETS: set[str] = {"high", "low"}


# ----------------------------
# Small utilities
# ----------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_nonempty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def _assert_positive_number(value: float, field_name: str, *, allow_zero: bool = False) -> None:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric.")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{field_name} must be >= 0.")
    else:
        if value <= 0:
            raise ValueError(f"{field_name} must be > 0.")


def _assert_card(card: str, field_name: str) -> None:
    if not isinstance(card, str) or len(card) != 2:
        raise ValueError(f"{field_name} card '{card}' must be a 2-character poker card like 'Ah'.")
    rank = card[0]
    suit = card[1]
    if rank not in "23456789TJQKA":
        raise ValueError(f"{field_name} card '{card}' has invalid rank.")
    if suit not in "cdhs":
        raise ValueError(f"{field_name} card '{card}' has invalid suit.")


def _assert_distinct_cards(cards: list[str], field_name: str) -> None:
    if len(cards) != len(set(cards)):
        raise ValueError(f"{field_name} contains duplicate cards: {cards}")


def dataclass_to_dict(obj: Any) -> Any:
    """
    Recursive serializer for nested dataclasses into plain Python dict/list primitives.
    """
    if is_dataclass(obj):
        return {k: dataclass_to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, list):
        return [dataclass_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    return obj


# ----------------------------
# Core raw-state objects
# ----------------------------

@dataclass(slots=True)
class PriorActionEvent:
    """
    One prior action in the hand line.

    Examples:
      street="flop", actor="hero", action="bet", amount=8.0
      street="turn", actor="villain", action="call", amount=None
      street="river", actor="hero", action="check", amount=None
    """
    street: Street
    actor: Literal["hero", "villain"]
    action: str
    amount: float | None = None

    def __post_init__(self) -> None:
        if self.street not in VALID_STREETS:
            raise ValueError(f"Invalid street: {self.street}")
        if self.actor not in {"hero", "villain"}:
            raise ValueError(f"Invalid actor: {self.actor}")
        _assert_nonempty_string(self.action, "PriorActionEvent.action")
        if self.amount is not None:
            _assert_positive_number(self.amount, "PriorActionEvent.amount", allow_zero=False)


@dataclass(slots=True)
class FacingAction:
    """
    The current action villain is facing at the decision node.

    For open_action:
      kind = "none", amount = None

    For facing_bet:
      kind = "bet", amount = amount villain must call or respond to

    For facing_raise:
      kind = "raise", amount = amount villain must call or respond to
    """
    kind: Literal["none", "bet", "raise"]
    amount: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"none", "bet", "raise"}:
            raise ValueError(f"Invalid FacingAction.kind: {self.kind}")
        if self.kind == "none":
            if self.amount is not None:
                raise ValueError("FacingAction.amount must be None when kind='none'.")
        else:
            if self.amount is None:
                raise ValueError("FacingAction.amount is required when kind is 'bet' or 'raise'.")
            _assert_positive_number(self.amount, "FacingAction.amount", allow_zero=False)


@dataclass(slots=True)
class GeneratedSpot:
    """
    Full raw generated scenario shown to the user.

    This is the permanent source-of-truth training state.
    Derived predictors should be recomputable from this raw spot.
    """
    spot_id: str
    created_at: str

    villain_type: str
    scenario_id: str
    scenario_name: str

    hero_position: str
    villain_position: str
    villain_is_ip: bool
    hero_is_aggressor_preflop: bool

    street: Street
    node: DecisionNode
    open_action_type: OpenActionType | None

    pot_size: float
    effective_stack_size: float

    board: list[str]
    villain_hand: list[str]

    prior_actions: list[PriorActionEvent]
    facing_action: FacingAction

    legal_actions: list[ActionLabelCode]

    def __post_init__(self) -> None:
        _assert_nonempty_string(self.spot_id, "GeneratedSpot.spot_id")
        _assert_nonempty_string(self.created_at, "GeneratedSpot.created_at")
        _assert_nonempty_string(self.villain_type, "GeneratedSpot.villain_type")
        _assert_nonempty_string(self.scenario_id, "GeneratedSpot.scenario_id")
        _assert_nonempty_string(self.scenario_name, "GeneratedSpot.scenario_name")
        _assert_nonempty_string(self.hero_position, "GeneratedSpot.hero_position")
        _assert_nonempty_string(self.villain_position, "GeneratedSpot.villain_position")

        if self.street not in VALID_STREETS:
            raise ValueError(f"Invalid street: {self.street}")
        if self.node not in VALID_NODES:
            raise ValueError(f"Invalid node: {self.node}")

        if self.node == "open_action":
            if self.open_action_type not in VALID_OPEN_ACTION_TYPES:
                raise ValueError(
                    "GeneratedSpot.open_action_type must be 'first_to_act' or 'checked_to' when node='open_action'."
                )
        else:
            if self.open_action_type is not None:
                raise ValueError(
                    "GeneratedSpot.open_action_type must be None unless node='open_action'."
                )

        _assert_positive_number(self.pot_size, "GeneratedSpot.pot_size", allow_zero=False)
        _assert_positive_number(
            self.effective_stack_size,
            "GeneratedSpot.effective_stack_size",
            allow_zero=False,
        )

        required_board_len = {"flop": 3, "turn": 4, "river": 5}[self.street]
        if len(self.board) != required_board_len:
            raise ValueError(
                f"GeneratedSpot.board must have {required_board_len} cards for street '{self.street}', got {len(self.board)}."
            )

        if len(self.villain_hand) != 2:
            raise ValueError("GeneratedSpot.villain_hand must contain exactly 2 cards.")

        for i, card in enumerate(self.board):
            _assert_card(card, f"GeneratedSpot.board[{i}]")
        for i, card in enumerate(self.villain_hand):
            _assert_card(card, f"GeneratedSpot.villain_hand[{i}]")

        _assert_distinct_cards(self.board + self.villain_hand, "GeneratedSpot.board+villain_hand")

        if not self.legal_actions:
            raise ValueError("GeneratedSpot.legal_actions must not be empty.")

        for action_code in self.legal_actions:
            if action_code not in VALID_ACTION_CODES:
                raise ValueError(f"Invalid legal action code: {action_code}")

        expected_legal_actions = {
            "open_action": {"x", "b"},
            "facing_bet": {"f", "c", "r"},
            "facing_raise": {"f", "c", "r"},
        }[self.node]
        legal_action_set = set(self.legal_actions)
        is_facing_all_in = (
            self.node in {"facing_bet", "facing_raise"}
            and self.facing_action.amount is not None
            and float(self.facing_action.amount) >= float(self.effective_stack_size) - 1e-6
        )
        legal_actions_valid = legal_action_set == expected_legal_actions
        if is_facing_all_in and legal_action_set == {"f", "c"}:
            legal_actions_valid = True

        if not legal_actions_valid:
            raise ValueError(
                f"GeneratedSpot.legal_actions {self.legal_actions} do not match expected set {sorted(expected_legal_actions)} for node '{self.node}'."
            )

        # Facing action consistency
        if self.node == "open_action":
            if self.facing_action.kind != "none":
                raise ValueError("For open_action, facing_action.kind must be 'none'.")
        elif self.node == "facing_bet":
            if self.facing_action.kind != "bet":
                raise ValueError("For facing_bet, facing_action.kind must be 'bet'.")
        elif self.node == "facing_raise":
            if self.facing_action.kind != "raise":
                raise ValueError("For facing_raise, facing_action.kind must be 'raise'.")


# ----------------------------
# Derived predictor data
# ----------------------------

@dataclass(slots=True)
class BoardStateFlags:
    """
    Lightweight board-state variables to store for later training use.
    Keep these simple and explicit.
    """
    paired: bool
    rainbow: bool
    monotone: bool
    two_tone: bool
    flush_completed: bool
    straight_completed: bool
    connected: bool

    def __post_init__(self) -> None:
        # monotone / rainbow / two_tone are not mutually guaranteed by type,
        # but they should be logically consistent.
        suit_state_count = int(self.rainbow) + int(self.monotone) + int(self.two_tone)
        if suit_state_count > 1:
            raise ValueError(
                "BoardStateFlags rainbow / monotone / two_tone should not overlap."
            )


@dataclass(slots=True)
class DerivedPredictors:
    """
    Stored predictor variables used for future model training.
    These are derived from the raw spot + existing poker-core logic.
    """
    feature_version: str

    villain_type: str
    scenario_id: str
    street: Street
    node: DecisionNode
    open_action_type: OpenActionType | None

    villain_is_ip: bool

    pot_size: float
    effective_stack_size: float
    spr: float

    facing_size_raw: float
    facing_size_pct_pot: float
    facing_size_pct_stack: float

    hand_equity: float
    current_strength: float
    hand_subgroup: str

    previous_action_summary: str
    current_aggressor: str
    previous_street_villain_last_action: str
    hero_prev_street_last_action_type: str
    hero_prev_street_last_aggressive_size_pct_pot: float
    hero_prev_street_total_investment_pct_pot: float
    hero_prev_street_called_raise: bool
    previous_street_ended_aggressive: bool
    board_high_card_bucket: str
    board_state: BoardStateFlags

    # Villain-facing heuristic for how strong hero likely appears based on the
    # immediately previous street line. Higher = stronger / more polar-looking.
    opponent_perceived_strength: float = 0.0

    # Nonnegative interaction-style metric for how vulnerable a strong/high-equity
    # made hand is to losing equity on future streets. This is intentionally kept
    # simple and can be recomputed from raw spot state later if we refine the formula.
    # River spots should normally have 0.0 vulnerability.
    vulnerability_score: float = 0.0

    # Explicit pot/size context. pot_size is the pot before the latest
    # aggressive action villain is facing; these fields make the denominator
    # contract visible for analysis and future downstream exports.
    street_start_pot: float = 0.0
    facing_pot_before_action: float = 0.0
    facing_previous_bet_raw: float = 0.0
    facing_raise_multiple: float = 0.0

    def __post_init__(self) -> None:
        _assert_nonempty_string(self.feature_version, "DerivedPredictors.feature_version")
        _assert_nonempty_string(self.villain_type, "DerivedPredictors.villain_type")
        _assert_nonempty_string(self.scenario_id, "DerivedPredictors.scenario_id")
        _assert_nonempty_string(self.hand_subgroup, "DerivedPredictors.hand_subgroup")
        _assert_nonempty_string(
            self.previous_action_summary,
            "DerivedPredictors.previous_action_summary",
        )
        _assert_nonempty_string(
            self.current_aggressor,
            "DerivedPredictors.current_aggressor",
        )
        _assert_nonempty_string(
            self.previous_street_villain_last_action,
            "DerivedPredictors.previous_street_villain_last_action",
        )
        _assert_nonempty_string(
            self.hero_prev_street_last_action_type,
            "DerivedPredictors.hero_prev_street_last_action_type",
        )
        _assert_nonempty_string(
            self.board_high_card_bucket,
            "DerivedPredictors.board_high_card_bucket",
        )

        if self.current_aggressor not in VALID_CURRENT_AGGRESSORS:
            raise ValueError(
                "DerivedPredictors.current_aggressor must be one of 'NA', 'hero', 'villain', or 'none'."
            )
        if self.previous_street_villain_last_action not in VALID_PREVIOUS_STREET_VILLAIN_ACTIONS:
            raise ValueError(
                "DerivedPredictors.previous_street_villain_last_action must be one of 'NA', 'check', 'call', 'bet', or 'raise'."
            )
        if self.hero_prev_street_last_action_type not in VALID_PREVIOUS_HERO_ACTION_TYPES:
            raise ValueError(
                "DerivedPredictors.hero_prev_street_last_action_type must be one of 'NA', 'check', 'call_bet', 'call_raise', 'bet', or 'raise'."
            )
        if self.board_high_card_bucket not in VALID_BOARD_HIGH_CARD_BUCKETS:
            raise ValueError(
                "DerivedPredictors.board_high_card_bucket must be one of 'high' or 'low'."
            )

        if self.street not in VALID_STREETS:
            raise ValueError(f"Invalid street: {self.street}")
        if self.node not in VALID_NODES:
            raise ValueError(f"Invalid node: {self.node}")

        if self.node == "open_action":
            if self.open_action_type not in VALID_OPEN_ACTION_TYPES:
                raise ValueError(
                    "DerivedPredictors.open_action_type must be set for open_action."
                )
        else:
            if self.open_action_type is not None:
                raise ValueError(
                    "DerivedPredictors.open_action_type must be None unless node='open_action'."
                )

        _assert_positive_number(self.pot_size, "DerivedPredictors.pot_size")
        _assert_positive_number(
            self.effective_stack_size,
            "DerivedPredictors.effective_stack_size",
        )
        _assert_positive_number(self.spr, "DerivedPredictors.spr", allow_zero=True)
        _assert_positive_number(
            self.facing_size_raw,
            "DerivedPredictors.facing_size_raw",
            allow_zero=True,
        )
        _assert_positive_number(
            self.facing_size_pct_pot,
            "DerivedPredictors.facing_size_pct_pot",
            allow_zero=True,
        )
        _assert_positive_number(
            self.facing_size_pct_stack,
            "DerivedPredictors.facing_size_pct_stack",
            allow_zero=True,
        )
        _assert_positive_number(
            self.current_strength,
            "DerivedPredictors.current_strength",
            allow_zero=True,
        )
        _assert_positive_number(
            self.hero_prev_street_last_aggressive_size_pct_pot,
            "DerivedPredictors.hero_prev_street_last_aggressive_size_pct_pot",
            allow_zero=True,
        )
        _assert_positive_number(
            self.hero_prev_street_total_investment_pct_pot,
            "DerivedPredictors.hero_prev_street_total_investment_pct_pot",
            allow_zero=True,
        )
        if not isinstance(self.opponent_perceived_strength, (int, float)):
            raise ValueError(
                "DerivedPredictors.opponent_perceived_strength must be numeric."
            )
        _assert_positive_number(
            self.vulnerability_score,
            "DerivedPredictors.vulnerability_score",
            allow_zero=True,
        )
        _assert_positive_number(
            self.street_start_pot,
            "DerivedPredictors.street_start_pot",
            allow_zero=True,
        )
        _assert_positive_number(
            self.facing_pot_before_action,
            "DerivedPredictors.facing_pot_before_action",
            allow_zero=True,
        )
        _assert_positive_number(
            self.facing_previous_bet_raw,
            "DerivedPredictors.facing_previous_bet_raw",
            allow_zero=True,
        )
        _assert_positive_number(
            self.facing_raise_multiple,
            "DerivedPredictors.facing_raise_multiple",
            allow_zero=True,
        )

        if not (-2.5 <= float(self.opponent_perceived_strength) <= 2.5):
            raise ValueError(
                "DerivedPredictors.opponent_perceived_strength must be between -2.5 and 2.5."
            )

        if not (0.0 <= float(self.hand_equity) <= 1.0):
            raise ValueError("DerivedPredictors.hand_equity must be between 0.0 and 1.0.")


# ----------------------------
# User label
# ----------------------------


@dataclass(slots=True)
class ActionLabel:
    """
    Single recorded human label for a generated spot.

    V2 keeps the legacy top action + optional size, while also storing the
    full action distribution used to derive that top action.
    """
    label_id: str
    spot_id: str
    created_at: str

    action: ActionLabelCode
    size: float | None = None
    note: str | None = None
    action_distribution: dict[str, float] = field(default_factory=dict)
    labeling_mode: Literal["hard", "distribution"] = "hard"

    def __post_init__(self) -> None:
        _assert_nonempty_string(self.label_id, "ActionLabel.label_id")
        _assert_nonempty_string(self.spot_id, "ActionLabel.spot_id")
        _assert_nonempty_string(self.created_at, "ActionLabel.created_at")
        if self.action not in VALID_ACTION_CODES:
            raise ValueError(f"ActionLabel.action must be one of {sorted(VALID_ACTION_CODES)}")
        if self.labeling_mode not in {"hard", "distribution"}:
            raise ValueError("ActionLabel.labeling_mode must be 'hard' or 'distribution'.")
        if self.action in {"b", "r"}:
            if self.size is None:
                raise ValueError(f"ActionLabel.size is required when action is '{self.action}'.")
            _assert_positive_number(self.size, "ActionLabel.size")
        else:
            if self.size is not None:
                if self.labeling_mode != "distribution":
                    raise ValueError(f"ActionLabel.size must be None when action is '{self.action}'.")
                aggressive_branch_present = any(
                    float(self.action_distribution.get(action, 0.0)) > 0.0
                    for action in ("b", "r")
                )
                if not aggressive_branch_present:
                    raise ValueError(
                        "ActionLabel.size can only be stored for a passive top action "
                        "when a distribution-labeled aggressive branch is present."
                    )
                _assert_positive_number(self.size, "ActionLabel.size")
        if self.note is not None and not isinstance(self.note, str):
            raise ValueError("ActionLabel.note must be a string or None.")
        if not self.action_distribution:
            self.action_distribution = self._default_action_distribution()
        expected_keys = {"x", "b"} if self.action in {"x", "b"} else {"f", "c", "r"}
        actual_keys = set(self.action_distribution.keys())
        if actual_keys != expected_keys:
            raise ValueError(
                f"ActionLabel.action_distribution keys {sorted(actual_keys)} do not match expected {sorted(expected_keys)}."
            )
        total = 0.0
        for key, value in self.action_distribution.items():
            if key not in VALID_ACTION_CODES:
                raise ValueError(f"Invalid ActionLabel.action_distribution key: {key}")
            if not isinstance(value, (int, float)):
                raise ValueError("ActionLabel.action_distribution values must be numeric.")
            if float(value) < 0.0 or float(value) > 1.0:
                raise ValueError("ActionLabel.action_distribution values must be between 0.0 and 1.0.")
            total += float(value)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ActionLabel.action_distribution must sum to 1.0, got {total}.")
        max_prob = max(float(v) for v in self.action_distribution.values())
        if float(self.action_distribution.get(self.action, 0.0)) + 1e-9 < max_prob:
            raise ValueError("ActionLabel.action must be a max-probability action from action_distribution.")

    def _default_action_distribution(self) -> dict[str, float]:
        if self.action in {"x", "b"}:
            return {"x": 1.0 if self.action == "x" else 0.0, "b": 1.0 if self.action == "b" else 0.0}
        return {
            "f": 1.0 if self.action == "f" else 0.0,
            "c": 1.0 if self.action == "c" else 0.0,
            "r": 1.0 if self.action == "r" else 0.0,
        }


# ----------------------------
# Combined row
# ----------------------------

@dataclass(slots=True)
class LabeledExample:
    """
    Full training example object:
    raw spot + derived predictors + user label.
    """
    spot: GeneratedSpot
    predictors: DerivedPredictors
    label: ActionLabel

    def __post_init__(self) -> None:
        if self.spot.spot_id != self.label.spot_id:
            raise ValueError(
                f"LabeledExample mismatch: spot_id '{self.spot.spot_id}' != label.spot_id '{self.label.spot_id}'."
            )


# ----------------------------
# Constructors / helpers
# ----------------------------

def new_generated_spot(
    *,
    villain_type: str,
    scenario_id: str,
    scenario_name: str,
    hero_position: str,
    villain_position: str,
    villain_is_ip: bool,
    hero_is_aggressor_preflop: bool,
    street: Street,
    node: DecisionNode,
    open_action_type: OpenActionType | None,
    pot_size: float,
    effective_stack_size: float,
    board: list[str],
    villain_hand: list[str],
    prior_actions: list[PriorActionEvent],
    facing_action: FacingAction,
    legal_actions: list[ActionLabelCode],
) -> GeneratedSpot:
    return GeneratedSpot(
        spot_id=str(uuid4()),
        created_at=utc_now_iso(),
        villain_type=villain_type,
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        hero_position=hero_position,
        villain_position=villain_position,
        villain_is_ip=villain_is_ip,
        hero_is_aggressor_preflop=hero_is_aggressor_preflop,
        street=street,
        node=node,
        open_action_type=open_action_type,
        pot_size=float(pot_size),
        effective_stack_size=float(effective_stack_size),
        board=list(board),
        villain_hand=list(villain_hand),
        prior_actions=list(prior_actions),
        facing_action=facing_action,
        legal_actions=list(legal_actions),
    )



def _normalize_action_distribution(action_distribution: dict[str, float]) -> dict[str, float]:
    total = sum(float(value) for value in action_distribution.values())
    if total <= 0:
        raise ValueError("Action distribution total must be positive.")
    return {key: float(value) / total for key, value in action_distribution.items()}


def new_action_label(
    *,
    spot_id: str,
    action: ActionLabelCode,
    size: float | None = None,
    note: str | None = None,
    action_distribution: dict[str, float] | None = None,
    labeling_mode: Literal["hard", "distribution"] = "hard",
) -> ActionLabel:
    normalized = None if action_distribution is None else _normalize_action_distribution(action_distribution)
    return ActionLabel(
        label_id=str(uuid4()),
        spot_id=spot_id,
        created_at=utc_now_iso(),
        action=action,
        size=float(size) if size is not None else None,
        note=note,
        action_distribution={} if normalized is None else normalized,
        labeling_mode=labeling_mode,
    )


def new_action_label_from_distribution(
    *,
    spot_id: str,
    legal_actions: list[ActionLabelCode],
    action_distribution: dict[str, float],
    size: float | None = None,
    note: str | None = None,
) -> ActionLabel:
    normalized = _normalize_action_distribution(action_distribution)
    best_action = legal_actions[0]
    best_value = float(normalized.get(best_action, 0.0))
    for action in legal_actions[1:]:
        value = float(normalized.get(action, 0.0))
        if value > best_value:
            best_action = action
            best_value = value
    distribution_keys = ["x", "b"] if best_action in {"x", "b"} else ["f", "c", "r"]
    normalized = {action: float(normalized.get(action, 0.0)) for action in distribution_keys}
    return new_action_label(
        spot_id=spot_id,
        action=best_action,
        size=size,
        note=note,
        action_distribution=normalized,
        labeling_mode="distribution",
    )


def generated_spot_to_dict(spot: GeneratedSpot) -> dict[str, Any]:
    return dataclass_to_dict(spot)


def predictors_to_dict(predictors: DerivedPredictors) -> dict[str, Any]:
    return dataclass_to_dict(predictors)


def action_label_to_dict(label: ActionLabel) -> dict[str, Any]:
    return dataclass_to_dict(label)


def labeled_example_to_dict(example: LabeledExample) -> dict[str, Any]:
    return dataclass_to_dict(example)
