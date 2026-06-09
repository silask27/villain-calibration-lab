# File: lab/generator.py
# Purpose: Random coherent spot generation for the standalone villain calibration lab.
#
# This generator creates one villain decision spot at a time for supervised
# training-data collection.
#
# Locked node types:
# - open_action
# - facing_bet
# - facing_raise
#
# Locked response sets:
# - open_action  -> x / b
# - facing_bet   -> f / c / r
# - facing_raise -> f / c / r
#
# Important design notes:
# - this file does NOT use the old villain weighted-random engine for the
#   actual decision label
# - it only generates realistic training spots and their legal response set
# - full raw state is stored so new features can be derived later
# - villain hand is always sampled from the scenario's villain range
# - board is always card-legal against villain's hand
#
# This version improves realism by:
# 1) making previous-street lines villain-aware + hand-aware
# 2) forcing the first actor to check on previous streets when they are NOT the
#    current aggressor entering that street
# 3) fixing open_action_type so it respects position:
#      - villain IP  -> checked_to
#      - villain OOP -> first_to_act
#
# The goal is not a perfect game tree. The goal is much more plausible prior
# lines than fully random templates.

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable, Literal, TypeVar

from api.app.data.catalog import get_scenario, list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from api.app.engine.cards import available_deck, normalize_cards
from api.app.engine.range_format import expand_range_tokens
from api.app.engine import bucketizer as bz
from api.app.models.enums import Player
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.model_inference import (
    ensure_required_action_artifacts_exist,
    extract_action_probabilities,
    predict_for_spot,
)
from lab.pot_utils import scenario_starting_pot, sum_action_amounts
from lab.schemas import (
    ActionLabelCode,
    DecisionNode,
    FacingAction,
    GeneratedSpot,
    OpenActionType,
    PriorActionEvent,
    Street,
    new_generated_spot,
)


ScenarioFamily = Literal["srp", "3bet", "4bet", "limp_iso", "other"]
HandFamily = Literal["air", "draw", "sdv", "value", "nutted"]
Aggressor = Literal["hero", "villain"]
T = TypeVar("T")


@dataclass(frozen=True)
class GeneratorConfig:
    """
    Lightweight generator settings.

    All weights are intentionally simple for now.
    """
    street_weights: dict[str, float] | None = None
    node_weights: dict[str, float] | None = None

    def resolved_street_weights(self) -> dict[str, float]:
        return self.street_weights or {
            "flop": 1.0,
            "turn": 1.0,
            "river": 1.0,
        }

    def resolved_node_weights(self) -> dict[str, float]:
        return self.node_weights or {
            "open_action": 1.0,
            "facing_bet": 1.25,
            "facing_raise": 0.90,
        }


class CalibrationSpotGenerator:
    """
    Main spot generator for the calibration lab.

    Public entry point:
        generate_spot(...)
    """

    def __init__(
        self,
        seed: int | None = None,
        config: GeneratorConfig | None = None,
        *,
        use_model_plausibility: bool = True,
    ) -> None:
        self.rng = random.Random(seed)
        self.config = config or GeneratorConfig()
        self.use_model_plausibility = bool(use_model_plausibility)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def generate_spot(
        self,
        *,
        villain_type: str | None = None,
        scenario_id: str | None = None,
        street: Street | None = None,
        node: DecisionNode | None = None,
        villain_hand: Iterable[str] | None = None,
        board: Iterable[str] | None = None,
    ) -> GeneratedSpot:
        """
        Generate a single random coherent villain-decision spot.

        Optional filters:
        - villain_type: display name like "Dave", "Tom", etc.
        - scenario_id: exact scenario id from the catalog
        - street: flop / turn / river
        - node: open_action / facing_bet / facing_raise
        - villain_hand: optional exact two-card override for targeted curricula
        - board: optional exact board override matching selected street length
        """
        scenario = self._sample_scenario(scenario_id)
        villain_display_name = self._sample_villain_display_name(villain_type)
        street = street or self._weighted_choice(
            list(self.config.resolved_street_weights().keys()),
            list(self.config.resolved_street_weights().values()),
        )
        node = node or self._weighted_choice(
            list(self.config.resolved_node_weights().keys()),
            list(self.config.resolved_node_weights().values()),
        )

        villain_is_ip = not bool(scenario.hero_is_ip)
        hero_is_aggressor_preflop = str(scenario.preflop_aggressor) == str(Player.HERO)

        if villain_hand is None:
            villain_hand_tuple = self._sample_villain_hand(scenario.villain_range_tokens)
        else:
            villain_hand_cards = normalize_cards(list(villain_hand))
            if len(villain_hand_cards) != 2 or villain_hand_cards[0] == villain_hand_cards[1]:
                raise ValueError("villain_hand override must contain two distinct cards.")
            villain_hand_tuple = (villain_hand_cards[0], villain_hand_cards[1])

        if board is None:
            board_cards = self._sample_board(street=street, excluded_cards=villain_hand_tuple)
        else:
            board_cards = normalize_cards(list(board))
            expected_board_len = {"flop": 3, "turn": 4, "river": 5}[street]
            if len(board_cards) != expected_board_len:
                raise ValueError(
                    f"board override for street={street!r} must contain {expected_board_len} cards."
                )
            if len(set(board_cards)) != len(board_cards):
                raise ValueError("board override contains duplicate cards.")
            if set(board_cards) & set(villain_hand_tuple):
                raise ValueError("board override overlaps villain_hand override.")

        villain_hand = villain_hand_tuple
        board = board_cards

        starting_pot_size = scenario_starting_pot(scenario.id)
        prior_actions, current_street_start_pot = self._sample_prior_actions_for_spot(
            scenario=scenario,
            street=street,
            villain_is_ip=villain_is_ip,
            starting_pot_size=starting_pot_size,
            node=node,
            villain_hand=villain_hand,
            full_board=board,
            villain_type=villain_display_name,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
        )

        open_action_type: OpenActionType | None
        facing_action: FacingAction
        legal_actions: list[ActionLabelCode]
        current_prefix: list[PriorActionEvent]

        if node == "open_action":
            open_action_type = self._sample_open_action_type(villain_is_ip=villain_is_ip)
            current_prefix = self._build_current_street_prefix_for_open_action(
                street=street,
                open_action_type=open_action_type,
            )
            facing_action = FacingAction(kind="none", amount=None)
            legal_actions = ["x", "b"]

        elif node == "facing_bet":
            open_action_type = None
            current_prefix, bet_amount = self._build_current_street_prefix_for_facing_bet(
                scenario=scenario,
                street=street,
                villain_is_ip=villain_is_ip,
                street_start_pot=current_street_start_pot,
                villain_hand=villain_hand,
                board_prefix=board,
                villain_type=villain_display_name,
                hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                prior_actions_before_street=prior_actions,
            )
            facing_action = FacingAction(kind="bet", amount=bet_amount)
            legal_actions = ["f", "c", "r"]

        elif node == "facing_raise":
            open_action_type = None
            current_prefix, raise_to_amount = self._build_current_street_prefix_for_facing_raise(
                scenario=scenario,
                street=street,
                villain_is_ip=villain_is_ip,
                street_start_pot=current_street_start_pot,
                villain_hand=villain_hand,
                board_prefix=board,
                villain_type=villain_display_name,
                hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                prior_actions_before_street=prior_actions,
            )
            facing_action = FacingAction(kind="raise", amount=raise_to_amount)
            legal_actions = ["f", "c", "r"]

        else:
            raise ValueError(f"Unsupported node: {node}")

        prior_actions.extend(current_prefix)

        pot_size = self._derive_decision_pot_size(
            street_start_pot=current_street_start_pot,
            current_street_prefix=current_prefix,
            node=node,
        )

        villain_previous_amounts = self._sum_action_amounts(prior_actions, actor="villain")
        sampled_current_effective_stack = self._sample_effective_stack_size(
            scenario=scenario,
            street=street,
            pot_size=pot_size,
        )
        minimum_required_current_stack = self._minimum_required_current_stack(
            node=node,
            current_street_prefix=current_prefix,
            facing_action=facing_action,
        )
        current_effective_stack_target = max(
            sampled_current_effective_stack,
            minimum_required_current_stack,
        )
        starting_effective_stack_size = round(
            current_effective_stack_target + villain_previous_amounts,
            1,
        )
        effective_stack_size = self._derive_current_effective_stack_size(
            starting_effective_stack_size=starting_effective_stack_size,
            prior_actions=prior_actions,
        )

        return new_generated_spot(
            villain_type=villain_display_name,
            scenario_id=scenario.id,
            scenario_name=scenario.display_name,
            hero_position=self._enum_to_str(scenario.hero_position),
            villain_position=self._enum_to_str(scenario.villain_position),
            villain_is_ip=villain_is_ip,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            street=street,
            node=node,
            open_action_type=open_action_type,
            pot_size=pot_size,
            effective_stack_size=effective_stack_size,
            board=board,
            villain_hand=list(villain_hand),
            prior_actions=prior_actions,
            facing_action=facing_action,
            legal_actions=legal_actions,
        )

    # -------------------------------------------------------------------------
    # Core sampling helpers
    # -------------------------------------------------------------------------

    def _sample_scenario(self, scenario_id: str | None):
        if scenario_id is not None:
            return get_scenario(scenario_id)
        scenarios = list_scenarios()
        return self.rng.choice(scenarios)

    def _sample_villain_display_name(self, villain_type: str | None) -> str:
        if villain_type is not None:
            return villain_type

        profiles = list_villain_profiles()
        display_names = [profile.meta.display_name for profile in profiles]
        return self.rng.choice(display_names)

    def _sample_villain_hand(self, villain_range_tokens: Iterable[str]) -> tuple[str, str]:
        exact_labels = sorted(expand_range_tokens(villain_range_tokens))
        if not exact_labels:
            raise ValueError("Scenario villain range expanded to zero exact labels.")

        combos: list[tuple[str, str]] = []
        for label in exact_labels:
            combos.extend(bz.expand_exact_label_to_combos(label))

        if not combos:
            raise ValueError("Scenario villain range produced zero two-card combos.")

        combo = self.rng.choice(combos)
        return combo[0], combo[1]

    def _sample_board(
        self,
        *,
        street: Street,
        excluded_cards: Iterable[str],
    ) -> list[str]:
        board_len = {"flop": 3, "turn": 4, "river": 5}[street]
        deck = available_deck(list(excluded_cards))
        return self.rng.sample(deck, board_len)

    # -------------------------------------------------------------------------
    # Pot / stack helpers
    # -------------------------------------------------------------------------

    def _derive_current_pot_size(
        self,
        *,
        starting_pot_size: float,
        prior_actions: list[PriorActionEvent],
    ) -> float:
        return round(
            max(1.0, starting_pot_size + self._sum_action_amounts(prior_actions)),
            1,
        )

    def _derive_decision_pot_size(
        self,
        *,
        street_start_pot: float,
        current_street_prefix: list[PriorActionEvent],
        node: DecisionNode,
    ) -> float:
        if node == "open_action":
            return round(max(1.0, street_start_pot + self._sum_action_amounts(current_street_prefix)), 1)

        target_action = "bet" if node == "facing_bet" else "raise"
        target_idx: int | None = None
        for idx, event in enumerate(current_street_prefix):
            if event.actor == "hero" and event.action == target_action:
                target_idx = idx

        if target_idx is None:
            return round(max(1.0, street_start_pot + self._sum_action_amounts(current_street_prefix)), 1)

        return round(max(1.0, street_start_pot + self._sum_action_amounts(current_street_prefix[:target_idx])), 1)

    def _derive_current_effective_stack_size(
        self,
        *,
        starting_effective_stack_size: float,
        prior_actions: list[PriorActionEvent],
    ) -> float:
        villain_previous_amounts = self._sum_action_amounts(prior_actions, actor="villain")
        return round(max(1.0, starting_effective_stack_size - villain_previous_amounts), 1)

    def _advance_pot_size(
        self,
        *,
        street_start_pot: float,
        street_events: list[PriorActionEvent],
    ) -> float:
        return round(
            max(1.0, street_start_pot + self._sum_action_amounts(street_events)),
            1,
        )

    def _sample_effective_stack_size(self, *, scenario, street: Street, pot_size: float) -> float:
        family = self._infer_scenario_family(scenario.id)

        spr_ranges: dict[ScenarioFamily, dict[str, tuple[float, float]]] = {
            "srp": {
                "flop": (4.5, 26.0),
                "turn": (2.0, 16.0),
                "river": (0.5, 10.0),
            },
            "limp_iso": {
                "flop": (4.0, 22.0),
                "turn": (1.8, 14.0),
                "river": (0.5, 9.0),
            },
            "3bet": {
                "flop": (2.2, 12.0),
                "turn": (1.0, 8.0),
                "river": (0.3, 6.0),
            },
            "4bet": {
                "flop": (1.0, 7.0),
                "turn": (0.7, 4.8),
                "river": (0.2, 3.8),
            },
            "other": {
                "flop": (2.5, 14.0),
                "turn": (1.2, 8.0),
                "river": (0.3, 6.0),
            },
        }

        spr_lo, spr_hi = spr_ranges[family][street]
        spr = self.rng.uniform(spr_lo, spr_hi)
        return round(max(1.0, pot_size * spr), 1)

    # -------------------------------------------------------------------------
    # Prior-line generation
    # -------------------------------------------------------------------------

    def _sample_prior_actions_for_spot(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        starting_pot_size: float,
        node: DecisionNode,
        villain_hand: tuple[str, str],
        full_board: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
    ) -> tuple[list[PriorActionEvent], float]:
        """
        Build prior actions from earlier streets only and return the current
        street's starting pot.

        Pot progression is now derived from the actual stored action amounts so
        the displayed current pot matches the generated prior line.
        """
        del node  # reserved for future use

        out: list[PriorActionEvent] = []
        current_street_start_pot = starting_pot_size

        # Aggressor entering flop comes from preflop.
        aggressor: Aggressor = "hero" if hero_is_aggressor_preflop else "villain"

        if street == "flop":
            return out, current_street_start_pot

        flop_board = full_board[:3]
        flop_line = self._sample_completed_street_line(
            street="flop",
            scenario=scenario,
            villain_is_ip=villain_is_ip,
            reference_pot=current_street_start_pot,
            villain_hand=villain_hand,
            board_prefix=flop_board,
            villain_type=villain_type,
            aggressor_entering_street=aggressor,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            prior_actions_before_street=[],
        )
        out.extend(flop_line)
        current_street_start_pot = self._advance_pot_size(
            street_start_pot=current_street_start_pot,
            street_events=flop_line,
        )
        aggressor = self._next_street_aggressor(
            street_events=flop_line,
            prior_aggressor=aggressor,
        )

        if street == "river":
            turn_board = full_board[:4]
            turn_line = self._sample_completed_street_line(
                street="turn",
                scenario=scenario,
                villain_is_ip=villain_is_ip,
                reference_pot=current_street_start_pot,
                villain_hand=villain_hand,
                board_prefix=turn_board,
                villain_type=villain_type,
                aggressor_entering_street=aggressor,
                hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                prior_actions_before_street=list(out),
            )
            out.extend(turn_line)
            current_street_start_pot = self._advance_pot_size(
                street_start_pot=current_street_start_pot,
                street_events=turn_line,
            )

        return out, current_street_start_pot

    def _sample_completed_street_line(
        self,
        *,
        street: Street,
        scenario,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        aggressor_entering_street: Aggressor,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
    ) -> list[PriorActionEvent]:
        """
        Sample one completed previous-street line that keeps the hand alive.

        The template weights are driven by:
        - villain style
        - hand family on that street
        - forced-check rule when first actor is not the entering aggressor
        """
        hand_family = self._derive_hand_family(
            villain_hand=villain_hand,
            board=board_prefix,
            scenario=scenario,
            villain_type=villain_type,
        )
        style = self._villain_style(villain_type)

        if villain_is_ip:
            template_weights = self._ip_template_weights(
                hand_family=hand_family,
                aggression=style["aggression"],
                stickiness=style["stickiness"],
            )
        else:
            template_weights = self._oop_template_weights(
                hand_family=hand_family,
                aggression=style["aggression"],
                stickiness=style["stickiness"],
            )

        template_weights = self._apply_forced_check_filter(
            template_weights=template_weights,
            villain_is_ip=villain_is_ip,
            aggressor_entering_street=aggressor_entering_street,
        )

        return self._choose_plausible_previous_street_line(
            template_weights=template_weights,
            street=street,
            scenario=scenario,
            villain_is_ip=villain_is_ip,
            reference_pot=reference_pot,
            villain_hand=villain_hand,
            board_prefix=board_prefix,
            villain_type=villain_type,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            prior_actions_before_street=prior_actions_before_street,
        )

    def _choose_plausible_previous_street_line(
        self,
        *,
        template_weights: dict[str, float],
        street: Street,
        scenario,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
    ) -> list[PriorActionEvent]:
        """
        Choose a previous-street line using both the old template prior and
        a model-based plausibility score for the villain actions inside it.

        Updated behavior:
        - sample multiple materializations per template
        - use the model realism score much more strongly
        - only choose from the top few candidates so obviously weird lines
        do not survive just because of template prior
        """
        if not self.use_model_plausibility:
            template = self._weighted_choice(
                list(template_weights.keys()),
                list(template_weights.values()),
            )
            return self._materialize_template(
                template=template,
                street=street,
                reference_pot=reference_pot,
            )

        try:
            ensure_required_action_artifacts_exist()
        except FileNotFoundError:
            template = self._weighted_choice(
                list(template_weights.keys()),
                list(template_weights.values()),
            )
            return self._materialize_template(
                template=template,
                street=street,
                reference_pot=reference_pot,
            )

        candidate_lines: list[list[PriorActionEvent]] = []
        candidate_weights: list[float] = []

        variants_per_template = 4

        for template, base_weight in template_weights.items():
            base_prior = max(1e-6, float(base_weight))

            for _ in range(variants_per_template):
                materialized = self._materialize_template(
                    template=template,
                    street=street,
                    reference_pot=reference_pot,
                )
                realism = self._score_materialized_previous_street_line(
                    scenario=scenario,
                    street=street,
                    villain_is_ip=villain_is_ip,
                    reference_pot=reference_pot,
                    villain_hand=villain_hand,
                    board_prefix=board_prefix,
                    villain_type=villain_type,
                    hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                    prior_actions_before_street=prior_actions_before_street,
                    materialized_events=materialized,
                )

                # Make realism matter much more than before, while still preserving
                # some influence from the template prior.
                combined = max(
                    1e-9,
                    (base_prior ** 0.35) * (max(0.02, float(realism)) ** 2.75),
                )

                candidate_lines.append(materialized)
                candidate_weights.append(combined)

        if not candidate_lines:
            template = self._weighted_choice(
                list(template_weights.keys()),
                list(template_weights.values()),
            )
            return self._materialize_template(
                template=template,
                street=street,
                reference_pot=reference_pot,
            )

        ranked = sorted(
            zip(candidate_lines, candidate_weights),
            key=lambda x: x[1],
            reverse=True,
        )

        top_k = min(4, len(ranked))
        shortlisted = ranked[:top_k]

        return self._weighted_choice(
            [line for line, _ in shortlisted],
            [weight for _, weight in shortlisted],
        )

    def _score_materialized_previous_street_line(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
        materialized_events: list[PriorActionEvent],
    ) -> float:
        current_street_prefix: list[PriorActionEvent] = []
        action_scores: list[float] = []

        for event in materialized_events:
            if event.actor == "villain":
                temp_spot = self._build_temp_spot_for_villain_decision(
                    scenario=scenario,
                    street=street,
                    villain_is_ip=villain_is_ip,
                    reference_pot=reference_pot,
                    villain_hand=villain_hand,
                    board_prefix=board_prefix,
                    villain_type=villain_type,
                    hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                    prior_actions_before_street=prior_actions_before_street,
                    current_street_prefix=current_street_prefix,
                )
                if temp_spot is not None:
                    predictors = derive_predictors(temp_spot)
                    flat_predictors = flatten_predictors_for_model(predictors)
                    model_result = predict_for_spot(temp_spot, flat_predictors)
                    action_probs = extract_action_probabilities(temp_spot, model_result)
                    action_code = self._villain_event_to_action_code(temp_spot=temp_spot, event=event)
                    action_prob = max(0.02, float(action_probs.get(action_code, 0.0)))
                    size_score = self._model_size_match_score(
                        temp_spot=temp_spot,
                        event=event,
                        model_result=model_result,
                    )
                    action_scores.append(action_prob * size_score)

            current_street_prefix.append(event)

        if not action_scores:
            return 1.0

        product = 1.0
        for score in action_scores:
            product *= max(0.02, float(score))
        return float(product ** (1.0 / len(action_scores)))

    def _build_temp_spot_for_villain_decision(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
        current_street_prefix: list[PriorActionEvent],
    ) -> GeneratedSpot | None:
        node: DecisionNode
        open_action_type: OpenActionType | None
        facing_action: FacingAction
        legal_actions: list[ActionLabelCode]

        hero_aggressive_events = [
            event
            for event in current_street_prefix
            if event.actor == "hero" and event.action in {"bet", "raise"}
        ]

        if not hero_aggressive_events:
            node = "open_action"
            open_action_type = "checked_to" if villain_is_ip else "first_to_act"
            facing_action = FacingAction(kind="none", amount=None)
            legal_actions = ["x", "b"]
        else:
            last_hero_aggressive = hero_aggressive_events[-1]
            if last_hero_aggressive.action == "bet":
                node = "facing_bet"
                facing_action = FacingAction(kind="bet", amount=float(last_hero_aggressive.amount or 0.0))
            else:
                node = "facing_raise"
                facing_action = FacingAction(kind="raise", amount=float(last_hero_aggressive.amount or 0.0))
            open_action_type = None
            legal_actions = ["f", "c", "r"]

        pot_size = self._derive_decision_pot_size(
            street_start_pot=reference_pot,
            current_street_prefix=current_street_prefix,
            node=node,
        )
        effective_stack_size = self._approx_effective_stack_size_for_scoring(
            scenario=scenario,
            street=street,
            pot_size=pot_size,
        )

        return new_generated_spot(
            villain_type=villain_type,
            scenario_id=scenario.id,
            scenario_name=scenario.display_name,
            hero_position=self._enum_to_str(scenario.hero_position),
            villain_position=self._enum_to_str(scenario.villain_position),
            villain_is_ip=villain_is_ip,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            street=street,
            node=node,
            open_action_type=open_action_type,
            pot_size=pot_size,
            effective_stack_size=effective_stack_size,
            board=list(board_prefix),
            villain_hand=list(villain_hand),
            prior_actions=list(prior_actions_before_street) + list(current_street_prefix),
            facing_action=facing_action,
            legal_actions=legal_actions,
        )

    def _approx_effective_stack_size_for_scoring(self, *, scenario, street: Street, pot_size: float) -> float:
        family = self._infer_scenario_family(scenario.id)
        spr_ranges: dict[ScenarioFamily, dict[str, tuple[float, float]]] = {
            "srp": {"flop": (4.5, 26.0), "turn": (2.0, 16.0), "river": (0.5, 10.0)},
            "limp_iso": {"flop": (4.0, 22.0), "turn": (1.8, 14.0), "river": (0.5, 9.0)},
            "3bet": {"flop": (2.2, 12.0), "turn": (1.0, 8.0), "river": (0.3, 6.0)},
            "4bet": {"flop": (1.0, 7.0), "turn": (0.7, 4.8), "river": (0.2, 3.8)},
            "other": {"flop": (2.5, 14.0), "turn": (1.2, 8.0), "river": (0.3, 6.0)},
        }
        spr_lo, spr_hi = spr_ranges[family][street]
        spr_mid = (spr_lo + spr_hi) / 2.0
        return round(max(1.0, pot_size * spr_mid), 1)

    def _villain_event_to_action_code(self, *, temp_spot: GeneratedSpot, event: PriorActionEvent) -> ActionLabelCode:
        if temp_spot.node == "open_action":
            return "x" if event.action == "check" else "b"
        if event.action == "call":
            return "c"
        if event.action == "raise":
            return "r"
        return "f"

    def _model_size_match_score(
        self,
        *,
        temp_spot: GeneratedSpot,
        event: PriorActionEvent,
        model_result: dict[str, object],
    ) -> float:
        if event.amount is None:
            return 1.0

        predicted_raw: float | None = None
        if temp_spot.node == "open_action" and event.action == "bet":
            value = model_result.get("pred_open_bet_size_raw")
            predicted_raw = float(value) if value is not None else None
        elif temp_spot.node == "facing_bet" and event.action == "raise":
            value = model_result.get("pred_raise_to_raw")
            predicted_raw = float(value) if value is not None else None

        if predicted_raw is None or predicted_raw <= 0:
            return 1.0

        observed = max(0.1, float(event.amount))
        ratio = max(observed, predicted_raw) / max(min(observed, predicted_raw), 0.1)
        return max(0.35, min(1.0, 1.20 / ratio))
    
    def _score_current_prefix_candidate(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
        current_prefix: list[PriorActionEvent],
        node: DecisionNode,
        open_action_type: OpenActionType | None,
        facing_action: FacingAction,
        legal_actions: list[ActionLabelCode],
    ) -> float:
        current_street_prefix: list[PriorActionEvent] = []
        action_scores: list[float] = []

        for event in current_prefix:
            if event.actor == "villain":
                temp_spot = self._build_temp_spot_for_villain_decision(
                    scenario=scenario,
                    street=street,
                    villain_is_ip=villain_is_ip,
                    reference_pot=reference_pot,
                    villain_hand=villain_hand,
                    board_prefix=board_prefix,
                    villain_type=villain_type,
                    hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                    prior_actions_before_street=prior_actions_before_street,
                    current_street_prefix=current_street_prefix,
                )
                if temp_spot is not None:
                    predictors = derive_predictors(temp_spot)
                    flat_predictors = flatten_predictors_for_model(predictors)
                    model_result = predict_for_spot(temp_spot, flat_predictors)
                    action_probs = extract_action_probabilities(temp_spot, model_result)
                    action_code = self._villain_event_to_action_code(temp_spot=temp_spot, event=event)
                    action_prob = max(0.02, float(action_probs.get(action_code, 0.0)))
                    size_score = self._model_size_match_score(
                        temp_spot=temp_spot,
                        event=event,
                        model_result=model_result,
                    )
                    action_scores.append(action_prob * size_score)

            current_street_prefix.append(event)

        final_spot = self._build_temp_final_spot_for_prefix(
            scenario=scenario,
            street=street,
            villain_is_ip=villain_is_ip,
            reference_pot=reference_pot,
            villain_hand=villain_hand,
            board_prefix=board_prefix,
            villain_type=villain_type,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            prior_actions_before_street=prior_actions_before_street,
            current_street_prefix=current_prefix,
            node=node,
            open_action_type=open_action_type,
            facing_action=facing_action,
            legal_actions=legal_actions,
        )

        predictors = derive_predictors(final_spot)
        flat_predictors = flatten_predictors_for_model(predictors)
        model_result = predict_for_spot(final_spot, flat_predictors)
        action_probs = extract_action_probabilities(final_spot, model_result)
        final_confidence = max(0.02, max(float(v) for v in action_probs.values()))
        action_scores.append(final_confidence)

        product = 1.0
        for score in action_scores:
            product *= max(0.02, float(score))
        return float(product ** (1.0 / len(action_scores)))


    def _build_temp_final_spot_for_prefix(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        reference_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
        current_street_prefix: list[PriorActionEvent],
        node: DecisionNode,
        open_action_type: OpenActionType | None,
        facing_action: FacingAction,
        legal_actions: list[ActionLabelCode],
    ) -> GeneratedSpot:
        pot_size = self._derive_decision_pot_size(
            street_start_pot=reference_pot,
            current_street_prefix=current_street_prefix,
            node=node,
        )
        effective_stack_size = self._approx_effective_stack_size_for_scoring(
            scenario=scenario,
            street=street,
            pot_size=pot_size,
        )

        return new_generated_spot(
            villain_type=villain_type,
            scenario_id=scenario.id,
            scenario_name=scenario.display_name,
            hero_position=self._enum_to_str(scenario.hero_position),
            villain_position=self._enum_to_str(scenario.villain_position),
            villain_is_ip=villain_is_ip,
            hero_is_aggressor_preflop=hero_is_aggressor_preflop,
            street=street,
            node=node,
            open_action_type=open_action_type,
            pot_size=pot_size,
            effective_stack_size=effective_stack_size,
            board=list(board_prefix),
            villain_hand=list(villain_hand),
            prior_actions=list(prior_actions_before_street) + list(current_street_prefix),
            facing_action=facing_action,
            legal_actions=legal_actions,
        )

    def _apply_forced_check_filter(
        self,
        *,
        template_weights: dict[str, float],
        villain_is_ip: bool,
        aggressor_entering_street: Aggressor,
    ) -> dict[str, float]:
        """
        If the first actor on a previous street is NOT the entering aggressor,
        force their first action to be a check.

        Heads-up first actor:
        - villain IP  -> hero acts first
        - villain OOP -> villain acts first
        """
        first_actor: Aggressor = "hero" if villain_is_ip else "villain"

        if first_actor == aggressor_entering_street:
            return template_weights

        forced_prefix = "hero_check_" if first_actor == "hero" else "villain_check_"
        filtered = {
            template: weight
            for template, weight in template_weights.items()
            if template.startswith(forced_prefix)
        }

        if filtered:
            return filtered

        return template_weights

    def _next_street_aggressor(
        self,
        *,
        street_events: list[PriorActionEvent],
        prior_aggressor: Aggressor,
    ) -> Aggressor:
        """
        Carry forward the current aggressor to the next street.

        Rule:
        - if anyone bet/raised on the street, the last aggressive actor becomes
          the next street's aggressor
        - if no one was aggressive, keep the prior aggressor
        """
        last_aggressive_actor: Aggressor | None = None
        for event in street_events:
            if event.action in {"bet", "raise"}:
                last_aggressive_actor = event.actor

        return last_aggressive_actor or prior_aggressor

    def _villain_style(self, villain_type: str) -> dict[str, float]:
        """
        Lightweight style map to make prior lines feel more like the villain.

        aggression:
          higher -> more betting / raising lines
        stickiness:
          higher -> more call-heavy lines that keep the hand alive
        """
        style_map: dict[str, dict[str, float]] = {
            "Mike": {"aggression": 0.10, "stickiness": 0.25},
            "Tom": {"aggression": 0.18, "stickiness": 0.95},
            "Dave": {"aggression": 0.14, "stickiness": 0.78},
            "Alex": {"aggression": 0.32, "stickiness": 0.45},
            "Blake": {"aggression": 0.45, "stickiness": 0.58},
            "Erik": {"aggression": 0.55, "stickiness": 0.50},
            "Steve": {"aggression": 0.75, "stickiness": 0.68},
        }
        return style_map.get(villain_type, {"aggression": 0.35, "stickiness": 0.50})

    def _derive_hand_family(
        self,
        *,
        villain_hand: tuple[str, str],
        board: list[str],
        scenario,
        villain_type: str,
    ) -> HandFamily:
        """
        Broad hand-family classifier for previous-line generation.

        Uses bucketizer.py v7 bucket + subgroup logic so prior-line generation
        stays aligned with the current training target logic.
        """
        board_norm = normalize_cards(board)
        hole_norm = normalize_cards(list(villain_hand))
        hole = tuple(sorted((hole_norm[0], hole_norm[1])))

        hero_mix = bz.selected_hero_range_mix(
            villain_profile_id=villain_type,
            scenario_hero_range_tokens=getattr(scenario, "hero_range_tokens", None),
        )
        if len(board_norm) == 5:
            equity = bz.equity_vs_hybrid_hero_range_river_exact(hole, board_norm, hero_mix)
        else:
            equity = bz.equity_vs_hybrid_hero_range_mc(
                villain_hole=hole,
                board=board_norm,
                hero_mix=hero_mix,
                iters=bz.resolve_iters(board_norm, None),
                equity_base_seed=self.rng.randrange(1, 2**31 - 1),
                purpose="generator_hand_family",
            )
        current_strength = bz.current_score_vs_hybrid_hero_range_exact(hole, board_norm, hero_mix)
        subgroup = bz.subgroup_of(hole, board_norm)
        subgroup_lower = subgroup.lower()
        pair_component_current_strength = (
            bz.pair_component_current_score_vs_hybrid_hero_range_rank_exact(hole, board_norm, hero_mix)
            if bz.is_pair_draw_subgroup(subgroup)
            else None
        )
        bucket, subgroup = bz.bucket_combo(
            hole,
            board_norm,
            float(equity),
            current_score_vs_hero=float(current_strength),
            pair_component_current_score_vs_hero=pair_component_current_strength,
            thresholds=bz.equity_thresholds_for_board(board_norm, hero_mix),
        )

        if bucket == "Nutted Value":
            return "nutted"

        if bucket == "Draw":
            return "draw"

        if bucket == "Value":
            return "value"

        if bucket == "SDV":
            return "sdv"
        return "air"

    def _ip_template_weights(
        self,
        *,
        hand_family: HandFamily,
        aggression: float,
        stickiness: float,
    ) -> dict[str, float]:
        if hand_family == "air":
            return {
                "hero_check_villain_check": 8.5 - 4.0 * aggression,
                "hero_bet_villain_call": 1.2 + 3.6 * stickiness,
                "hero_check_villain_bet_hero_call": 0.4 + 2.8 * aggression,
                "hero_bet_villain_raise_hero_call": 0.03 + 0.45 * aggression,
                "hero_check_villain_bet_hero_raise_villain_call": 0.03 + 0.30 * aggression,
            }

        if hand_family == "draw":
            return {
                "hero_check_villain_check": 0.7,
                "hero_bet_villain_call": 4.8 + 3.4 * stickiness,
                "hero_check_villain_bet_hero_call": 1.8 + 3.0 * aggression,
                "hero_bet_villain_raise_hero_call": 0.6 + 2.2 * aggression,
                "hero_check_villain_bet_hero_raise_villain_call": 0.35 + 1.6 * aggression,
            }

        if hand_family == "sdv":
            return {
                "hero_check_villain_check": 2.8 + (1.0 - aggression),
                "hero_bet_villain_call": 5.4 + 3.8 * stickiness,
                "hero_check_villain_bet_hero_call": 0.6 + 1.6 * aggression,
                "hero_bet_villain_raise_hero_call": 0.06 + 0.45 * aggression,
                "hero_check_villain_bet_hero_raise_villain_call": 0.04 + 0.25 * aggression,
            }

        if hand_family == "value":
            return {
                "hero_check_villain_check": 0.3,
                "hero_bet_villain_call": 3.6 + 2.6 * stickiness,
                "hero_check_villain_bet_hero_call": 4.2 + 2.8 * aggression,
                "hero_bet_villain_raise_hero_call": 1.5 + 2.5 * aggression,
                "hero_check_villain_bet_hero_raise_villain_call": 0.6 + 1.5 * aggression,
            }

        return {
            "hero_check_villain_check": 0.04,
            "hero_bet_villain_call": 1.4 + 1.0 * stickiness,
            "hero_check_villain_bet_hero_call": 4.2 + 2.0 * aggression,
            "hero_bet_villain_raise_hero_call": 3.0 + 3.0 * aggression,
            "hero_check_villain_bet_hero_raise_villain_call": 1.2 + 2.0 * aggression,
        }

    def _oop_template_weights(
        self,
        *,
        hand_family: HandFamily,
        aggression: float,
        stickiness: float,
    ) -> dict[str, float]:
        if hand_family == "air":
            return {
                "villain_check_hero_check": 8.5 - 4.0 * aggression,
                "villain_check_hero_bet_villain_call": 1.2 + 3.6 * stickiness,
                "villain_bet_hero_call": 0.4 + 2.5 * aggression,
                "villain_bet_hero_raise_villain_call": 0.03 + 0.25 * aggression,
                "villain_check_hero_bet_villain_raise_hero_call": 0.03 + 0.45 * aggression,
            }

        if hand_family == "draw":
            return {
                "villain_check_hero_check": 0.7,
                "villain_check_hero_bet_villain_call": 5.0 + 3.2 * stickiness,
                "villain_bet_hero_call": 1.5 + 2.8 * aggression,
                "villain_bet_hero_raise_villain_call": 0.4 + 1.2 * stickiness,
                "villain_check_hero_bet_villain_raise_hero_call": 0.7 + 2.4 * aggression,
            }

        if hand_family == "sdv":
            return {
                "villain_check_hero_check": 2.8 + (1.0 - aggression),
                "villain_check_hero_bet_villain_call": 5.4 + 3.8 * stickiness,
                "villain_bet_hero_call": 0.5 + 1.3 * aggression,
                "villain_bet_hero_raise_villain_call": 0.03 + 0.20 * aggression,
                "villain_check_hero_bet_villain_raise_hero_call": 0.05 + 0.45 * aggression,
            }

        if hand_family == "value":
            return {
                "villain_check_hero_check": 0.3,
                "villain_check_hero_bet_villain_call": 3.2 + 2.8 * stickiness,
                "villain_bet_hero_call": 4.0 + 2.8 * aggression,
                "villain_bet_hero_raise_villain_call": 0.5 + 1.2 * stickiness,
                "villain_check_hero_bet_villain_raise_hero_call": 1.6 + 2.6 * aggression,
            }

        return {
            "villain_check_hero_check": 0.04,
            "villain_check_hero_bet_villain_call": 1.2 + 0.9 * stickiness,
            "villain_bet_hero_call": 3.8 + 2.0 * aggression,
            "villain_bet_hero_raise_villain_call": 1.0 + 1.4 * stickiness,
            "villain_check_hero_bet_villain_raise_hero_call": 3.0 + 3.0 * aggression,
        }

    # -------------------------------------------------------------------------
    # Current-street prefix generation
    # -------------------------------------------------------------------------

    def _sample_open_action_type(self, *, villain_is_ip: bool) -> OpenActionType:
        """
        Position-consistent only:
        - villain IP  -> checked_to
        - villain OOP -> first_to_act
        """
        return "checked_to" if villain_is_ip else "first_to_act"

    def _build_current_street_prefix_for_open_action(
        self,
        *,
        street: Street,
        open_action_type: OpenActionType,
    ) -> list[PriorActionEvent]:
        if open_action_type == "first_to_act":
            return []

        return [
            PriorActionEvent(
                street=street,
                actor="hero",
                action="check",
                amount=None,
            )
        ]

    def _build_current_street_prefix_for_facing_bet(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        street_start_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
    ) -> tuple[list[PriorActionEvent], float]:
        if not self.use_model_plausibility:
            bet_amount = self._sample_bet_amount(street_start_pot)
            if villain_is_ip:
                return (
                    [PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount)],
                    bet_amount,
                )
            return (
                [
                    PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                    PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                ],
                bet_amount,
            )

        candidates: list[tuple[list[PriorActionEvent], float, float]] = []
        seen_amounts: set[float] = set()

        for _ in range(8):
            bet_amount = self._sample_bet_amount(street_start_pot)
            key = round(float(bet_amount), 1)
            if key in seen_amounts:
                continue
            seen_amounts.add(key)

            if villain_is_ip:
                prefix = [
                    PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                ]
            else:
                prefix = [
                    PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                    PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                ]

            score = self._score_current_prefix_candidate(
                scenario=scenario,
                street=street,
                villain_is_ip=villain_is_ip,
                reference_pot=street_start_pot,
                villain_hand=villain_hand,
                board_prefix=board_prefix,
                villain_type=villain_type,
                hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                prior_actions_before_street=prior_actions_before_street,
                current_prefix=prefix,
                node="facing_bet",
                open_action_type=None,
                facing_action=FacingAction(kind="bet", amount=bet_amount),
                legal_actions=["f", "c", "r"],
            )
            candidates.append((prefix, bet_amount, score))

        if not candidates:
            bet_amount = self._sample_bet_amount(street_start_pot)
            if villain_is_ip:
                return (
                    [PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount)],
                    bet_amount,
                )
            return (
                [
                    PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                    PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                ],
                bet_amount,
            )

        chosen = self._weighted_choice(
            candidates,
            [max(0.01, score) ** 2 for _, _, score in candidates],
        )
        return chosen[0], chosen[1]

    def _build_current_street_prefix_for_facing_raise(
        self,
        *,
        scenario,
        street: Street,
        villain_is_ip: bool,
        street_start_pot: float,
        villain_hand: tuple[str, str],
        board_prefix: list[str],
        villain_type: str,
        hero_is_aggressor_preflop: bool,
        prior_actions_before_street: list[PriorActionEvent],
    ) -> tuple[list[PriorActionEvent], float]:
        if not self.use_model_plausibility:
            initial_bet = self._sample_bet_amount(street_start_pot)
            raise_to_amount = self._sample_raise_to_amount(
                pot_size=street_start_pot,
                bet_amount=initial_bet,
            )
            if villain_is_ip:
                return (
                    [
                        PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                        PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                        PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                    ],
                    raise_to_amount,
                )
            return (
                [
                    PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                    PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                ],
                raise_to_amount,
            )

        candidates: list[tuple[list[PriorActionEvent], float, float]] = []
        seen_pairs: set[tuple[float, float]] = set()

        for _ in range(12):
            initial_bet = self._sample_bet_amount(street_start_pot)
            raise_to_amount = self._sample_raise_to_amount(
                pot_size=street_start_pot,
                bet_amount=initial_bet,
            )
            key = (round(float(initial_bet), 1), round(float(raise_to_amount), 1))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            if villain_is_ip:
                prefix = [
                    PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                    PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                    PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                ]
            else:
                prefix = [
                    PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                    PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                ]

            score = self._score_current_prefix_candidate(
                scenario=scenario,
                street=street,
                villain_is_ip=villain_is_ip,
                reference_pot=street_start_pot,
                villain_hand=villain_hand,
                board_prefix=board_prefix,
                villain_type=villain_type,
                hero_is_aggressor_preflop=hero_is_aggressor_preflop,
                prior_actions_before_street=prior_actions_before_street,
                current_prefix=prefix,
                node="facing_raise",
                open_action_type=None,
                facing_action=FacingAction(kind="raise", amount=raise_to_amount),
                legal_actions=["f", "c", "r"],
            )
            candidates.append((prefix, raise_to_amount, score))

        if not candidates:
            initial_bet = self._sample_bet_amount(street_start_pot)
            raise_to_amount = self._sample_raise_to_amount(
                pot_size=street_start_pot,
                bet_amount=initial_bet,
            )
            if villain_is_ip:
                return (
                    [
                        PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                        PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                        PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                    ],
                    raise_to_amount,
                )
            return (
                [
                    PriorActionEvent(street=street, actor="villain", action="bet", amount=initial_bet),
                    PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                ],
                raise_to_amount,
            )

        chosen = self._weighted_choice(
            candidates,
            [max(0.01, score) ** 2 for _, _, score in candidates],
        )
        return chosen[0], chosen[1]

    # -------------------------------------------------------------------------
    # Action-size helpers
    # -------------------------------------------------------------------------

    def _sample_bet_amount(self, pot_size: float) -> float:
        """
        Tighter and more realistic bet sizing for data collection.

        Center around common small / medium sizes and allow only occasional
        large bets. Remove extreme overbets from the generator for now.
        """
        size_fracs = [0.25, 0.33, 0.40, 0.50, 0.66, 0.75, 1.00, 1.25]
        weights =   [6,    20,   18,   24,   16,   8,    5,    2]
        frac = self._weighted_choice(size_fracs, weights)
        return round(max(1.0, pot_size * frac), 1)

    def _sample_raise_to_amount(self, *, pot_size: float, bet_amount: float) -> float:
        """
        Tighter and more realistic raise-to sizing for data collection.

        Center around roughly 2.2x to 3.5x and remove the very large tail.
        """
        del pot_size  # retained in signature to avoid unrelated interface churn

        multipliers = [2.0, 2.2, 2.5, 2.8, 3.0, 3.5, 4.0]
        weights =     [10,  18,  24,  18,  14,  10,  6]
        mult = self._weighted_choice(multipliers, weights)
        raw = bet_amount * mult
        return round(max(bet_amount + 1.0, raw), 1)

    # -------------------------------------------------------------------------
    # Template materialization
    # -------------------------------------------------------------------------

    def _materialize_template(
        self,
        *,
        template: str,
        street: Street,
        reference_pot: float,
    ) -> list[PriorActionEvent]:
        bet_amount = self._sample_bet_amount(reference_pot)
        raise_to_amount = self._sample_raise_to_amount(
            pot_size=reference_pot,
            bet_amount=bet_amount,
        )

        mapping: dict[str, list[PriorActionEvent]] = {
            "hero_check_villain_check": [
                PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                PriorActionEvent(street=street, actor="villain", action="check", amount=None),
            ],
            "hero_bet_villain_call": [
                PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="villain", action="call", amount=None),
            ],
            "hero_check_villain_bet_hero_call": [
                PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                PriorActionEvent(street=street, actor="villain", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="hero", action="call", amount=None),
            ],
            "hero_bet_villain_raise_hero_call": [
                PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="villain", action="raise", amount=raise_to_amount),
                PriorActionEvent(street=street, actor="hero", action="call", amount=None),
            ],
            "hero_check_villain_bet_hero_raise_villain_call": [
                PriorActionEvent(street=street, actor="hero", action="check", amount=None),
                PriorActionEvent(street=street, actor="villain", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                PriorActionEvent(street=street, actor="villain", action="call", amount=None),
            ],
            "villain_check_hero_check": [
                PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                PriorActionEvent(street=street, actor="hero", action="check", amount=None),
            ],
            "villain_check_hero_bet_villain_call": [
                PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="villain", action="call", amount=None),
            ],
            "villain_bet_hero_call": [
                PriorActionEvent(street=street, actor="villain", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="hero", action="call", amount=None),
            ],
            "villain_bet_hero_raise_villain_call": [
                PriorActionEvent(street=street, actor="villain", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="hero", action="raise", amount=raise_to_amount),
                PriorActionEvent(street=street, actor="villain", action="call", amount=None),
            ],
            "villain_check_hero_bet_villain_raise_hero_call": [
                PriorActionEvent(street=street, actor="villain", action="check", amount=None),
                PriorActionEvent(street=street, actor="hero", action="bet", amount=bet_amount),
                PriorActionEvent(street=street, actor="villain", action="raise", amount=raise_to_amount),
                PriorActionEvent(street=street, actor="hero", action="call", amount=None),
            ],
        }

        if template not in mapping:
            raise ValueError(f"Unknown prior-line template: {template}")

        return mapping[template]

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    def _sum_action_amounts(
        self,
        events: Iterable[PriorActionEvent],
        actor: Aggressor | None = None,
    ) -> float:
        return sum_action_amounts(events, actor=actor)

    def _minimum_required_current_stack(
        self,
        *,
        node: DecisionNode,
        current_street_prefix: list[PriorActionEvent],
        facing_action: FacingAction,
    ) -> float:
        if node == "open_action" or facing_action.amount is None:
            return 1.0

        villain_already_invested = self._sum_action_amounts(
            current_street_prefix,
            actor="villain",
        )
        amount_to_continue = max(1.0, float(facing_action.amount) - villain_already_invested)
        return round(amount_to_continue * 1.35, 1)

    def _infer_scenario_family(self, scenario_id: str) -> ScenarioFamily:
        raw = scenario_id.lower()
        if "4bet" in raw:
            return "4bet"
        if "3bet" in raw:
            return "3bet"
        if "limp" in raw or "iso" in raw:
            return "limp_iso"
        if "srp" in raw or "defend" in raw:
            return "srp"
        return "other"

    def _weighted_choice(self, items: list[T], weights: list[float]) -> T:
        return self.rng.choices(items, weights=weights, k=1)[0]

    def _enum_to_str(self, value) -> str:
        return getattr(value, "value", str(value))


def format_spot_for_cli(spot: GeneratedSpot) -> str:
    """
    Human-readable prompt formatter for terminal labeling.

    This is intentionally compact so the later CLI loop can stay very fast.
    """
    lines: list[str] = [
        f"{spot.scenario_name}",
        f"Villain Type: {spot.villain_type}",
        f"Street: {spot.street}",
        f"Node: {spot.node}",
        f"Pot size: {spot.pot_size}",
        f"Effective stack size: {spot.effective_stack_size}",
        f"Board: {' '.join(spot.board)}",
        f"Villain hand: {' '.join(spot.villain_hand)}",
    ]

    previous_street_events = [e for e in spot.prior_actions if e.street != spot.street]
    current_street_prefix = [e for e in spot.prior_actions if e.street == spot.street]

    if previous_street_events:
        lines.append(f"Previous action: {format_action_events(previous_street_events)}")
    else:
        lines.append("Previous action: NA")

    if spot.node == "open_action":
        if spot.open_action_type == "first_to_act":
            lines.append("Action facing: first to act")
        else:
            lines.append("Action facing: hero check")
    else:
        prefix_text = format_action_events(current_street_prefix)
        if spot.facing_action.kind == "bet":
            lines.append(
                f"Action facing: {prefix_text} | facing bet {spot.facing_action.amount}"
            )
        elif spot.facing_action.kind == "raise":
            lines.append(
                f"Action facing: {prefix_text} | facing raise {spot.facing_action.amount}"
            )

    lines.append(f"Allowed responses: {' / '.join(spot.legal_actions)}")
    return "\n".join(lines)


def format_action_events(events: list[PriorActionEvent]) -> str:
    """
    Compact string formatter for raw prior actions.
    """
    parts: list[str] = []
    for event in events:
        actor = "hero" if event.actor == "hero" else "villain"
        if event.amount is None:
            parts.append(f"{actor} {event.action}")
        else:
            parts.append(f"{actor} {event.action} {event.amount}")
    return ", ".join(parts)
