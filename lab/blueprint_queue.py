from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import Any, Iterable
from uuid import uuid4

from api.app.data.catalog import get_scenario, list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from api.app.engine.board_texture import evaluate_board_texture
from api.app.engine.cards import available_deck, normalize_cards
from api.app.engine.range_format import expand_range_tokens
from api.app.engine import bucketizer as bz
from lab.active_queue import (
    _candidate_score,
    _existing_distribution_coverage_stats,
    _find_previous_cycle_summary,
    _load_cycle_priority_maps,
    _select_diverse_top_candidates,
    _predict_for_spot,
)
from lab.db import CalibrationDB
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.pot_utils import (
    decision_pot_before_latest_action,
    street_start_pot,
)
from lab.schemas import GeneratedSpot, PriorActionEvent


HAND_BUCKETS: list[str] = ["Air", "SDV", "Draw", "Nutted Value", "Value"]
PIVOTAL_BUCKET_WEIGHTS: dict[str, float] = {
    "Air": 0.10,
    "SDV": 0.24,
    "Draw": 0.18,
    "Value": 0.26,
    "Nutted Value": 0.22,
}
WIDE_BET_SIZE_BANDS: dict[str, tuple[float, float]] = {
    "tiny": (0.25, 0.40),
    "small": (0.40, 0.67),
    "medium": (0.67, 1.00),
    "large": (1.00, 1.50),
    "overbet": (1.50, 3.00),
}
WIDE_RAISE_SIZE_BANDS: dict[str, tuple[float, float]] = {
    "small": (2.20, 2.80),
    "normal": (2.80, 3.75),
    "large": (3.75, 5.50),
    "huge": (5.50, 12.00),
}
BLUEPRINT_EFFECTIVE_STACK_RANGE_BB: tuple[float, float] = (30.0, 400.0)
BLUEPRINT_MIN_PLAUSIBILITY_SCORE = 0.08
HYBRID_BLUEPRINT_DEFAULT_COUNT = 550
HYBRID_BLUEPRINT_POOL_MULTIPLIER = 4
HYBRID_BLUEPRINT_QUOTAS: dict[str, int] = {
    "bp08_elasticity_facing_bet_ladder_pivotal_buckets": 105,
    "bp09_open_action_sizing_pivotal_buckets": 105,
    "bp10_raise_size_vs_bet_ladder_pivotal_buckets": 75,
    "bp11_reraise_size_vs_raise_ladder_non_air": 75,
    "bp07_facing_bet_bucket_balance_not_villain_aggressor": 40,
    "bp02_facing_bet_high_equity_small_big": 35,
    "bp06_facing_raise_non_air_large_raise_ladder": 35,
    "bp01_open_bucket_balance_not_hero_aggressor": 20,
    "bp03_river_draw_complete_vs_miss_node_mix": 20,
    "bp04_flop_turn_draw_node_mix": 20,
    "bp05_river_facing_bet_not_villain_aggressor": 20,
}
HYBRID_BLUEPRINT_ORDER: list[str] = list(HYBRID_BLUEPRINT_QUOTAS)

RANK_TO_VALUE_LOCAL: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}
PURE_DRAW_SUBGROUPS: set[str] = {"Gutshot", "Straight Draw", "Flush Draw", "Combo Draw"}


@dataclass(frozen=True)
class BlueprintDefinition:
    blueprint_id: str
    label: str
    description: str


@dataclass(frozen=True)
class BlueprintTarget:
    blueprint_id: str
    hand_bucket: str | None = None
    node: str | None = None
    street: str | None = None
    current_aggressor_allowed: tuple[str, ...] | None = None
    current_aggressor_excluded: tuple[str, ...] | None = None
    min_equity: float | None = None
    excluded_hand_buckets: tuple[str, ...] = ()
    draw_outcome: str | None = None  # complete | miss
    bet_ratio_range: tuple[float, float] | None = None
    raise_multiplier_range: tuple[float, float] | None = None
    size_band: str | None = None
    pure_draw_only: bool = False
    nut_changing_completion_only: bool = False


BLUEPRINTS: list[BlueprintDefinition] = [
    BlueprintDefinition(
        blueprint_id="bp01_open_bucket_balance_not_hero_aggressor",
        label="1 · Open action · balanced buckets · villain/none aggressor",
        description=(
            "Open-action spots with an even hand-bucket split across Air, SDV, Draw, "
            "Nutted Value, and Value. Current aggressor must not be hero."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp02_facing_bet_high_equity_small_big",
        label="2 · Facing bet · flop/turn · equity > .80 · small/big mix",
        description=(
            "Facing-bet spots on flop/turn with villain equity above 0.80 and a 50/50 "
            "mix of small 25–40% pot bets and big 75–150% pot bets."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp03_river_draw_complete_vs_miss_node_mix",
        label="3 · River · draw complete/miss · node mix",
        description=(
            "River spots split 50/50 between draw-completing and draw-missing rivers, "
            "with a 30/50/20 facing-bet/open-action/facing-raise node split."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp04_flop_turn_draw_node_mix",
        label="4 · Flop/turn draws · node mix",
        description=(
            "Flop/turn spots where the villain hand bucket is Draw, with a 40/40/20 "
            "facing-bet/open-action/facing-raise node split."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp05_river_facing_bet_not_villain_aggressor",
        label="5 · River facing bet · villain not aggressor",
        description=(
            "River facing-bet spots where villain is not the current aggressor. Facing "
            "bet sizes are sampled from 25–300% pot."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp06_facing_raise_non_air_large_raise_ladder",
        label="6 · Facing raise · non-air · 2.2x–12x raise ladder",
        description=(
            "Facing-raise spots where villain is not holding Air. Raise-to sizes are "
            "sampled from 2.2x–12x the previous bet size."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp07_facing_bet_bucket_balance_not_villain_aggressor",
        label="7 · Facing bet · balanced buckets · villain not aggressor",
        description=(
            "Facing-bet spots with an even hand-bucket split across Air, SDV, Draw, "
            "Nutted Value, and Value. Villain is not the current aggressor. Facing bet "
            "sizes are sampled from 25–300% pot."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp08_elasticity_facing_bet_ladder_pivotal_buckets",
        label="8 · Elasticity · facing bet · wide size ladder",
        description=(
            "Facing-bet spots across a 25–300% pot size ladder, weighted toward "
            "SDV, Draw, Value, and Nutted Value while still lightly sampling Air."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp09_open_action_sizing_pivotal_buckets",
        label="9 · Open action · sizing · pivotal buckets",
        description=(
            "Open-action spots weighted toward strategically important non-air "
            "buckets for open bet-size labeling across streets."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp10_raise_size_vs_bet_ladder_pivotal_buckets",
        label="10 · Raise sizing · vs bet · wide ladder",
        description=(
            "Facing-bet spots where raise sizing can be labeled, with wide hero bet "
            "sizes and pivotal hand-bucket coverage."
        ),
    ),
    BlueprintDefinition(
        blueprint_id="bp11_reraise_size_vs_raise_ladder_non_air",
        label="11 · Reraise sizing · vs raise · non-air focus",
        description=(
            "Facing-raise spots over a 2.2x–12x raise ladder, focused on non-air "
            "hands with a very small Air sample."
        ),
    ),
]

BLUEPRINT_BY_ID: dict[str, BlueprintDefinition] = {bp.blueprint_id: bp for bp in BLUEPRINTS}


def list_blueprints() -> list[BlueprintDefinition]:
    return list(BLUEPRINTS)


def get_blueprint(blueprint_id: str) -> BlueprintDefinition:
    try:
        return BLUEPRINT_BY_ID[blueprint_id]
    except KeyError as exc:
        raise ValueError(f"Unknown blueprint_id: {blueprint_id}") from exc


def hand_bucket_from_subgroup(*, subgroup: str, equity: float) -> str:
    """
    Collapse the bucketizer hand subgroup into the five high-level buckets used
    in the labeling curriculum.
    """
    normalized = str(subgroup or "").strip().lower()

    if "draw" in normalized:
        return "Draw"

    if normalized in {
        "straight flush",
        "quads",
        "full house",
        "flush",
        "straight",
        "set",
        "trips",
    }:
        return "Nutted Value"

    if normalized in {"two pair", "overpair", "top pair"}:
        return "Value"

    if normalized in {"mid pair", "low pair"}:
        return "SDV"

    # Fallback for unusual subgroup names. Equity only acts as a tiebreaker
    # when the categorical subgroup is not already decisive.
    if float(equity) >= 0.86:
        return "Nutted Value"
    if float(equity) >= 0.68:
        return "Value"
    if float(equity) >= 0.42:
        return "SDV"
    return "Air"


def _bucket_metrics_for_combo(
    *,
    combo: tuple[str, str],
    board: list[str],
    scenario_id: str,
    villain_type: str,
    rng: random.Random,
) -> dict[str, object]:
    """Bucket a candidate combo with the same v7 logic used by derive_predictors."""
    scenario = get_scenario(scenario_id)
    board_norm = normalize_cards(board)
    hole_norm = normalize_cards(list(combo))
    hole = tuple(sorted((hole_norm[0], hole_norm[1])))
    hero_mix = bz.selected_hero_range_mix(
        villain_profile_id=villain_type,
        scenario_hero_range_tokens=scenario.hero_range_tokens,
    )
    seed = rng.randrange(1, 2**31 - 1)
    if len(board_norm) == 5:
        equity = bz.equity_vs_hybrid_hero_range_river_exact(hole, board_norm, hero_mix)
    else:
        equity = bz.equity_vs_hybrid_hero_range_mc(
            villain_hole=hole,
            board=board_norm,
            hero_mix=hero_mix,
            iters=bz.resolve_iters(board_norm, None),
            equity_base_seed=seed,
            purpose="blueprint_candidate",
        )
    current_strength = bz.current_score_vs_hybrid_hero_range_exact(hole, board_norm, hero_mix)
    subgroup = bz.subgroup_of(hole, board_norm)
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
    return {
        "bucket": bucket,
        "subgroup": subgroup,
        "equity": float(equity),
        "current_strength": float(current_strength),
    }


def _balanced_schedule(values: Iterable[Any], count: int, rng: random.Random) -> list[Any]:
    values_list = list(values)
    if not values_list:
        raise ValueError("Cannot build a balanced schedule from an empty value list.")
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values_list)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _weighted_exact_schedule(weight_map: dict[Any, float], count: int, rng: random.Random) -> list[Any]:
    if count <= 0:
        return []
    total_weight = float(sum(max(0.0, float(w)) for w in weight_map.values()))
    if total_weight <= 0.0:
        return _balanced_schedule(weight_map.keys(), count, rng)

    exact = {key: (max(0.0, float(weight)) / total_weight) * count for key, weight in weight_map.items()}
    base_counts = {key: int(value) for key, value in exact.items()}
    remaining = count - sum(base_counts.values())
    remainders = sorted(
        ((key, exact[key] - base_counts[key]) for key in weight_map),
        key=lambda item: item[1],
        reverse=True,
    )
    for key, _ in remainders[:remaining]:
        base_counts[key] += 1

    out: list[Any] = []
    for key, n in base_counts.items():
        out.extend([key] * n)
    rng.shuffle(out)
    return out[:count]


def _target_street_options(target: BlueprintTarget) -> list[str]:
    if target.street is not None:
        return [target.street]
    if target.hand_bucket == "Draw":
        return ["flop", "turn"]
    if target.hand_bucket == "Nutted Value":
        return ["turn", "river"]
    return ["flop", "turn", "river"]


def _sample_blueprint_scenario_id(rng: random.Random, scenario_id: str | None) -> str:
    if scenario_id is not None:
        return scenario_id
    return rng.choice(list_scenarios()).id


def _sample_blueprint_villain_type(rng: random.Random, villain_type: str | None) -> str:
    if villain_type is not None:
        return villain_type
    return rng.choice([profile.meta.display_name for profile in list_villain_profiles()])


def _sample_random_board_for_street(street: str, rng: random.Random) -> list[str]:
    board_len = {"flop": 3, "turn": 4, "river": 5}[street]
    return rng.sample(available_deck([]), board_len)


def _sample_board_for_target(street: str, target: BlueprintTarget, rng: random.Random) -> list[str]:
    if target.draw_outcome is None:
        return _sample_random_board_for_street(street, rng)

    if street != "river":
        return _sample_random_board_for_street(street, rng)

    for _ in range(400):
        prefix = rng.sample(available_deck([]), 4)
        excluded = set(prefix)
        candidates = available_deck(list(excluded))
        rng.shuffle(candidates)
        for river_card in candidates:
            board = prefix + [river_card]
            classifier = _classify_river_nut_changing_draw_outcome if target.nut_changing_completion_only else _classify_river_draw_outcome
            if classifier(board) == target.draw_outcome:
                return board

    # Last-resort fallback; downstream target matching will reject if it misses.
    return _sample_random_board_for_street(street, rng)


@lru_cache(maxsize=None)
def _expanded_villain_exact_labels_for_scenario(scenario_id: str) -> tuple[str, ...]:
    scenario = get_scenario(scenario_id)
    return tuple(sorted(expand_range_tokens(scenario.villain_range_tokens)))


def _expanded_villain_combos_for_scenario_board(
    *,
    scenario_id: str,
    board: list[str],
    rng: random.Random,
) -> list[tuple[str, str]]:
    exact_labels = _expanded_villain_exact_labels_for_scenario(scenario_id)
    combos: list[tuple[str, str]] = []
    excluded = set(board)
    for label in exact_labels:
        for combo in bz.expand_exact_label_to_combos(label):
            c1, c2 = combo[0], combo[1]
            if c1 in excluded or c2 in excluded or c1 == c2:
                continue
            combos.append((c1, c2))
    rng.shuffle(combos)
    return combos


def _select_villain_combo_for_target(
    *,
    scenario_id: str,
    villain_type: str,
    board: list[str],
    target: BlueprintTarget,
    rng: random.Random,
    fast_bucket_only: bool = False,
) -> tuple[str, str] | None:
    """
    Select the final villain hand before asking the base generator to build the
    line. This keeps previous-street actions aligned with the final hand instead
    of mutating the hand after the line has already been generated.
    """
    combos = _expanded_villain_combos_for_scenario_board(
        scenario_id=scenario_id,
        board=board,
        rng=rng,
    )
    if not combos:
        return None

    needs_precise_equity = target.min_equity is not None
    board_norm = normalize_cards(board)
    excluded_buckets = set(target.excluded_hand_buckets)

    if fast_bucket_only and not needs_precise_equity:
        for combo in combos:
            hole_norm = normalize_cards(list(combo))
            hole = tuple(sorted((hole_norm[0], hole_norm[1])))
            subgroup = bz.subgroup_of(hole, board_norm)
            quick_bucket = _quick_bucket_from_subgroup(str(subgroup))
            if target.pure_draw_only and str(subgroup) not in PURE_DRAW_SUBGROUPS:
                continue
            if target.hand_bucket is not None and quick_bucket != target.hand_bucket:
                continue
            if quick_bucket in excluded_buckets:
                continue
            return combo
        return None

    subgroup_filtered: list[tuple[str, str]] = []
    prioritized: list[tuple[str, str]] = []
    fallback: list[tuple[str, str]] = []

    for combo in combos:
        metrics = _bucket_metrics_for_combo(
            combo=combo,
            board=board,
            scenario_id=scenario_id,
            villain_type=villain_type,
            rng=rng,
        )
        subgroup = str(metrics["subgroup"])
        quick_bucket = str(metrics["bucket"])
        if target.pure_draw_only and subgroup not in PURE_DRAW_SUBGROUPS:
            continue
        if target.hand_bucket is not None and quick_bucket != target.hand_bucket:
            continue
        if quick_bucket in excluded_buckets:
            continue

        if not needs_precise_equity:
            return combo

        subgroup_filtered.append(combo)
        if quick_bucket in {"Nutted Value", "Value"}:
            prioritized.append(combo)
        else:
            fallback.append(combo)

    if not subgroup_filtered:
        return None

    # Prioritize made-value candidates for high-equity blueprints, then verify
    # with the same equity calculator used by derive_predictors.
    for combo in prioritized + fallback:
        metrics = _bucket_metrics_for_combo(
            combo=combo,
            board=board,
            scenario_id=scenario_id,
            villain_type=villain_type,
            rng=rng,
        )
        equity = float(metrics["equity"])
        subgroup = str(metrics["subgroup"])
        bucket = str(metrics["bucket"])
        if target.pure_draw_only and str(subgroup) not in PURE_DRAW_SUBGROUPS:
            continue
        if target.hand_bucket is not None and bucket != target.hand_bucket:
            continue
        if bucket in excluded_buckets:
            continue
        if equity > float(target.min_equity):
            return combo

    return None


def _targets_for_blueprint(blueprint_id: str, count: int, rng: random.Random) -> list[BlueprintTarget]:
    if count <= 0:
        return []

    if blueprint_id == "bp01_open_bucket_balance_not_hero_aggressor":
        buckets = _balanced_schedule(HAND_BUCKETS, count, rng)
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="open_action",
                hand_bucket=bucket,
                current_aggressor_excluded=("hero",),
            )
            for bucket in buckets
        ]

    if blueprint_id == "bp02_facing_bet_high_equity_small_big":
        size_bands = _balanced_schedule(["small", "big"], count, rng)
        ranges = {
            "small": (0.25, 0.40),
            "big": (0.75, 1.50),
        }
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_bet",
                street=rng.choice(["flop", "turn"]),
                min_equity=0.80,
                bet_ratio_range=ranges[band],
                size_band=band,
            )
            for band in size_bands
        ]

    if blueprint_id == "bp03_river_draw_complete_vs_miss_node_mix":
        outcomes = _balanced_schedule(["complete", "miss"], count, rng)
        nodes = _weighted_exact_schedule(
            {"facing_bet": 0.30, "open_action": 0.50, "facing_raise": 0.20},
            count,
            rng,
        )
        targets: list[BlueprintTarget] = []
        for outcome, node in zip(outcomes, nodes):
            targets.append(
                BlueprintTarget(
                    blueprint_id=blueprint_id,
                    node=node,
                    street="river",
                    draw_outcome=outcome,
                    nut_changing_completion_only=True,
                    bet_ratio_range=(0.25, 2.00) if node == "facing_bet" else None,
                    excluded_hand_buckets=("Air",) if node == "facing_raise" else (),
                )
            )
        return targets

    if blueprint_id == "bp04_flop_turn_draw_node_mix":
        nodes = _weighted_exact_schedule(
            {"facing_bet": 0.40, "open_action": 0.40, "facing_raise": 0.20},
            count,
            rng,
        )
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node=node,
                street=rng.choice(["flop", "turn"]),
                hand_bucket="Draw",
                pure_draw_only=True,
                bet_ratio_range=(0.25, 2.00) if node == "facing_bet" else None,
            )
            for node in nodes
        ]

    if blueprint_id == "bp05_river_facing_bet_not_villain_aggressor":
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_bet",
                street="river",
                current_aggressor_excluded=("villain",),
                bet_ratio_range=(0.25, 3.00),
            )
            for _ in range(count)
        ]

    if blueprint_id == "bp06_facing_raise_non_air_large_raise_ladder":
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_raise",
                excluded_hand_buckets=("Air",),
                raise_multiplier_range=(2.20, 12.00),
            )
            for _ in range(count)
        ]

    if blueprint_id == "bp07_facing_bet_bucket_balance_not_villain_aggressor":
        buckets = _balanced_schedule(HAND_BUCKETS, count, rng)
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_bet",
                hand_bucket=bucket,
                current_aggressor_excluded=("villain",),
                bet_ratio_range=(0.25, 3.00),
            )
            for bucket in buckets
        ]

    if blueprint_id == "bp08_elasticity_facing_bet_ladder_pivotal_buckets":
        buckets = _weighted_exact_schedule(PIVOTAL_BUCKET_WEIGHTS, count, rng)
        size_bands = _weighted_exact_schedule(
            {"tiny": 1.0, "small": 1.0, "medium": 1.0, "large": 1.0, "overbet": 1.0},
            count,
            rng,
        )
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_bet",
                street=rng.choice(["flop", "turn", "river"]),
                hand_bucket=bucket,
                bet_ratio_range=WIDE_BET_SIZE_BANDS[band],
                size_band=band,
            )
            for bucket, band in zip(buckets, size_bands)
        ]

    if blueprint_id == "bp09_open_action_sizing_pivotal_buckets":
        buckets = _weighted_exact_schedule(PIVOTAL_BUCKET_WEIGHTS, count, rng)
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="open_action",
                street=rng.choice(["flop", "turn", "river"]),
                hand_bucket=bucket,
            )
            for bucket in buckets
        ]

    if blueprint_id == "bp10_raise_size_vs_bet_ladder_pivotal_buckets":
        buckets = _weighted_exact_schedule(PIVOTAL_BUCKET_WEIGHTS, count, rng)
        size_bands = _weighted_exact_schedule(
            {"tiny": 1.0, "small": 1.0, "medium": 1.0, "large": 1.0, "overbet": 0.75},
            count,
            rng,
        )
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_bet",
                street=rng.choice(["flop", "turn", "river"]),
                hand_bucket=bucket,
                bet_ratio_range=WIDE_BET_SIZE_BANDS[band],
                size_band=band,
            )
            for bucket, band in zip(buckets, size_bands)
        ]

    if blueprint_id == "bp11_reraise_size_vs_raise_ladder_non_air":
        buckets = _weighted_exact_schedule(
            {"Air": 0.05, "SDV": 0.18, "Draw": 0.24, "Value": 0.28, "Nutted Value": 0.25},
            count,
            rng,
        )
        raise_bands = _weighted_exact_schedule(
            {"small": 1.0, "normal": 1.0, "large": 0.8, "huge": 0.35},
            count,
            rng,
        )
        return [
            BlueprintTarget(
                blueprint_id=blueprint_id,
                node="facing_raise",
                street=rng.choice(["flop", "turn", "river"]),
                hand_bucket=bucket,
                raise_multiplier_range=WIDE_RAISE_SIZE_BANDS[band],
                size_band=band,
            )
            for bucket, band in zip(buckets, raise_bands)
        ]

    raise ValueError(f"Unknown blueprint_id: {blueprint_id}")


def _sum_amounts(events: Iterable[PriorActionEvent]) -> float:
    return float(sum(float(event.amount or 0.0) for event in events))


def _events_for_current_street(spot: GeneratedSpot) -> list[PriorActionEvent]:
    return [event for event in spot.prior_actions if event.street == spot.street]


def _events_for_street(spot: GeneratedSpot, street_name: str) -> list[PriorActionEvent]:
    return [event for event in spot.prior_actions if event.street == street_name]


def _previous_street_name(street_name: str) -> str | None:
    return {"turn": "flop", "river": "turn"}.get(street_name)


def derive_blueprint_current_aggressor(spot: GeneratedSpot) -> str:
    """
    Current-aggressor definition used for targeted blueprint constraints.

    lab.features.derive_current_aggressor intentionally returns "NA" on flop
    because the training feature only looks at the previous postflop street. For
    blueprint filtering, however, "current aggressor" must include the preflop
    aggressor when the generated spot is on the flop. Otherwise flop donk/open
    spots in hero-aggressor SRPs/3-bet pots incorrectly pass blueprints that
    require hero not to be the current aggressor.

    For turn/river, we use the last aggressive actor on the immediately previous
    street. If that street checked through, the blueprint current aggressor is
    "none". This matches the collection-language distinction of villain, hero,
    or no current aggressor.
    """
    if spot.street == "flop":
        return "hero" if bool(spot.hero_is_aggressor_preflop) else "villain"

    previous_street = _previous_street_name(spot.street)
    if previous_street is None:
        return "none"

    last_aggressor: str | None = None
    for event in _events_for_street(spot, previous_street):
        if event.action in {"bet", "raise"}:
            last_aggressor = event.actor
    return last_aggressor or "none"


def _current_street_base_pot(spot: GeneratedSpot) -> float:
    return decision_pot_before_latest_action(spot)


def _recompute_current_pot_after_mutation(spot: GeneratedSpot) -> None:
    spot.pot_size = decision_pot_before_latest_action(spot)


def _ensure_stack_can_continue(spot: GeneratedSpot) -> None:
    if spot.node == "open_action" or spot.facing_action.amount is None:
        spot.effective_stack_size = max(1.0, float(spot.effective_stack_size))
        return

    villain_current_investment = sum(
        float(event.amount or 0.0)
        for event in _events_for_current_street(spot)
        if event.actor == "villain"
    )
    amount_to_continue = max(1.0, float(spot.facing_action.amount) - villain_current_investment)
    spot.effective_stack_size = round(max(float(spot.effective_stack_size), amount_to_continue * 1.35), 1)


def _minimum_current_effective_stack_required(spot: GeneratedSpot) -> float:
    if spot.node == "open_action" or spot.facing_action.amount is None:
        return 1.0

    villain_current_investment = sum(
        float(event.amount or 0.0)
        for event in _events_for_current_street(spot)
        if event.actor == "villain"
    )
    amount_to_continue = max(1.0, float(spot.facing_action.amount) - villain_current_investment)
    # Leave a small margin above the call amount so the generated decision is
    # not accidentally an all-in-only continue spot. This is intentionally
    # lower than the generic generator's 1.35x continuation buffer because the
    # blueprint curriculum now explicitly caps stacks at 400bb.
    return round(amount_to_continue * 1.10, 1)


def _randomize_blueprint_effective_stack(spot: GeneratedSpot, rng: random.Random) -> bool:
    min_stack, max_stack = BLUEPRINT_EFFECTIVE_STACK_RANGE_BB
    required_stack = _minimum_current_effective_stack_required(spot)
    low = max(float(min_stack), float(required_stack))
    high = float(max_stack)
    if low > high:
        return False
    spot.effective_stack_size = round(rng.uniform(low, high), 1)
    return True


def _weighted_choice(items: list[float], weights: list[float], rng: random.Random) -> float:
    total = sum(max(0.0, float(weight)) for weight in weights)
    if total <= 0.0:
        return rng.choice(items)
    roll = rng.uniform(0.0, total)
    running = 0.0
    for item, weight in zip(items, weights):
        running += max(0.0, float(weight))
        if roll <= running:
            return item
    return items[-1]


def _sample_bet_ratio_from_range(ratio_range: tuple[float, float], rng: random.Random) -> float:
    """
    Sample requested blueprint bet sizes with a live-poker-plausible prior.

    The blueprint still controls the allowed range, including overbets for the
    river/large-size curricula, but the sampler no longer uses a flat uniform
    distribution that overproduces 200–300% pot bets. Common 25–100% sizes are
    frequent; the very large tail appears occasionally for targeted training.
    """
    lo, hi = float(ratio_range[0]), float(ratio_range[1])
    canonical = [0.25, 0.33, 0.40, 0.50, 0.66, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]
    weights =   [18.0, 24.0, 16.0, 20.0, 12.0, 10.0, 7.0, 4.0, 2.8, 1.5, 0.8, 0.4]
    candidates: list[float] = []
    candidate_weights: list[float] = []
    for ratio, weight in zip(canonical, weights):
        if lo - 1e-9 <= ratio <= hi + 1e-9:
            candidates.append(ratio)
            candidate_weights.append(weight)

    # If the requested range is narrow and misses the canonical ladder, fall
    # back to a triangular draw centered toward the smaller/common end.
    if not candidates:
        mode = lo + 0.35 * (hi - lo)
        return float(rng.triangular(lo, hi, mode))

    chosen = _weighted_choice(candidates, candidate_weights, rng)
    jitter = rng.uniform(-0.025, 0.025)
    return max(lo, min(hi, chosen + jitter))


def _sample_raise_multiplier_from_range(multiplier_range: tuple[float, float], rng: random.Random) -> float:
    """
    Sample raise-to multipliers from a plausible ladder while preserving the
    requested 2.2x–12x blueprint range. The large tail remains possible but is
    intentionally rare.
    """
    lo, hi = float(multiplier_range[0]), float(multiplier_range[1])
    canonical = [2.20, 2.50, 2.80, 3.00, 3.50, 4.00, 5.00, 6.00, 8.00, 10.00, 12.00]
    weights =   [22.0, 26.0, 20.0, 16.0, 10.0, 6.0, 3.0, 1.8, 0.9, 0.45, 0.25]
    candidates: list[float] = []
    candidate_weights: list[float] = []
    for multiplier, weight in zip(canonical, weights):
        if lo - 1e-9 <= multiplier <= hi + 1e-9:
            candidates.append(multiplier)
            candidate_weights.append(weight)

    if not candidates:
        mode = lo + 0.25 * (hi - lo)
        return float(rng.triangular(lo, hi, mode))

    chosen = _weighted_choice(candidates, candidate_weights, rng)
    jitter = rng.uniform(-0.08, 0.08)
    return max(lo, min(hi, chosen + jitter))


def _set_facing_bet_ratio(spot: GeneratedSpot, ratio_range: tuple[float, float], rng: random.Random) -> None:
    if spot.node != "facing_bet":
        return
    base_pot = _current_street_base_pot(spot)
    ratio = _sample_bet_ratio_from_range(ratio_range, rng)
    amount = round(max(1.0, base_pot * ratio), 1)

    changed = False
    for event in reversed(spot.prior_actions):
        if event.street == spot.street and event.actor == "hero" and event.action == "bet":
            event.amount = amount
            changed = True
            break
    if not changed:
        return

    spot.facing_action.amount = amount
    _recompute_current_pot_after_mutation(spot)
    _ensure_stack_can_continue(spot)


def _set_facing_raise_multiplier(spot: GeneratedSpot, multiplier_range: tuple[float, float], rng: random.Random) -> None:
    if spot.node != "facing_raise":
        return

    current_events = _events_for_current_street(spot)
    bet_event = next((event for event in current_events if event.action == "bet" and event.amount is not None), None)
    raise_event = None
    for event in reversed(current_events):
        if event.actor == "hero" and event.action == "raise" and event.amount is not None:
            raise_event = event
            break

    if bet_event is None or raise_event is None:
        return

    multiplier = _sample_raise_multiplier_from_range(multiplier_range, rng)
    amount = round(max(float(bet_event.amount) + 1.0, float(bet_event.amount) * multiplier), 1)
    raise_event.amount = amount
    spot.facing_action.amount = amount
    _recompute_current_pot_after_mutation(spot)
    _ensure_stack_can_continue(spot)


def _rank_values_with_ace_low(cards: list[str]) -> set[int]:
    values = {RANK_TO_VALUE_LOCAL[str(card)[0].upper()] for card in cards}
    if 14 in values:
        values.add(1)
    return values


def _straight_high_from_values(values: set[int]) -> int | None:
    ranks = set(values)
    if 14 in ranks:
        ranks.add(1)
    for start in range(10, 0, -1):
        window = set(range(start, start + 5))
        if window.issubset(ranks):
            return 5 if window == {1, 2, 3, 4, 5} else start + 4
    return None


def _suit_counts(cards: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for card in cards:
        suit = str(card)[1].lower()
        counts[suit] = counts.get(suit, 0) + 1
    return counts


def _rank_counts(cards: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for card in cards:
        rank = str(card)[0].upper()
        counts[rank] = counts.get(rank, 0) + 1
    return counts


def _has_board_pair(cards: list[str]) -> bool:
    return any(count >= 2 for count in _rank_counts(cards).values())


def _max_suit_count(cards: list[str]) -> int:
    return max(_suit_counts(cards).values(), default=0)


def _turn_has_exactly_two_flush_draw(board4: list[str]) -> bool:
    # Obvious turn flush draw that is not already completed/available: exactly
    # two cards of one suit on the turn. If the turn already has three or four
    # of a suit, a flush is already possible and the river is not a clean
    # nut-changing flush-completion example.
    return _max_suit_count(board4) == 2


def _max_hits_in_straight_window(values: set[int]) -> int:
    ranks = set(values)
    if 14 in ranks:
        ranks.add(1)
    best = 0
    for start in range(1, 11):
        best = max(best, len(set(range(start, start + 5)) & ranks))
    return best


def _straight_available_with_two_holecards(values: set[int]) -> bool:
    # With two private cards available, a board creates possible straights once
    # it contributes at least three ranks inside a five-rank straight window.
    # This catches user-intuitive nut-changing rivers like Q-J-6-5 -> 9, where
    # T8 becomes the new nut straight even though the board itself is not a
    # made straight.
    return _max_hits_in_straight_window(values) >= 3


def _river_completes_new_flush(board: list[str]) -> bool:
    turn_board = list(board[:4])
    river = board[4]
    if not _turn_has_exactly_two_flush_draw(turn_board):
        return False
    river_suit = str(river)[1].lower()
    return sum(1 for card in turn_board if str(card)[1].lower() == river_suit) == 2


def _river_completes_new_straight(board: list[str]) -> bool:
    turn_board = list(board[:4])

    # Do not call straight arrivals clean when a flush was already available on
    # the turn or when the river also creates a flush board. Those spots are too
    # noisy for the "obvious nut-changing straight completion" blueprint.
    if _max_suit_count(turn_board) >= 3 or _max_suit_count(board) >= 3:
        return False

    turn_values = _rank_values_with_ace_low(turn_board)
    river_values = _rank_values_with_ace_low(board)
    if _straight_available_with_two_holecards(turn_values):
        return False
    return _straight_available_with_two_holecards(river_values)


def _river_draw_available_before_river(board: list[str]) -> bool:
    turn_board = list(board[:4])
    turn_values = _rank_values_with_ace_low(turn_board)
    has_flush_draw = _turn_has_exactly_two_flush_draw(turn_board)
    has_straight_draw = (
        _max_hits_in_straight_window(turn_values) >= 2
        and not _straight_available_with_two_holecards(turn_values)
    )
    return has_flush_draw or has_straight_draw


def _classify_river_nut_changing_draw_outcome(board: list[str]) -> str | None:
    """Classify only obvious, nut-changing river draw outcomes.

    A "complete" requires the river to newly create either:
    - a clean 3-flush board when the turn had exactly a two-flush draw, or
    - a new possible nut straight when the turn did not already allow straights.

    This deliberately rejects noisy cases such as paired boards, boards where a
    flush was already available before the river, or straight arrivals that
    happen on top of an already-available/completing flush texture.
    """
    if len(board) != 5:
        return None

    turn_board = list(board[:4])
    turn_values = _rank_values_with_ace_low(turn_board)
    river_values = _rank_values_with_ace_low(board)

    # Keep this blueprint focused on clean nut shifts. Paired boards introduce
    # full-house/quads availability, so flush/straight arrivals are no longer
    # clearly the nut-changing event we want to train.
    if _has_board_pair(board):
        return None

    # If a flush was already available before the river, the runout is not a
    # clean draw-complete/miss example for this blueprint.
    if _max_suit_count(turn_board) >= 3:
        return None

    flush_completed_now = _river_completes_new_flush(board)
    straight_completed_now = _river_completes_new_straight(board)
    if flush_completed_now or straight_completed_now:
        return "complete"

    river_has_flush_available = _max_suit_count(board) >= 3
    river_has_straight_available = _straight_available_with_two_holecards(river_values)
    turn_had_clean_draw = _river_draw_available_before_river(board)

    # A miss still needs an obvious turn draw, and the river must not create a
    # new major-draw nut class.
    if turn_had_clean_draw and not river_has_flush_available and not river_has_straight_available:
        return "miss"
    return None


def _classify_river_draw_outcome(board: list[str]) -> str | None:
    if len(board) != 5:
        return None

    turn_board = list(board[:4])
    turn_texture = evaluate_board_texture(turn_board)
    river_texture = evaluate_board_texture(board)

    turn_flush_draw = bool(turn_texture.flush_draw_present and not turn_texture.flush_completed)
    turn_straight_draw = bool(turn_texture.straight_draw_present and not turn_texture.straight_completed)
    if not (turn_flush_draw or turn_straight_draw):
        return None

    flush_completed = bool(turn_flush_draw and river_texture.flush_completed)
    straight_completed = bool(turn_straight_draw and river_texture.straight_completed)
    if flush_completed or straight_completed:
        return "complete"
    return "miss"


def _force_river_draw_outcome(spot: GeneratedSpot, desired: str, rng: random.Random) -> bool:
    if spot.street != "river" or len(spot.board) != 5:
        return False

    prefix = list(spot.board[:4])
    excluded = set(prefix + list(spot.villain_hand))
    candidates = available_deck(list(excluded))
    rng.shuffle(candidates)

    for river_card in candidates:
        candidate_board = prefix + [river_card]
        if _classify_river_nut_changing_draw_outcome(candidate_board) == desired:
            spot.board = candidate_board
            return True
    return False


def _expanded_villain_combos_for_spot(spot: GeneratedSpot, rng: random.Random) -> list[tuple[str, str]]:
    exact_labels = _expanded_villain_exact_labels_for_scenario(spot.scenario_id)
    combos: list[tuple[str, str]] = []
    excluded = set(spot.board)
    for label in exact_labels:
        for combo in bz.expand_exact_label_to_combos(label):
            c1, c2 = combo[0], combo[1]
            if c1 in excluded or c2 in excluded or c1 == c2:
                continue
            combos.append((c1, c2))
    rng.shuffle(combos)
    return combos


def _quick_bucket_from_subgroup(subgroup: str) -> str:
    normalized = str(subgroup or "").strip().lower()
    if "draw" in normalized:
        return "Draw"
    if normalized in {
        "straight flush",
        "quads",
        "full house",
        "flush",
        "straight",
        "set",
        "trips",
    }:
        return "Nutted Value"
    if normalized in {"two pair", "overpair", "top pair"}:
        return "Value"
    if normalized in {"mid pair", "low pair"}:
        return "SDV"
    return "Air"


def _force_villain_hand_for_target(spot: GeneratedSpot, target: BlueprintTarget, rng: random.Random) -> bool:
    needs_hand_target = (
        target.hand_bucket is not None
        or target.min_equity is not None
        or bool(target.excluded_hand_buckets)
    )
    if not needs_hand_target:
        return True

    combos = _expanded_villain_combos_for_spot(spot, rng)
    if not combos:
        return False

    # Use the same v7 bucketing logic as the final predictor path. This is more
    # expensive than subgroup-only filtering, but keeps targeted queues from
    # drifting away from the production bucket labels.
    subgroup_filtered: list[tuple[str, str]] = []
    for combo in combos:
        metrics = _bucket_metrics_for_combo(
            combo=combo,
            board=spot.board,
            scenario_id=spot.scenario_id,
            villain_type=spot.villain_type,
            rng=rng,
        )
        subgroup = str(metrics["subgroup"])
        quick_bucket = str(metrics["bucket"])
        if target.pure_draw_only and subgroup not in PURE_DRAW_SUBGROUPS:
            continue
        if target.hand_bucket is not None and quick_bucket != target.hand_bucket:
            continue
        if quick_bucket in set(target.excluded_hand_buckets):
            continue
        subgroup_filtered.append(combo)

    if not subgroup_filtered:
        return False

    if target.min_equity is None:
        spot.villain_hand = list(subgroup_filtered[0])
        return True

    # High-equity targets are usually strong made hands; prioritize those first
    # and stop as soon as one passes the requested threshold.
    prioritized = []
    fallback = []
    for combo in subgroup_filtered:
        metrics = _bucket_metrics_for_combo(
            combo=combo,
            board=spot.board,
            scenario_id=spot.scenario_id,
            villain_type=spot.villain_type,
            rng=rng,
        )
        bucket = str(metrics["bucket"])
        if bucket in {"Nutted Value", "Value"}:
            prioritized.append(combo)
        else:
            fallback.append(combo)

    for combo in prioritized + fallback:
        metrics = _bucket_metrics_for_combo(
            combo=combo,
            board=spot.board,
            scenario_id=spot.scenario_id,
            villain_type=spot.villain_type,
            rng=rng,
        )
        equity = float(metrics["equity"])
        subgroup = str(metrics["subgroup"])
        bucket = str(metrics["bucket"])
        if target.pure_draw_only and str(subgroup) not in PURE_DRAW_SUBGROUPS:
            continue
        if target.hand_bucket is not None and bucket != target.hand_bucket:
            continue
        if bucket in set(target.excluded_hand_buckets):
            continue
        if equity > float(target.min_equity):
            spot.villain_hand = list(combo)
            return True
    return False


def _apply_target_mutations(spot: GeneratedSpot, target: BlueprintTarget, rng: random.Random) -> bool:
    """Apply only size/stack mutations that do not invalidate the line.

    The target board and villain hand are now chosen before the base generator
    builds previous/current actions. That avoids the earlier issue where the
    villain hand was changed after the line was already generated.
    """
    if target.bet_ratio_range is not None and spot.node == "facing_bet":
        _set_facing_bet_ratio(spot, target.bet_ratio_range, rng)
    if target.raise_multiplier_range is not None and spot.node == "facing_raise":
        _set_facing_raise_multiplier(spot, target.raise_multiplier_range, rng)
    if not _randomize_blueprint_effective_stack(spot, rng):
        return False
    try:
        spot.__post_init__()
    except Exception:
        return False
    return True


def _actual_bet_ratio_vs_street_base(spot: GeneratedSpot) -> float | None:
    if spot.node != "facing_bet" or spot.facing_action.amount is None:
        return None
    base_pot = _current_street_base_pot(spot)
    return round(float(spot.facing_action.amount) / max(base_pot, 1.0), 6)


def _actual_raise_multiplier(spot: GeneratedSpot) -> float | None:
    if spot.node != "facing_raise" or spot.facing_action.amount is None:
        return None
    current_events = _events_for_current_street(spot)
    bet_event = next((event for event in current_events if event.action == "bet" and event.amount is not None), None)
    if bet_event is None or float(bet_event.amount or 0.0) <= 0.0:
        return None
    return round(float(spot.facing_action.amount) / float(bet_event.amount), 6)


def _spot_matches_target(spot: GeneratedSpot, target: BlueprintTarget, predictors: Any) -> bool:
    rng = random.Random(f"blueprint_match:{spot.spot_id}")
    metrics = _bucket_metrics_for_combo(
        combo=tuple(spot.villain_hand),
        board=list(spot.board),
        scenario_id=spot.scenario_id,
        villain_type=spot.villain_type,
        rng=rng,
    )
    actual_bucket = str(metrics["bucket"])
    current_aggressor = derive_blueprint_current_aggressor(spot)

    if target.pure_draw_only and str(predictors.hand_subgroup) not in PURE_DRAW_SUBGROUPS:
        return False
    if target.hand_bucket is not None and actual_bucket != target.hand_bucket:
        return False
    if actual_bucket in set(target.excluded_hand_buckets):
        return False
    if target.min_equity is not None and float(predictors.hand_equity) <= float(target.min_equity):
        return False
    if target.current_aggressor_allowed is not None and current_aggressor not in target.current_aggressor_allowed:
        return False
    if target.current_aggressor_excluded is not None and current_aggressor in target.current_aggressor_excluded:
        return False
    if target.draw_outcome is not None:
        classifier = _classify_river_nut_changing_draw_outcome if target.nut_changing_completion_only else _classify_river_draw_outcome
        if classifier(spot.board) != target.draw_outcome:
            return False
    if target.bet_ratio_range is not None and spot.node == "facing_bet":
        ratio = _actual_bet_ratio_vs_street_base(spot)
        if ratio is None or ratio < target.bet_ratio_range[0] - 1e-9 or ratio > target.bet_ratio_range[1] + 1e-9:
            return False
    if target.raise_multiplier_range is not None and spot.node == "facing_raise":
        multiplier = _actual_raise_multiplier(spot)
        if multiplier is None or multiplier < target.raise_multiplier_range[0] - 1e-9 or multiplier > target.raise_multiplier_range[1] + 1e-9:
            return False
    return True


def _spot_matches_target_fast(spot: GeneratedSpot, target: BlueprintTarget, predictors: Any) -> bool:
    actual_bucket = _quick_bucket_from_subgroup(str(predictors.hand_subgroup))
    current_aggressor = derive_blueprint_current_aggressor(spot)

    if target.pure_draw_only and str(predictors.hand_subgroup) not in PURE_DRAW_SUBGROUPS:
        return False
    if target.hand_bucket is not None and actual_bucket != target.hand_bucket:
        return False
    if actual_bucket in set(target.excluded_hand_buckets):
        return False
    if target.min_equity is not None and float(predictors.hand_equity) <= float(target.min_equity):
        return False
    if target.current_aggressor_allowed is not None and current_aggressor not in target.current_aggressor_allowed:
        return False
    if target.current_aggressor_excluded is not None and current_aggressor in target.current_aggressor_excluded:
        return False
    if target.draw_outcome is not None:
        classifier = _classify_river_nut_changing_draw_outcome if target.nut_changing_completion_only else _classify_river_draw_outcome
        if classifier(spot.board) != target.draw_outcome:
            return False
    if target.bet_ratio_range is not None and spot.node == "facing_bet":
        ratio = _actual_bet_ratio_vs_street_base(spot)
        if ratio is None or ratio < target.bet_ratio_range[0] - 1e-9 or ratio > target.bet_ratio_range[1] + 1e-9:
            return False
    if target.raise_multiplier_range is not None and spot.node == "facing_raise":
        multiplier = _actual_raise_multiplier(spot)
        if multiplier is None or multiplier < target.raise_multiplier_range[0] - 1e-9 or multiplier > target.raise_multiplier_range[1] + 1e-9:
            return False
    return True


def _candidate_generation_args(
    *,
    target: BlueprintTarget,
    rng: random.Random,
    villain_type: str | None,
    scenario_id: str | None,
    fast_hand_filter: bool = False,
) -> dict[str, Any] | None:
    streets = _target_street_options(target)
    selected_street = rng.choice(streets)
    selected_scenario_id = _sample_blueprint_scenario_id(rng, scenario_id)
    selected_villain_type = _sample_blueprint_villain_type(rng, villain_type)
    selected_board = _sample_board_for_target(selected_street, target, rng)
    selected_combo = _select_villain_combo_for_target(
        scenario_id=selected_scenario_id,
        villain_type=selected_villain_type,
        board=selected_board,
        target=target,
        rng=rng,
        fast_bucket_only=fast_hand_filter,
    )
    if selected_combo is None:
        return None

    return {
        "villain_type": selected_villain_type,
        "scenario_id": selected_scenario_id,
        "street": selected_street,
        "node": target.node,
        "villain_hand": list(selected_combo),
        "board": list(selected_board),
    }


def _previous_street_actions_for_current_spot(spot: GeneratedSpot) -> list[PriorActionEvent]:
    return [event for event in spot.prior_actions if event.street != spot.street]


def _current_context_plausibility_score(generator: CalibrationSpotGenerator, spot: GeneratedSpot) -> float:
    """
    Score the mutated current-street context using the same model-aware helper
    the base generator uses for random/active queue spots.

    This is intentionally defensive: if local model artifacts are missing or a
    scorer fails, generation falls back to accepting the structurally valid spot
    rather than crashing the Streamlit labeler.
    """
    scorer = getattr(generator, "_score_current_prefix_candidate", None)
    if scorer is None:
        return 1.0

    try:
        scenario = get_scenario(spot.scenario_id)
        reference_pot = street_start_pot(
            scenario_id=spot.scenario_id,
            prior_actions=spot.prior_actions,
            target_street=spot.street,
        )
        return float(
            scorer(
                scenario=scenario,
                street=spot.street,
                villain_is_ip=bool(spot.villain_is_ip),
                reference_pot=reference_pot,
                villain_hand=tuple(spot.villain_hand),
                board_prefix=list(spot.board),
                villain_type=str(spot.villain_type),
                hero_is_aggressor_preflop=bool(spot.hero_is_aggressor_preflop),
                prior_actions_before_street=_previous_street_actions_for_current_spot(spot),
                current_prefix=_events_for_current_street(spot),
                node=spot.node,
                open_action_type=spot.open_action_type,
                facing_action=spot.facing_action,
                legal_actions=list(spot.legal_actions),
            )
        )
    except Exception:
        return 1.0


def _build_meta(
    *,
    spot: GeneratedSpot,
    predictors: Any,
    blueprint: BlueprintDefinition,
    target: BlueprintTarget,
    batch_id: str,
    fast_bucket: bool = False,
) -> dict[str, Any]:
    if fast_bucket:
        actual_bucket = _quick_bucket_from_subgroup(str(predictors.hand_subgroup))
    else:
        rng = random.Random(f"blueprint_meta:{spot.spot_id}")
        actual_bucket = str(
            _bucket_metrics_for_combo(
                combo=tuple(spot.villain_hand),
                board=list(spot.board),
                scenario_id=spot.scenario_id,
                villain_type=spot.villain_type,
                rng=rng,
            )["bucket"]
        )
    return {
        "queue_source": "blueprint_targeted",
        "queue_batch_id": batch_id,
        "blueprint_id": blueprint.blueprint_id,
        "blueprint_label": blueprint.label,
        "target_hand_bucket": target.hand_bucket,
        "target_node": target.node,
        "target_street": target.street,
        "target_draw_outcome": target.draw_outcome,
        "target_size_band": target.size_band,
        "target_pure_draw_only": target.pure_draw_only,
        "target_nut_changing_completion_only": target.nut_changing_completion_only,
        "target_bet_ratio_range": target.bet_ratio_range,
        "target_raise_multiplier_range": target.raise_multiplier_range,
        "actual_hand_bucket": actual_bucket,
        "actual_hand_equity": round(float(predictors.hand_equity), 6),
        "actual_hand_subgroup": predictors.hand_subgroup,
        "actual_current_aggressor": derive_blueprint_current_aggressor(spot),
        "actual_effective_stack_size": round(float(spot.effective_stack_size), 1),
        "target_effective_stack_range_bb": BLUEPRINT_EFFECTIVE_STACK_RANGE_BB,
        "actual_bet_ratio_vs_street_base": _actual_bet_ratio_vs_street_base(spot),
        "actual_raise_multiplier": _actual_raise_multiplier(spot),
        "actual_draw_outcome": _classify_river_draw_outcome(spot.board),
        "actual_nut_changing_draw_outcome": _classify_river_nut_changing_draw_outcome(spot.board),
    }


def build_blueprint_queue(
    *,
    generator: CalibrationSpotGenerator,
    blueprint_id: str,
    count: int,
    seed: int | None = None,
    villain_type: str | None = None,
    scenario_id: str | None = None,
    max_attempts_per_spot: int = 150,
) -> list[dict[str, Any]]:
    """
    Build a Streamlit-ready queue of generated spots for one targeted blueprint.

    The blueprint layer intentionally sits on top of the existing random generator:
    it fixes the curriculum variables for the selected design and keeps the rest
    of the scenario randomized.
    """
    blueprint = get_blueprint(blueprint_id)
    rng = random.Random(seed)
    batch_id = f"blueprint_{blueprint_id}_{uuid4().hex[:10]}"
    targets = _targets_for_blueprint(blueprint_id, int(count), rng)

    queue: list[dict[str, Any]] = []
    failures: list[BlueprintTarget] = []

    # Blueprint batches may generate dozens of spots at a time. Use the same
    # villain-aware, hand-aware template system as the base generator, but avoid
    # the expensive model-scored reranking loop for every rejection-sampling
    # attempt. The important realism fix is that the final villain hand and board
    # are selected before prior/current actions are generated, so the resulting
    # line is coherent with the displayed hand strength.
    previous_plausibility_setting = getattr(generator, "use_model_plausibility", True)
    generator.use_model_plausibility = False
    try:
        for target in targets:
            found = False
            for _ in range(max_attempts_per_spot):
                generation_args = _candidate_generation_args(
                    target=target,
                    rng=rng,
                    villain_type=villain_type,
                    scenario_id=scenario_id,
                )
                if generation_args is None:
                    continue

                spot = generator.generate_spot(**generation_args)
                if not _apply_target_mutations(spot, target, rng):
                    continue
                try:
                    predictors = derive_predictors(spot)
                except Exception:
                    continue
                if not _spot_matches_target(spot, target, predictors):
                    continue
                plausibility_score = _current_context_plausibility_score(generator, spot)
                if plausibility_score < BLUEPRINT_MIN_PLAUSIBILITY_SCORE:
                    continue
                meta = _build_meta(
                    spot=spot,
                    predictors=predictors,
                    blueprint=blueprint,
                    target=target,
                    batch_id=batch_id,
                )
                meta["plausibility_score"] = plausibility_score
                meta["min_plausibility_score"] = BLUEPRINT_MIN_PLAUSIBILITY_SCORE
                queue.append({"spot": spot, "predictors": predictors, **meta})
                found = True
                break
            if not found:
                failures.append(target)
    finally:
        generator.use_model_plausibility = previous_plausibility_setting

    for item in queue:
        item["blueprint_requested_count"] = int(count)
        item["blueprint_generated_count"] = len(queue)
        item["blueprint_failed_count"] = len(failures)

    return queue


def _scaled_hybrid_blueprint_quotas(total_count: int) -> dict[str, int]:
    requested = max(1, int(total_count))
    default_total = sum(HYBRID_BLUEPRINT_QUOTAS.values())
    if requested == default_total:
        return dict(HYBRID_BLUEPRINT_QUOTAS)

    raw: dict[str, float] = {
        blueprint_id: (quota / default_total) * requested
        for blueprint_id, quota in HYBRID_BLUEPRINT_QUOTAS.items()
    }
    quotas = {blueprint_id: max(1, int(value)) for blueprint_id, value in raw.items()}
    remainder = requested - sum(quotas.values())
    ordered_remainders = sorted(
        HYBRID_BLUEPRINT_ORDER,
        key=lambda blueprint_id: raw[blueprint_id] - int(raw[blueprint_id]),
        reverse=True,
    )
    idx = 0
    while remainder > 0:
        quotas[ordered_remainders[idx % len(ordered_remainders)]] += 1
        remainder -= 1
        idx += 1
    while remainder < 0:
        for blueprint_id in reversed(ordered_remainders):
            if quotas[blueprint_id] > 1:
                quotas[blueprint_id] -= 1
                remainder += 1
                break
        else:
            break
    return quotas


def _generate_blueprint_candidates(
    *,
    generator: CalibrationSpotGenerator,
    blueprint: BlueprintDefinition,
    targets: list[BlueprintTarget],
    batch_id: str,
    rng: random.Random,
    villain_type: str | None,
    scenario_id: str | None,
    max_attempts_per_target: int,
    villain_node_counts: dict[tuple[str, str], int],
    size_bucket_counts: dict[tuple[str, str], int],
    slice_priority_map: dict[tuple[str, str], float],
    spot_priority_map: dict[tuple[str, str, str, str], float],
    prediction_fn: Any = _predict_for_spot,
    use_plausibility_filter: bool = True,
    fast_hand_filter: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    candidates: list[dict[str, Any]] = []
    failures = 0

    for target in targets:
        found = False
        for _ in range(max_attempts_per_target):
            generation_args = _candidate_generation_args(
                target=target,
                rng=rng,
                villain_type=villain_type,
                scenario_id=scenario_id,
                fast_hand_filter=fast_hand_filter,
            )
            if generation_args is None:
                continue

            spot = generator.generate_spot(**generation_args)
            if not _apply_target_mutations(spot, target, rng):
                continue
            try:
                predictors = derive_predictors(spot)
            except Exception:
                continue
            target_matches = (
                _spot_matches_target_fast(spot, target, predictors)
                if fast_hand_filter
                else _spot_matches_target(spot, target, predictors)
            )
            if not target_matches:
                continue
            if use_plausibility_filter:
                plausibility_score = _current_context_plausibility_score(generator, spot)
                if plausibility_score < BLUEPRINT_MIN_PLAUSIBILITY_SCORE:
                    continue
            else:
                plausibility_score = 1.0

            flat_predictors = flatten_predictors_for_model(predictors)
            model_result = prediction_fn(spot, flat_predictors)
            if not model_result.get("action_probs"):
                continue

            meta = _build_meta(
                spot=spot,
                predictors=predictors,
                blueprint=blueprint,
                target=target,
                batch_id=batch_id,
                fast_bucket=fast_hand_filter,
            )
            score_meta = _candidate_score(
                spot=spot,
                predictors=predictors,
                model_result=model_result,
                villain_node_counts=villain_node_counts,
                size_bucket_counts=size_bucket_counts,
                slice_priority_map=slice_priority_map,
                spot_priority_map=spot_priority_map,
            )
            meta.update(score_meta)
            meta["plausibility_score"] = plausibility_score
            meta["min_plausibility_score"] = BLUEPRINT_MIN_PLAUSIBILITY_SCORE if use_plausibility_filter else None
            meta["model_version"] = model_result.get("model_version", "legacy_v1_fast")
            meta["hybrid_fast_scoring"] = not use_plausibility_filter
            candidates.append({
                "spot": spot,
                "predictors": predictors,
                "model_result": model_result,
                **meta,
            })
            found = True
            break
        if not found:
            failures += 1

    return candidates, failures


def _fast_uniform_action_result(spot: GeneratedSpot, flat_predictors: dict[str, object] | None = None) -> dict[str, Any]:
    labels = ["x", "b"] if spot.node == "open_action" else ["f", "c", "r"]
    probability = 1.0 / len(labels)
    probs = [probability for _ in labels]
    result: dict[str, Any] = {
        "action_labels": labels,
        "action_probs": probs,
        "pred_action": labels[0],
        "pred_action_confidence": probability,
        "model_version": "coverage_fast",
    }
    if spot.node == "open_action":
        result["p_x"] = probability
        result["p_b"] = probability
    else:
        result["p_f"] = probability
        result["p_c"] = probability
        result["p_r"] = probability
        result["p_continue"] = probability * 2.0
    return result


def build_hybrid_blueprint_active_queue(
    *,
    db: CalibrationDB,
    generator: CalibrationSpotGenerator,
    count: int = HYBRID_BLUEPRINT_DEFAULT_COUNT,
    seed: int | None = None,
    villain_type: str | None = None,
    scenario_id: str | None = None,
    current_cycle_id: str | None = None,
    pool_multiplier: int = HYBRID_BLUEPRINT_POOL_MULTIPLIER,
    max_attempts_per_target: int = 35,
    fast_scoring: bool = True,
) -> list[dict[str, Any]]:
    """
    Build one large grouped blueprint batch using active-style selection inside
    each blueprint quota.

    The returned queue is grouped by blueprint in HYBRID_BLUEPRINT_ORDER, so all
    selected samples for one blueprint are labeled before moving to the next.

    fast_scoring keeps large Streamlit batches usable: candidates are still
    generated from blueprint constraints, target-matched, coverage-scored, and
    diversity-scored, but skip per-candidate model inference and the expensive
    model plausibility pass. Single-blueprint batches still use the stricter
    plausibility path.
    """
    rng = random.Random(seed)
    quotas = _scaled_hybrid_blueprint_quotas(count)
    batch_id = f"hybrid_blueprint_active_{uuid4().hex[:10]}"
    villain_node_counts, size_bucket_counts = _existing_distribution_coverage_stats(db)
    previous_cycle_id = _find_previous_cycle_summary(current_cycle_id)
    slice_priority_map, spot_priority_map = _load_cycle_priority_maps(previous_cycle_id)

    previous_plausibility_setting = getattr(generator, "use_model_plausibility", True)
    generator.use_model_plausibility = False
    grouped_queue: list[dict[str, Any]] = []

    try:
        for blueprint_index, blueprint_id in enumerate(HYBRID_BLUEPRINT_ORDER, start=1):
            quota = int(quotas.get(blueprint_id, 0))
            if quota <= 0:
                continue
            blueprint = get_blueprint(blueprint_id)
            pool_count = max(quota, quota * max(1, int(pool_multiplier)))
            targets = _targets_for_blueprint(blueprint_id, pool_count, rng)
            candidates, failed_targets = _generate_blueprint_candidates(
                generator=generator,
                blueprint=blueprint,
                targets=targets,
                batch_id=batch_id,
                rng=rng,
                villain_type=villain_type,
                scenario_id=scenario_id,
                max_attempts_per_target=max_attempts_per_target,
                villain_node_counts=villain_node_counts,
                size_bucket_counts=size_bucket_counts,
                slice_priority_map=slice_priority_map,
                spot_priority_map=spot_priority_map,
                prediction_fn=_fast_uniform_action_result if fast_scoring else _predict_for_spot,
                use_plausibility_filter=not fast_scoring,
                fast_hand_filter=fast_scoring,
            )
            selected = _select_diverse_top_candidates(candidates, count=min(quota, len(candidates)))
            for position_in_blueprint, item in enumerate(selected, start=1):
                item["queue_source"] = "hybrid_blueprint_active"
                item["queue_batch_id"] = batch_id
                item["hybrid_blueprint_batch"] = True
                item["hybrid_blueprint_index"] = blueprint_index
                item["hybrid_blueprint_position"] = position_in_blueprint
                item["hybrid_blueprint_quota"] = quota
                item["hybrid_blueprint_pool_count"] = pool_count
                item["hybrid_blueprint_candidate_count"] = len(candidates)
                item["hybrid_blueprint_failed_target_count"] = failed_targets
                item["targeting_cycle_id"] = previous_cycle_id
                item["blueprint_requested_count"] = quota
                item["blueprint_generated_count"] = len(selected)
                item["blueprint_failed_count"] = max(0, quota - len(selected))
            grouped_queue.extend(selected)
    finally:
        generator.use_model_plausibility = previous_plausibility_setting

    for item in grouped_queue:
        item["hybrid_total_requested_count"] = int(count)
        item["hybrid_total_generated_count"] = len(grouped_queue)

    return grouped_queue
