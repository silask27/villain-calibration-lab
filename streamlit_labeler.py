from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path
import random
import sqlite3
import sys
from typing import Dict, List, Tuple

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.all_in_spots import force_facing_all_in, is_facing_all_in
from lab.db import CalibrationDB
from lab.active_queue import build_active_queue
from lab.blueprint_queue import (
    HYBRID_BLUEPRINT_DEFAULT_COUNT,
    HYBRID_BLUEPRINT_POOL_MULTIPLIER,
    build_blueprint_queue,
    build_hybrid_blueprint_active_queue,
    list_blueprints,
)
from lab.contrast_queue import (
    build_contrast_queue,
    get_contrast_batch_type,
    list_contrast_batch_types,
)
from lab.features import derive_predictors
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli
from lab.pot_utils import decision_pot_before_latest_action
from lab.repository import CalibrationRepository
from lab.schemas import GeneratedSpot, new_action_label_from_distribution
from lab.sizing import apply_all_in_threshold
from lab.ui import format_action_events_for_villain_ui, scenario_id_for_villain_ui

st.set_page_config(
    page_title="Villain Calibration Lab",
    page_icon="🂡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PCT_OPTIONS = list(range(0, 101, 5))
SUIT_SYMBOLS = {"h": "♥", "d": "♦", "c": "♣", "s": "♠"}
SUIT_CLASSES = {"h": "heart", "d": "diamond", "c": "club", "s": "spade"}
ACTION_LABELS = {
    "x": "Check",
    "b": "Bet",
    "f": "Fold",
    "c": "Call",
    "r": "Raise",
}


def _pct_key(spot_id: str, action: str) -> str:
    return f"pct::{spot_id}::{action}"


def _size_key(spot_id: str) -> str:
    return f"size::{spot_id}"


def _all_in_key(spot_id: str) -> str:
    return f"all_in::{spot_id}"


@st.cache_resource
def get_repo() -> CalibrationRepository:
    return CalibrationRepository(db=CalibrationDB())


@st.cache_resource
def get_generator() -> CalibrationSpotGenerator:
    return CalibrationSpotGenerator()


def _active_queue_key() -> str:
    return "active_queue"


def _blueprint_queue_key() -> str:
    return "blueprint_queue"


def _contrast_queue_key() -> str:
    return "contrast_queue"


def _counts() -> Tuple[int, int]:
    db_path = PROJECT_ROOT / "data" / "calibration.db"
    with sqlite3.connect(str(db_path)) as con:
        total_spots = int(con.execute("SELECT COUNT(*) FROM spots").fetchone()[0])
        labeled_spots = int(con.execute("SELECT COUNT(DISTINCT spot_id) FROM labels").fetchone()[0])
    return total_spots, labeled_spots


def _scenario_options() -> List[str]:
    return ["Any"] + [scenario.id for scenario in list_scenarios()]

def _villain_profile_label(profile) -> str:
    for attr in ("display_name", "name", "villain_type", "id"):
        value = getattr(profile, attr, None)
        if value:
            return str(value)
    return str(profile)

def _villain_options() -> List[str]:
    return ["Any"] + [_villain_profile_label(profile) for profile in list_villain_profiles()]


def _street_options() -> List[str]:
    return ["Any", "flop", "turn", "river"]


def _node_options() -> List[str]:
    return ["Any", "open_action", "facing_bet", "facing_raise"]


def _blueprint_options() -> List[str]:
    return [blueprint.blueprint_id for blueprint in list_blueprints()]


def _blueprint_label(blueprint_id: str) -> str:
    for blueprint in list_blueprints():
        if blueprint.blueprint_id == blueprint_id:
            return blueprint.label
    return blueprint_id


def _blueprint_description(blueprint_id: str) -> str:
    for blueprint in list_blueprints():
        if blueprint.blueprint_id == blueprint_id:
            return blueprint.description
    return ""


def _contrast_options() -> List[str]:
    return [str(item["contrast_id"]) for item in list_contrast_batch_types()]


def _contrast_label(contrast_id: str) -> str:
    try:
        return str(get_contrast_batch_type(contrast_id)["label"])
    except Exception:
        return contrast_id


def _contrast_default_base_count(contrast_id: str) -> int:
    try:
        return int(get_contrast_batch_type(contrast_id)["default_base_count"])
    except Exception:
        return 25


def _contrast_default_pool_multiplier(contrast_id: str) -> int:
    try:
        return int(get_contrast_batch_type(contrast_id)["default_base_pool_multiplier"])
    except Exception:
        return 3


def _contrast_variant_count(contrast_id: str) -> int:
    try:
        variants = get_contrast_batch_type(contrast_id)["variants"]
    except Exception:
        return 0
    if variants == "villains":
        return len(list_villain_profiles())
    return len(list(variants))


def _reset_contrast_base_count_to_default() -> None:
    contrast_id = str(st.session_state.get("contrast_id", ""))
    st.session_state.contrast_base_count = _contrast_default_base_count(contrast_id)
    st.session_state.contrast_pool_multiplier = _contrast_default_pool_multiplier(contrast_id)


def _human_street(street: str) -> str:
    return street.title()


def _human_node(node: str) -> str:
    return {
        "open_action": "Open Action",
        "facing_bet": "Facing Bet",
        "facing_raise": "Facing Raise",
    }.get(node, node.replace("_", " ").title())


def _human_action(action: str) -> str:
    return ACTION_LABELS.get(action, action)


def _top_action(distribution: Dict[str, float], legal_actions: List[str]) -> str:
    best = legal_actions[0]
    best_value = float(distribution.get(best, 0.0))
    for action in legal_actions[1:]:
        value = float(distribution.get(action, 0.0))
        if value > best_value:
            best = action
            best_value = value
    return best


def _ensure_spot_defaults(spot: GeneratedSpot) -> None:
    legal_actions = list(spot.legal_actions)
    defaults = (
        {legal_actions[0]: 50, legal_actions[1]: 50}
        if len(legal_actions) == 2
        else {
            legal_actions[0]: 35,
            legal_actions[1]: 35,
            legal_actions[2]: 30,
        }
    )

    for action, pct in defaults.items():
        st.session_state.setdefault(_pct_key(spot.spot_id, action), pct)




def _effective_stack_for_size_input(spot: GeneratedSpot) -> float:
    return max(1.0, round(float(spot.effective_stack_size), 1))


def _default_size_for_spot(spot: GeneratedSpot) -> float:
    if spot.node == "open_action":
        raw_size = max(1.0, round(float(spot.pot_size) * 0.5, 1))
    else:
        facing = float(spot.facing_action.amount or 0.0)
        raw_size = max(1.0, round(facing * 2.8, 1))
    adjusted = apply_all_in_threshold(raw_size, spot.effective_stack_size)
    return min(_effective_stack_for_size_input(spot), round(float(adjusted or raw_size), 1))


def _aggressive_size_action_for_spot(spot: GeneratedSpot) -> str | None:
    if spot.node == "open_action":
        return "b"
    if spot.node in {"facing_bet", "facing_raise"}:
        return "r"
    return None


def _aggressive_size_threshold_for_spot(spot: GeneratedSpot) -> float:
    return 0.15 if spot.node == "open_action" else 0.10


def _should_collect_aggressive_size(spot: GeneratedSpot, distribution: Dict[str, float]) -> bool:
    aggressive_action = _aggressive_size_action_for_spot(spot)
    if aggressive_action is None:
        return False
    return float(distribution.get(aggressive_action, 0.0)) >= _aggressive_size_threshold_for_spot(spot)


def _aggressive_size_label_for_spot(spot: GeneratedSpot) -> str:
    threshold = int(_aggressive_size_threshold_for_spot(spot) * 100)
    if spot.node == "open_action":
        return f"Bet size because Bet >= {threshold}%"
    if spot.node == "facing_bet":
        return f"Raise size because Raise >= {threshold}%"
    return f"Reraise size because Reraise >= {threshold}%"


def _normalize_spot_pot(spot: GeneratedSpot) -> None:
    spot.pot_size = decision_pot_before_latest_action(spot)


def _apply_all_in_filter_to_queue(queue: list[dict], *, seed_prefix: str) -> list[dict]:
    if not bool(st.session_state.get("filter_all_in_facing", False)):
        return queue

    filtered: list[dict] = []
    for idx, entry in enumerate(queue):
        spot = entry.get("spot")
        if not isinstance(spot, GeneratedSpot) or spot.node not in {"facing_bet", "facing_raise"}:
            continue

        updated_entry = dict(entry)
        if not is_facing_all_in(spot):
            rng = random.Random(f"{seed_prefix}:{idx}:{spot.spot_id}")
            if not force_facing_all_in(spot, rng=rng):
                continue
        updated_entry["spot"] = spot
        updated_entry["predictors"] = derive_predictors(spot)
        updated_entry["forced_all_in_filter"] = True
        filtered.append(updated_entry)
    return filtered


def _set_current_spot(spot: GeneratedSpot, predictors, queue_meta: dict | None = None) -> None:
    _normalize_spot_pot(spot)
    predictors = derive_predictors(spot)
    st.session_state.current_spot = spot
    st.session_state.current_predictors = predictors
    st.session_state.current_queue_meta = queue_meta or {}
    st.session_state.current_spot_saved = False
    _ensure_spot_defaults(spot)


def _persist_current_spot_if_needed() -> None:
    if "current_spot" not in st.session_state or st.session_state.get("current_spot_saved", False):
        return
    repo = get_repo()
    spot: GeneratedSpot = st.session_state.current_spot
    predictors = st.session_state.current_predictors
    meta = st.session_state.get("current_queue_meta", {}) or {}
    queue_source = meta.get("queue_source")
    if queue_source is None and meta.get("blueprint_id"):
        queue_source = f"blueprint:{meta.get('blueprint_id')}"
    repo.save_spot(
        spot,
        queue_source=queue_source,
        queue_priority=meta.get("queue_priority") or meta.get("candidate_score"),
        queue_batch_id=meta.get("queue_batch_id"),
    )
    repo.save_predictors(spot.spot_id, predictors)
    st.session_state.current_spot_saved = True


def build_active_queue_for_streamlit() -> None:
    generator = get_generator()
    db = CalibrationDB()

    villain_value = st.session_state.get("filter_villain", "Any")
    scenario_value = st.session_state.get("filter_scenario", "Any")
    street_value = st.session_state.get("filter_street", "Any")
    node_value = st.session_state.get("filter_node", "Any")

    count = int(st.session_state.get("active_queue_count", 15))
    pool_size = int(st.session_state.get("active_pool_size", 100))
    seed_raw = st.session_state.get("active_seed")
    seed = None if seed_raw in (None, "", "None") else int(seed_raw)

    queue = build_active_queue(
        db=db,
        generator=generator,
        count=count,
        pool_size=pool_size,
        seed=seed,
        villain_type=None if villain_value == "Any" else villain_value,
        scenario_id=None if scenario_value == "Any" else scenario_value,
        street=None if street_value == "Any" else street_value,
        node=None if node_value == "Any" else node_value,
        current_cycle_id=str(st.session_state.get("current_cycle_id", "")).strip() or None,
        exploration_ratio=float(st.session_state.get("active_exploration_ratio", 0.35)),
    )
    queue = _apply_all_in_filter_to_queue(queue, seed_prefix=f"active_queue:{seed}")
    st.session_state[_active_queue_key()] = queue
    st.session_state.active_queue_built = len(queue)
    st.session_state.active_queue_mode_info = {
        "count": count,
        "pool_size": pool_size,
        "seed": seed,
        "current_cycle_id": str(st.session_state.get("current_cycle_id", "")).strip() or None,
        "exploration_ratio": float(st.session_state.get("active_exploration_ratio", 0.35)),
    }

    st.session_state.current_spot = None
    st.session_state.current_predictors = None
    st.session_state.current_queue_meta = {}
    st.session_state.current_spot_saved = False
    if queue:
        generate_next_spot()


def build_blueprint_queue_for_streamlit() -> None:
    generator = get_generator()
    db = CalibrationDB()

    villain_value = st.session_state.get("filter_villain", "Any")
    scenario_value = st.session_state.get("filter_scenario", "Any")
    use_hybrid = bool(st.session_state.get("blueprint_hybrid_batch", False))
    seed_raw = st.session_state.get("blueprint_seed")
    seed = None if seed_raw in (None, "", "None") else int(seed_raw)

    if use_hybrid:
        count = int(st.session_state.get("blueprint_hybrid_count", HYBRID_BLUEPRINT_DEFAULT_COUNT))
        pool_multiplier = int(st.session_state.get("blueprint_hybrid_pool_multiplier", HYBRID_BLUEPRINT_POOL_MULTIPLIER))
        queue = build_hybrid_blueprint_active_queue(
            db=db,
            generator=generator,
            count=count,
            seed=seed,
            villain_type=None if villain_value == "Any" else villain_value,
            scenario_id=None if scenario_value == "Any" else scenario_value,
            current_cycle_id=str(st.session_state.get("current_cycle_id", "")).strip() or None,
            pool_multiplier=pool_multiplier,
        )
        queue = _apply_all_in_filter_to_queue(queue, seed_prefix=f"hybrid_blueprint:{seed}")
        info = {
            "blueprint_id": "hybrid_blueprint_active",
            "blueprint_label": "Hybrid active blueprint batch",
            "count": count,
            "seed": seed,
            "pool_multiplier": pool_multiplier,
            "hybrid": True,
        }
    else:
        blueprint_id = st.session_state.get("blueprint_id")
        count = int(st.session_state.get("blueprint_count", 25))
        queue = build_blueprint_queue(
            generator=generator,
            blueprint_id=blueprint_id,
            count=count,
            seed=seed,
            villain_type=None if villain_value == "Any" else villain_value,
            scenario_id=None if scenario_value == "Any" else scenario_value,
        )
        queue = _apply_all_in_filter_to_queue(queue, seed_prefix=f"blueprint:{blueprint_id}:{seed}")
        info = {
            "blueprint_id": blueprint_id,
            "blueprint_label": _blueprint_label(blueprint_id),
            "count": count,
            "seed": seed,
            "hybrid": False,
        }

    st.session_state[_blueprint_queue_key()] = queue
    st.session_state.blueprint_queue_built = len(queue)
    st.session_state.blueprint_queue_mode_info = info

    if st.session_state.get("current_spot") is None and queue:
        generate_next_spot()


def build_contrast_queue_for_streamlit() -> None:
    generator = get_generator()
    db = CalibrationDB()

    villain_value = st.session_state.get("filter_villain", "Any")
    scenario_value = st.session_state.get("filter_scenario", "Any")
    street_value = st.session_state.get("filter_street", "Any")
    contrast_id = st.session_state.get("contrast_id")
    base_count = int(st.session_state.get("contrast_base_count", _contrast_default_base_count(str(contrast_id))))
    pool_multiplier = int(
        st.session_state.get(
            "contrast_pool_multiplier",
            _contrast_default_pool_multiplier(str(contrast_id)),
        )
    )
    seed_raw = st.session_state.get("contrast_seed")
    seed = None if seed_raw in (None, "", "None") else int(seed_raw)

    queue = build_contrast_queue(
        db=db,
        generator=generator,
        contrast_id=str(contrast_id),
        base_count=base_count,
        seed=seed,
        villain_type=None if villain_value == "Any" else villain_value,
        scenario_id=None if scenario_value == "Any" else scenario_value,
        street=None if street_value == "Any" else street_value,
        base_pool_multiplier=pool_multiplier,
        current_cycle_id=str(st.session_state.get("current_cycle_id", "")).strip() or None,
    )
    queue = _apply_all_in_filter_to_queue(queue, seed_prefix=f"contrast:{contrast_id}:{seed}")
    variant_counts = Counter(str(entry.get("contrast_variant_label", "NA")) for entry in queue)
    st.session_state[_contrast_queue_key()] = queue
    st.session_state.contrast_queue_built = len(queue)
    st.session_state.contrast_queue_mode_info = {
        "contrast_id": contrast_id,
        "contrast_label": _contrast_label(str(contrast_id)),
        "base_count": base_count,
        "pool_multiplier": pool_multiplier,
        "seed": seed,
        "variant_counts": dict(sorted(variant_counts.items())),
    }

    st.session_state.current_spot = None
    st.session_state.current_predictors = None
    st.session_state.current_queue_meta = {}
    st.session_state.current_spot_saved = False
    if queue:
        generate_next_spot()


def generate_next_spot() -> None:
    generator = get_generator()

    villain_value = st.session_state.get("filter_villain", "Any")
    scenario_value = st.session_state.get("filter_scenario", "Any")
    street_value = st.session_state.get("filter_street", "Any")
    node_value = st.session_state.get("filter_node", "Any")
    collection_mode = st.session_state.get("collection_mode", "Random spot")

    if collection_mode == "Active targeted queue":
        queue = st.session_state.get(_active_queue_key(), [])
        if queue:
            entry = queue.pop(0)
            st.session_state[_active_queue_key()] = queue
            _set_current_spot(
                entry["spot"],
                entry["predictors"],
                queue_meta={
                    "queue_source": "active_targeted",
                    "candidate_score": entry.get("candidate_score"),
                    "entropy": entry.get("uncertainty_entropy"),
                    "top_gap": entry.get("uncertainty_top_gap"),
                    "top_label": entry.get("top_label"),
                    "top_prob": entry.get("top_prob"),
                    "second_label": entry.get("second_label"),
                    "second_prob": entry.get("second_prob"),
                    "size_bucket": entry.get("size_bucket"),
                    "slice_priority_bonus": entry.get("slice_priority_bonus"),
                    "spot_priority_bonus": entry.get("spot_priority_bonus"),
                    "targeting_cycle_id": entry.get("targeting_cycle_id"),
                    "exploration_ratio": entry.get("exploration_ratio"),
                },
            )
            return

        st.session_state.current_spot = None
        st.session_state.current_predictors = None
        st.session_state.current_queue_meta = {}
        st.session_state.current_spot_saved = False
        return

    if collection_mode == "Blueprint targeted scenarios":
        queue = st.session_state.get(_blueprint_queue_key(), [])
        if queue:
            entry = queue.pop(0)
            st.session_state[_blueprint_queue_key()] = queue
            _set_current_spot(
                entry["spot"],
                entry["predictors"],
                queue_meta={
                    "queue_source": entry.get("queue_source", "blueprint_targeted"),
                    "queue_batch_id": entry.get("queue_batch_id"),
                    "blueprint_id": entry.get("blueprint_id"),
                    "blueprint_label": entry.get("blueprint_label"),
                    "target_hand_bucket": entry.get("target_hand_bucket"),
                    "target_node": entry.get("target_node"),
                    "target_street": entry.get("target_street"),
                    "target_draw_outcome": entry.get("target_draw_outcome"),
                    "target_size_band": entry.get("target_size_band"),
                    "target_bet_ratio_range": entry.get("target_bet_ratio_range"),
                    "target_raise_multiplier_range": entry.get("target_raise_multiplier_range"),
                    "actual_hand_bucket": entry.get("actual_hand_bucket"),
                    "actual_hand_equity": entry.get("actual_hand_equity"),
                    "actual_hand_subgroup": entry.get("actual_hand_subgroup"),
                    "actual_current_aggressor": entry.get("actual_current_aggressor"),
                    "actual_bet_ratio_vs_street_base": entry.get("actual_bet_ratio_vs_street_base"),
                    "actual_raise_multiplier": entry.get("actual_raise_multiplier"),
                    "actual_draw_outcome": entry.get("actual_draw_outcome"),
                    "candidate_score": entry.get("candidate_score"),
                    "top_gap": entry.get("uncertainty_top_gap"),
                    "top_label": entry.get("top_label"),
                    "top_prob": entry.get("top_prob"),
                    "second_label": entry.get("second_label"),
                    "second_prob": entry.get("second_prob"),
                    "model_version": entry.get("model_version"),
                    "hybrid_blueprint_batch": entry.get("hybrid_blueprint_batch"),
                    "hybrid_blueprint_index": entry.get("hybrid_blueprint_index"),
                    "hybrid_blueprint_position": entry.get("hybrid_blueprint_position"),
                    "hybrid_blueprint_quota": entry.get("hybrid_blueprint_quota"),
                    "hybrid_total_requested_count": entry.get("hybrid_total_requested_count"),
                    "hybrid_total_generated_count": entry.get("hybrid_total_generated_count"),
                    "blueprint_requested_count": entry.get("blueprint_requested_count"),
                    "blueprint_generated_count": entry.get("blueprint_generated_count"),
                    "blueprint_failed_count": entry.get("blueprint_failed_count"),
                },
            )
            return

        st.session_state.current_spot = None
        st.session_state.current_predictors = None
        st.session_state.current_queue_meta = {}
        st.session_state.current_spot_saved = False
        return

    if collection_mode == "Contrast batches":
        queue = st.session_state.get(_contrast_queue_key(), [])
        if queue:
            entry = queue.pop(0)
            st.session_state[_contrast_queue_key()] = queue
            _set_current_spot(
                entry["spot"],
                entry["predictors"],
                queue_meta={
                    "queue_source": entry.get("queue_source", "contrast_batch"),
                    "queue_batch_id": entry.get("queue_batch_id"),
                    "contrast_id": entry.get("contrast_id"),
                    "contrast_label": entry.get("contrast_label"),
                    "contrast_group_id": entry.get("contrast_group_id"),
                    "contrast_group_index": entry.get("contrast_group_index"),
                    "contrast_variant_index": entry.get("contrast_variant_index"),
                    "contrast_group_size": entry.get("contrast_group_size"),
                    "contrast_variant_label": entry.get("contrast_variant_label"),
                    "contrast_target_value": entry.get("contrast_target_value"),
                    "contrast_base_count": entry.get("contrast_base_count"),
                    "contrast_requested_base_count": entry.get("contrast_requested_base_count"),
                    "contrast_generated_base_count": entry.get("contrast_generated_base_count"),
                    "contrast_total_generated_count": entry.get("contrast_total_generated_count"),
                    "contrast_base_pool_size": entry.get("contrast_base_pool_size"),
                    "contrast_exploration_ratio": entry.get("contrast_exploration_ratio"),
                    "candidate_score": entry.get("base_candidate_score"),
                    "top_label": entry.get("base_top_label"),
                    "top_prob": entry.get("base_top_prob"),
                    "second_label": entry.get("base_second_label"),
                    "second_prob": entry.get("base_second_prob"),
                },
            )
            return

        st.session_state.current_spot = None
        st.session_state.current_predictors = None
        st.session_state.current_queue_meta = {}
        st.session_state.current_spot_saved = False
        return

    force_all_in_filter = bool(st.session_state.get("filter_all_in_facing", False))
    random_node = random.choice(["facing_bet", "facing_raise"]) if force_all_in_filter and node_value == "Any" else None
    spot = generator.generate_spot(
        villain_type=None if villain_value == "Any" else villain_value,
        scenario_id=None if scenario_value == "Any" else scenario_value,
        street=None if street_value == "Any" else street_value,
        node=random_node if random_node is not None else (None if node_value == "Any" else node_value),
    )
    if force_all_in_filter and spot.node in {"facing_bet", "facing_raise"}:
        force_facing_all_in(spot)
    predictors = derive_predictors(spot)
    _set_current_spot(spot, predictors)


def current_distribution(spot: GeneratedSpot) -> Dict[str, float]:
    legal = list(spot.legal_actions)

    if len(legal) == 2:
        a1, a2 = legal
        pct1 = int(st.session_state.get(_pct_key(spot.spot_id, a1), 50))
        pct2 = max(0, 100 - pct1)
        st.session_state[_pct_key(spot.spot_id, a2)] = pct2
        return {a1: pct1 / 100.0, a2: pct2 / 100.0}

    a1, a2, a3 = legal
    pct1 = int(st.session_state.get(_pct_key(spot.spot_id, a1), 35))
    pct2 = int(st.session_state.get(_pct_key(spot.spot_id, a2), 35))

    if pct1 + pct2 > 100:
        pct2 = max(0, 100 - pct1)
        st.session_state[_pct_key(spot.spot_id, a2)] = pct2

    pct3 = max(0, 100 - pct1 - pct2)
    st.session_state[_pct_key(spot.spot_id, a3)] = pct3

    return {
        a1: pct1 / 100.0,
        a2: pct2 / 100.0,
        a3: pct3 / 100.0,
    }


def set_distribution(values: Dict[str, int]) -> None:
    spot: GeneratedSpot = st.session_state.current_spot
    legal = list(spot.legal_actions)
    for action in legal:
        st.session_state[_pct_key(spot.spot_id, action)] = int(values.get(action, 0))


def _apply_two_action_preset(a1: str, a2: str, pct1: int, pct2: int) -> None:
    set_distribution({a1: pct1, a2: pct2})
    st.rerun()


def _apply_three_action_preset(a1: str, a2: str, a3: str, pct1: int, pct2: int, pct3: int) -> None:
    set_distribution({a1: pct1, a2: pct2, a3: pct3})
    st.rerun()


def save_current_label() -> None:
    repo = get_repo()
    _persist_current_spot_if_needed()
    spot: GeneratedSpot = st.session_state.current_spot
    distribution = current_distribution(spot)
    top_action = _top_action(distribution, list(spot.legal_actions))

    size = None
    all_in_selected = False
    if _should_collect_aggressive_size(spot, distribution):
        all_in_selected = bool(st.session_state.get(_all_in_key(spot.spot_id), False))
        requested_size = (
            _effective_stack_for_size_input(spot)
            if all_in_selected
            else round(float(st.session_state.get(_size_key(spot.spot_id), 0.0)), 2)
        )
        size = apply_all_in_threshold(requested_size, spot.effective_stack_size)
        all_in_selected = all_in_selected or (
            size is not None and abs(float(size) - _effective_stack_for_size_input(spot)) < 1e-6
        )

    meta = st.session_state.get("current_queue_meta", {}) or {}
    note = "streamlit_labeler"
    if meta.get("contrast_id"):
        note = (
            f"streamlit_labeler|contrast:{meta.get('contrast_id')}"
            f"|group:{meta.get('contrast_group_index')}"
            f"|variant:{meta.get('contrast_variant_label')}"
            f"|batch:{meta.get('queue_batch_id')}"
        )
    elif meta.get("blueprint_id"):
        note = f"streamlit_labeler|blueprint:{meta.get('blueprint_id')}|batch:{meta.get('queue_batch_id')}"
    elif meta.get("queue_source"):
        note = f"streamlit_labeler|{meta.get('queue_source')}"
    if all_in_selected:
        note = f"{note}|all_in"

    label = new_action_label_from_distribution(
        spot_id=spot.spot_id,
        legal_actions=list(spot.legal_actions),
        action_distribution=distribution,
        size=size,
        note=note,
    )
    repo.save_label(label)

    st.session_state.session_saved = int(st.session_state.get("session_saved", 0)) + 1
    st.session_state.last_saved = {
        "spot_id": spot.spot_id,
        "top_action": label.action,
        "distribution": format_distribution_for_cli(
            label.action_distribution,
            list(spot.legal_actions),
        ),
        "size": "all in" if all_in_selected else size,
    }
    generate_next_spot()


def skip_current_spot() -> None:
    st.session_state.session_skipped = int(st.session_state.get("session_skipped", 0)) + 1
    generate_next_spot()


def ensure_state() -> None:
    st.session_state.setdefault("session_saved", 0)
    st.session_state.setdefault("session_skipped", 0)
    st.session_state.setdefault("filter_villain", "Any")
    st.session_state.setdefault("filter_scenario", "Any")
    st.session_state.setdefault("filter_street", "Any")
    st.session_state.setdefault("filter_node", "Any")
    st.session_state.setdefault("current_cycle_id", "cycle_1")
    st.session_state.setdefault("collection_mode", "Random spot")
    blueprint_options = _blueprint_options()
    st.session_state.setdefault("blueprint_id", blueprint_options[0] if blueprint_options else "")
    st.session_state.setdefault("blueprint_count", 25)
    st.session_state.setdefault("blueprint_hybrid_batch", False)
    st.session_state.setdefault("blueprint_hybrid_count", HYBRID_BLUEPRINT_DEFAULT_COUNT)
    st.session_state.setdefault("blueprint_hybrid_pool_multiplier", HYBRID_BLUEPRINT_POOL_MULTIPLIER)
    st.session_state.setdefault("blueprint_seed", "")
    st.session_state.setdefault(_blueprint_queue_key(), [])
    st.session_state.setdefault("blueprint_queue_built", 0)
    st.session_state.setdefault("blueprint_queue_mode_info", {})
    contrast_options = _contrast_options()
    st.session_state.setdefault("contrast_id", contrast_options[0] if contrast_options else "")
    contrast_id = str(st.session_state.get("contrast_id", ""))
    if st.session_state.get("contrast_defaults_version") != 2:
        st.session_state.contrast_base_count = _contrast_default_base_count(contrast_id)
        st.session_state.contrast_pool_multiplier = _contrast_default_pool_multiplier(contrast_id)
        st.session_state.contrast_defaults_version = 2
    st.session_state.setdefault("contrast_base_count", _contrast_default_base_count(contrast_id))
    st.session_state.setdefault("contrast_pool_multiplier", _contrast_default_pool_multiplier(contrast_id))
    st.session_state.setdefault("contrast_seed", "")
    st.session_state.setdefault(_contrast_queue_key(), [])
    st.session_state.setdefault("contrast_queue_built", 0)
    st.session_state.setdefault("contrast_queue_mode_info", {})
    st.session_state.setdefault("active_queue_count", 15)
    st.session_state.setdefault("active_pool_size", 100)
    st.session_state.setdefault("active_seed", "")
    st.session_state.setdefault("active_exploration_ratio", 0.35)
    st.session_state.setdefault(_active_queue_key(), [])
    st.session_state.setdefault("active_queue_built", 0)
    st.session_state.setdefault("current_queue_meta", {})
    st.session_state.setdefault("current_spot_saved", False)
    if "current_spot" not in st.session_state:
        if st.session_state.get("collection_mode") == "Random spot":
            generate_next_spot()
        else:
            st.session_state.current_spot = None
            st.session_state.current_predictors = None
            st.session_state.current_queue_meta = {}
            st.session_state.current_spot_saved = False


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(18, 36, 74, 0.45), transparent 34%),
                linear-gradient(180deg, #0c1119 0%, #0a0f17 100%);
            color: #f4f7fb;
        }
        [data-testid="stHeader"], footer {visibility: hidden;}
        .block-container {
            max-width: 1500px;
            padding-top: 0.8rem;
            padding-bottom: 0.8rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #111823 0%, #0c121b 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 0.9rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .panel {
            background: linear-gradient(180deg, rgba(10,18,30,0.96) 0%, rgba(11,17,27,0.96) 100%);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            box-shadow: 0 14px 36px rgba(0,0,0,0.24);
        }
        .hero-panel {
            padding: 0.95rem 1.05rem 0.85rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        .eyebrow {
            color: #91a4bc;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 800;
            margin-bottom: 0.12rem;
        }
        .title {
            color: #f7fbff;
            font-size: 2rem;
            line-height: 1.02;
            font-weight: 800;
            margin-bottom: 0.15rem;
        }
        .subtitle {
            color: #b2bfd0;
            font-size: 0.98rem;
            margin-bottom: 0;
        }
        .success-banner {
            margin-top: 0.55rem;
            margin-bottom: 0.7rem;
            border-radius: 14px;
            padding: 0.72rem 0.9rem;
            background: linear-gradient(90deg, rgba(25,108,62,0.42) 0%, rgba(36,84,47,0.54) 100%);
            border: 1px solid rgba(96, 211, 139, 0.28);
            color: #7ff0aa;
            font-weight: 700;
        }
        .info-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.55rem;
            margin-bottom: 0.75rem;
        }
        .info-cell {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 16px;
            padding: 0.75rem 0.85rem;
            min-height: 78px;
        }
        .info-label {
            color: #8ea0b8;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
            margin-bottom: 0.28rem;
        }
        .info-value {
            color: #f4f7fb;
            font-size: 1rem;
            line-height: 1.24;
            font-weight: 760;
            word-break: break-word;
        }
        .detail-box {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 18px;
            padding: 0.9rem;
            margin-top: 0.55rem;
        }
        .detail-label {
            color: #8ea0b8;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }
        .detail-text {
            color: #f4f7fb;
            font-size: 1rem;
            line-height: 1.42;
            font-weight: 650;
        }
        .action-street-box {
            min-height: auto;
            padding: 0.8rem 0.9rem;
        }
        .street-action-row {
            display: grid;
            grid-template-columns: 118px 1fr;
            gap: 0.8rem;
            padding: 0.48rem 0;
            border-top: 1px solid rgba(255,255,255,0.06);
        }
        .street-action-row:first-of-type {
            border-top: none;
            padding-top: 0.1rem;
        }
        .street-action-street {
            color: #8ea0b8;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
        }
        .street-action-text {
            color: #f3f7fb;
            font-size: 0.98rem;
            line-height: 1.45;
            font-weight: 650;
        }
        .cards-label {
            color: #8ea0b8;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
            margin-top: 0.15rem;
            margin-bottom: 0.32rem;
        }
        .cards-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-bottom: 0.6rem;
        }
        .playing-card {
            width: 52px;
            height: 72px;
            border-radius: 11px;
            background: linear-gradient(180deg, #fafbfd 0%, #f2f4f8 100%);
            border: 1px solid rgba(15,23,42,0.14);
            box-shadow: 0 8px 16px rgba(0,0,0,0.2);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            padding: 0.35rem 0.42rem 0.28rem 0.42rem;
        }
        .playing-card-rank {
            font-size: 1.25rem;
            line-height: 1;
            font-weight: 800;
        }
        .playing-card-suit {
            font-size: 1.06rem;
            line-height: 1;
            font-weight: 800;
        }
        .playing-card.heart { color: #e24b5a; }
        .playing-card.diamond { color: #4e7eff; }
        .playing-card.club { color: #2ea56b; }
        .playing-card.spade { color: #1d2430; }
        .section-title {
            color: #f7fbff;
            font-size: 1.05rem;
            font-weight: 800;
            margin-bottom: 0.15rem;
        }
        .section-subtitle {
            color: #aab7c8;
            font-size: 0.94rem;
            margin-bottom: 0.8rem;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.25rem;
            margin-bottom: 0.7rem;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 0.38rem 0.72rem;
            border-radius: 999px;
            background: rgba(46, 71, 117, 0.18);
            border: 1px solid rgba(145, 179, 255, 0.2);
            color: #d8e5ff;
            font-size: 0.92rem;
            font-weight: 700;
        }
        .distribution-preview {
            margin-top: 0.55rem;
            margin-bottom: 0.55rem;
            border-radius: 14px;
            padding: 0.78rem 0.9rem;
            background: rgba(27, 55, 94, 0.34);
            border: 1px solid rgba(133, 177, 255, 0.16);
            color: #dce9ff;
            font-weight: 700;
        }
        .derived-action {
            color: #b6c4d8;
            font-size: 0.95rem;
            margin-bottom: 0.65rem;
        }
        .derived-action strong {
            color: #f7fbff;
        }
        .sidebar-section-title {
            color: #f4f7fb;
            font-size: 1.05rem;
            font-weight: 800;
            margin-top: 0.2rem;
            margin-bottom: 0.6rem;
        }
        .sidebar-spacer {
            height: 0.6rem;
        }
        .sidebar-caption {
            color: #96a7bc;
            font-size: 0.86rem;
            line-height: 1.4;
        }
        .stButton > button {
            border-radius: 14px;
            font-weight: 700;
            border: 1px solid rgba(255,255,255,0.09);
            min-height: 46px;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(180deg, #e85555 0%, #d84848 100%);
            color: white;
            border: none;
        }
        .stButton > button:hover {
            border-color: rgba(255,255,255,0.18);
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 16px;
            padding: 0.7rem 0.85rem;
        }
        div[data-testid="stMetric"] label {
            color: #8ea0b8 !important;
            font-size: 0.75rem !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 700;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            color: #f4f7fb !important;
        }
        .small-note {
            color: #93a5bb;
            font-size: 0.84rem;
            margin-top: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_card(card: str) -> str:
    rank = card[:-1].upper()
    suit = card[-1].lower()
    suit_symbol = SUIT_SYMBOLS.get(suit, "?")
    suit_class = SUIT_CLASSES.get(suit, "spade")
    return (
        f"<div class='playing-card {suit_class}'>"
        f"<div class='playing-card-rank'>{escape(rank)}</div>"
        f"<div class='playing-card-suit'>{escape(suit_symbol)}</div>"
        f"</div>"
    )


def _render_cards(cards: List[str], label: str) -> None:
    cards_html = "".join(_render_card(card) for card in cards)
    st.markdown(
        f"<div class='cards-label'>{escape(label)}</div>"
        f"<div class='cards-row'>{cards_html}</div>",
        unsafe_allow_html=True,
    )


def _is_all_in_facing_spot(spot: GeneratedSpot) -> bool:
    return is_facing_all_in(spot)


def _spot_action_facing_text(spot: GeneratedSpot) -> str:
    current_street_prefix = [event for event in spot.prior_actions if event.street == spot.street]
    prefix_text = format_action_events_for_villain_ui(current_street_prefix)

    if spot.node == "open_action":
        return "we are first to act" if spot.open_action_type == "first_to_act" else "they check"
    if spot.facing_action.kind == "bet":
        if _is_all_in_facing_spot(spot):
            return (
                f"{prefix_text}, facing all-in bet {spot.facing_action.amount}"
                if prefix_text
                else f"facing all-in bet {spot.facing_action.amount}"
            )
        return f"{prefix_text}, facing bet {spot.facing_action.amount}" if prefix_text else f"facing bet {spot.facing_action.amount}"
    if spot.facing_action.kind == "raise":
        if _is_all_in_facing_spot(spot):
            return (
                f"{prefix_text}, facing all-in raise {spot.facing_action.amount}"
                if prefix_text
                else f"facing all-in raise {spot.facing_action.amount}"
            )
        return f"{prefix_text}, facing raise {spot.facing_action.amount}" if prefix_text else f"facing raise {spot.facing_action.amount}"
    return "NA"


def _street_rows_for_action_log(spot: GeneratedSpot) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    ordered_streets = ["flop", "turn", "river"]
    current_street = str(spot.street)

    for street_name in ordered_streets:
        if street_name == current_street:
            continue
        events = [event for event in spot.prior_actions if event.street == street_name]
        if events:
            rows.append((street_name.title(), format_action_events_for_villain_ui(events)))

    rows.append((f"{current_street.title()} / Current", _spot_action_facing_text(spot)))
    return rows


def _render_action_log_panel(spot: GeneratedSpot) -> None:
    rows = _street_rows_for_action_log(spot)
    rows_html = "".join(
        f"<div class='street-action-row'>"
        f"<div class='street-action-street'>{escape(label)}</div>"
        f"<div class='street-action-text'>{escape(text)}</div>"
        f"</div>"
        for label, text in rows
    )
    st.markdown(
        f"<div class='detail-box action-street-box'>"
        f"<div class='detail-label'>Action log</div>"
        f"{rows_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_info_grid(spot: GeneratedSpot) -> None:
    scenario_display = scenario_id_for_villain_ui(spot.scenario_id)
    pot_stack = f"{float(spot.pot_size):.1f} / {float(spot.effective_stack_size):.1f}"
    node_display = _human_node(str(spot.node))
    if _is_all_in_facing_spot(spot):
        node_display = "Facing Bet (All In)" if spot.node == "facing_bet" else "Facing Raise (All In)"

    items = [
        ("Scenario", scenario_display),
        ("Villain", str(spot.villain_type)),
        ("Street", _human_street(str(spot.street))),
        ("Node", node_display),
        ("Pot / Stack", pot_stack),
    ]

    html = "".join(
        f"<div class='info-cell'>"
        f"<div class='info-label'>{escape(label)}</div>"
        f"<div class='info-value'>{escape(value)}</div>"
        f"</div>"
        for label, value in items
    )
    st.markdown(f"<div class='info-grid'>{html}</div>", unsafe_allow_html=True)


def _render_spot_panel(spot: GeneratedSpot) -> None:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    _render_info_grid(spot)

    left_col, right_col = st.columns([0.52, 0.48], gap="small")
    with left_col:
        _render_cards(list(spot.board), "Board")
        _render_cards(list(spot.villain_hand), "Our hand")
    with right_col:
        _render_action_log_panel(spot)

    st.markdown("</div>", unsafe_allow_html=True)


def _render_distribution_panel(spot: GeneratedSpot) -> None:
    legal = list(spot.legal_actions)

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Your distribution</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-subtitle'>Keep it quick: choose a preset or adjust the 5% controls. "
        "Size appears when the aggressive branch is meaningfully present.</div>",
        unsafe_allow_html=True,
    )

    pills_html = "".join(
        f"<span class='pill'>{escape(ACTION_LABELS[a])}</span>"
        for a in legal
    )

    st.markdown("<div class='detail-label'>Allowed responses</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='pill-row'>{pills_html}</div>",
        unsafe_allow_html=True,
    )
    if _is_all_in_facing_spot(spot):
        all_in_kind = "bet" if spot.node == "facing_bet" else "raise"
        st.info(f"Facing all-in {all_in_kind}: only Fold or Call is available.")

    st.markdown("<div class='detail-label'>Quick presets</div>", unsafe_allow_html=True)

    if len(legal) == 2:
        a1, a2 = legal
        preset_defs = [
            ("100 / 0", {a1: 100, a2: 0}),
            ("80 / 20", {a1: 80, a2: 20}),
            ("65 / 35", {a1: 65, a2: 35}),
            ("50 / 50", {a1: 50, a2: 50}),
            ("35 / 65", {a1: 35, a2: 65}),
            ("20 / 80", {a1: 20, a2: 80}),
            ("0 / 100", {a1: 0, a2: 100}),
        ]

        cols = st.columns(len(preset_defs), gap="small")
        for col, (label, values) in zip(cols, preset_defs):
            with col:
                if st.button(label, key=f"preset::{spot.spot_id}::{label}", use_container_width=True):
                    _apply_two_action_preset(a1, a2, values[a1], values[a2])

        st.markdown(f"<div class='detail-label' style='margin-top:0.85rem;'>{ACTION_LABELS[a1]} %</div>", unsafe_allow_html=True)
        st.select_slider(
            label=f"{ACTION_LABELS[a1]} %",
            options=PCT_OPTIONS,
            key=_pct_key(spot.spot_id, a1),
            label_visibility="collapsed",
        )

        pct1 = int(st.session_state.get(_pct_key(spot.spot_id, a1), 50))
        pct2 = 100 - pct1
        st.session_state[_pct_key(spot.spot_id, a2)] = pct2

        distribution = {a1: pct1 / 100.0, a2: pct2 / 100.0}

    else:
        a1, a2, a3 = legal
        preset_defs = [
            ("100 / 0 / 0", {a1: 100, a2: 0, a3: 0}),
            ("80 / 20 / 0", {a1: 80, a2: 20, a3: 0}),
            ("65 / 35 / 0", {a1: 65, a2: 35, a3: 0}),
            ("50 / 50 / 0", {a1: 50, a2: 50, a3: 0}),
            ("35 / 35 / 30", {a1: 35, a2: 35, a3: 30}),
            ("20 / 60 / 20", {a1: 20, a2: 60, a3: 20}),
            ("0 / 65 / 35", {a1: 0, a2: 65, a3: 35}),
            ("0 / 35 / 65", {a1: 0, a2: 35, a3: 65}),
        ]

        cols = st.columns(4, gap="small")
        for idx, (label, values) in enumerate(preset_defs):
            with cols[idx % 4]:
                if st.button(label, key=f"preset::{spot.spot_id}::{label}", use_container_width=True):
                    _apply_three_action_preset(a1, a2, a3, values[a1], values[a2], values[a3])

        st.markdown(f"<div class='detail-label' style='margin-top:0.85rem;'>{ACTION_LABELS[a1]} %</div>", unsafe_allow_html=True)
        st.select_slider(
            label=f"{ACTION_LABELS[a1]} %",
            options=PCT_OPTIONS,
            key=_pct_key(spot.spot_id, a1),
            label_visibility="collapsed",
        )

        pct1 = int(st.session_state.get(_pct_key(spot.spot_id, a1), 35))
        max_pct2 = max(0, 100 - pct1)

        st.markdown(f"<div class='detail-label' style='margin-top:0.65rem;'>{ACTION_LABELS[a2]} %</div>", unsafe_allow_html=True)
        current_pct2 = int(st.session_state.get(_pct_key(spot.spot_id, a2), 35))
        valid_pct2_options = [v for v in PCT_OPTIONS if v <= max_pct2]
        if current_pct2 not in valid_pct2_options:
            current_pct2 = valid_pct2_options[-1] if valid_pct2_options else 0
            st.session_state[_pct_key(spot.spot_id, a2)] = current_pct2

        # Streamlit select_slider can throw a frontend RangeError when the option
        # list collapses to a single value, which happens after presets like
        # 100 / 0 / 0. In that locked state, show the forced value instead of
        # rendering a degenerate slider.
        if len(valid_pct2_options) <= 1:
            current_pct2 = valid_pct2_options[0] if valid_pct2_options else 0
            st.session_state[_pct_key(spot.spot_id, a2)] = current_pct2
            st.caption(f"{ACTION_LABELS[a2]} locked at {current_pct2}% because {ACTION_LABELS[a1]} is {pct1}%.")
        else:
            st.select_slider(
                label=f"{ACTION_LABELS[a2]} %",
                options=valid_pct2_options,
                key=_pct_key(spot.spot_id, a2),
                label_visibility="collapsed",
            )

        pct2 = int(st.session_state.get(_pct_key(spot.spot_id, a2), current_pct2))
        pct3 = max(0, 100 - pct1 - pct2)
        st.session_state[_pct_key(spot.spot_id, a3)] = pct3

        distribution = {
            a1: pct1 / 100.0,
            a2: pct2 / 100.0,
            a3: pct3 / 100.0,
        }

    top_action = _top_action(distribution, legal)

    st.markdown(
        f"<div class='distribution-preview'>{escape(format_distribution_for_cli(distribution, legal))}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='derived-action'>Derived top action: <strong>{escape(_human_action(top_action))}</strong></div>",
        unsafe_allow_html=True,
    )

    if _should_collect_aggressive_size(spot, distribution):
        size_key = _size_key(spot.spot_id)
        all_in_key = _all_in_key(spot.spot_id)
        max_size = _effective_stack_for_size_input(spot)
        st.session_state.setdefault(size_key, _default_size_for_spot(spot))
        if float(st.session_state.get(size_key, 1.0)) > max_size:
            st.session_state[size_key] = max_size

        st.checkbox("All in", key=all_in_key)
        all_in_selected = bool(st.session_state.get(all_in_key, False))
        if all_in_selected:
            st.session_state[size_key] = max_size

        st.number_input(
            _aggressive_size_label_for_spot(spot),
            min_value=1.0,
            max_value=max_size,
            step=0.5,
            value=_default_size_for_spot(spot),
            key=size_key,
            disabled=all_in_selected,
        )
        if all_in_selected:
            st.caption(f"All-in size: {max_size:.1f} BB")

    action_col1, action_col2 = st.columns(2, gap="medium")
    with action_col1:
        st.button("Save & next", use_container_width=True, type="primary", on_click=save_current_label)
    with action_col2:
        st.button("Skip spot", use_container_width=True, on_click=skip_current_spot)

    st.markdown("</div>", unsafe_allow_html=True)


def _render_sidebar() -> None:
    total_spots, labeled_spots = _counts()

    st.sidebar.markdown("<div class='sidebar-section-title'>Session</div>", unsafe_allow_html=True)
    m1, m2 = st.sidebar.columns(2)
    with m1:
        st.metric("Saved", int(st.session_state.get("session_saved", 0)))
    with m2:
        st.metric("Skipped", int(st.session_state.get("session_skipped", 0)))

    st.sidebar.markdown("<div class='sidebar-spacer'></div>", unsafe_allow_html=True)
    st.sidebar.markdown("<div class='sidebar-section-title'>Collection mode</div>", unsafe_allow_html=True)
    st.sidebar.text_input("Current cycle ID", key="current_cycle_id", placeholder="cycle_1")
    st.sidebar.radio(
        "Mode",
        ["Random spot", "Active targeted queue", "Blueprint targeted scenarios", "Contrast batches"],
        key="collection_mode",
        label_visibility="collapsed",
    )

    if st.session_state.get("collection_mode") == "Active targeted queue":
        st.sidebar.number_input("Queue size", min_value=5, max_value=500, step=5, key="active_queue_count")
        st.sidebar.number_input("Candidate pool", min_value=25, max_value=2000, step=25, key="active_pool_size")
        st.sidebar.slider("Exploration share", min_value=0.10, max_value=0.50, step=0.05, key="active_exploration_ratio")
        st.sidebar.text_input("Seed (optional)", key="active_seed", placeholder="blank = random")

    if st.session_state.get("collection_mode") == "Blueprint targeted scenarios":
        st.sidebar.checkbox("Hybrid all-blueprint active batch", key="blueprint_hybrid_batch")
        if st.session_state.get("blueprint_hybrid_batch"):
            st.sidebar.number_input(
                "Hybrid batch count",
                min_value=55,
                max_value=1100,
                value=HYBRID_BLUEPRINT_DEFAULT_COUNT,
                step=55,
                key="blueprint_hybrid_count",
            )
            st.sidebar.number_input(
                "Candidates per sample",
                min_value=1,
                max_value=8,
                value=HYBRID_BLUEPRINT_POOL_MULTIPLIER,
                step=1,
                key="blueprint_hybrid_pool_multiplier",
            )
            st.sidebar.caption(
                "Builds one grouped batch across all 11 blueprints. Use 1-2 candidates/sample for fast 550 batches; 3-4 is higher quality but slower."
            )
        else:
            st.sidebar.selectbox(
                "Blueprint",
                _blueprint_options(),
                key="blueprint_id",
                format_func=_blueprint_label,
            )
            selected_blueprint = st.session_state.get("blueprint_id")
            st.sidebar.caption(_blueprint_description(selected_blueprint))
            st.sidebar.number_input("Batch count", min_value=5, max_value=500, step=5, key="blueprint_count")
        st.sidebar.text_input("Seed (optional)", key="blueprint_seed", placeholder="blank = random")
        st.sidebar.caption("Villain and Scenario filters are respected. Street and Node are controlled by the selected blueprint/batch.")

    if st.session_state.get("collection_mode") == "Contrast batches":
        st.sidebar.selectbox(
            "Contrast batch",
            _contrast_options(),
            key="contrast_id",
            format_func=_contrast_label,
            on_change=_reset_contrast_base_count_to_default,
        )
        selected_contrast = str(st.session_state.get("contrast_id", ""))
        variants = _contrast_variant_count(selected_contrast)
        st.sidebar.number_input(
            "Base spots",
            min_value=1,
            max_value=200,
            step=1,
            key="contrast_base_count",
        )
        st.sidebar.number_input(
            "Candidates per base spot",
            min_value=1,
            max_value=12,
            step=1,
            key="contrast_pool_multiplier",
        )
        base_count = int(st.session_state.get("contrast_base_count", 0))
        st.sidebar.text_input("Seed (optional)", key="contrast_seed", placeholder="blank = random")
        st.sidebar.caption(
            f"Builds {base_count} active-selected base spots x {variants} variants = {base_count * variants} labels. "
            "Scenario and Street filters are respected. Node is controlled by the contrast batch. "
            "Villain comparison batches still include every villain as variants."
        )

    st.sidebar.markdown("<div class='sidebar-spacer'></div>", unsafe_allow_html=True)
    st.sidebar.markdown("<div class='sidebar-section-title'>Filters</div>", unsafe_allow_html=True)
    st.sidebar.selectbox("Villain", _villain_options(), key="filter_villain")
    st.sidebar.selectbox("Scenario", _scenario_options(), key="filter_scenario", format_func=lambda x: "Any" if x == "Any" else scenario_id_for_villain_ui(x))
    st.sidebar.selectbox("Street", _street_options(), key="filter_street", format_func=lambda x: "Any" if x == "Any" else _human_street(x))
    st.sidebar.selectbox("Node", _node_options(), key="filter_node", format_func=lambda x: "Any" if x == "Any" else _human_node(x))
    st.sidebar.checkbox("All-in facing spots", key="filter_all_in_facing")

    btn1, btn2 = st.sidebar.columns(2)
    with btn1:
        mode = st.session_state.get("collection_mode")
        if mode == "Active targeted queue":
            st.button("Build queue", use_container_width=True, on_click=build_active_queue_for_streamlit)
        elif mode == "Blueprint targeted scenarios":
            st.button("Build batch", use_container_width=True, on_click=build_blueprint_queue_for_streamlit)
        elif mode == "Contrast batches":
            st.button("Build contrast batch", use_container_width=True, on_click=build_contrast_queue_for_streamlit)
        else:
            st.button("New spot", use_container_width=True, on_click=generate_next_spot)
    with btn2:
        st.button("Skip", use_container_width=True, on_click=skip_current_spot)

    st.sidebar.markdown("<div class='sidebar-spacer'></div>", unsafe_allow_html=True)
    st.sidebar.metric("Total spots", total_spots)
    st.sidebar.metric("Labeled spots", labeled_spots)

    mode = st.session_state.get("collection_mode")
    if mode == "Active targeted queue":
        queue = st.session_state.get(_active_queue_key(), [])
        built = int(st.session_state.get("active_queue_built", 0))
        st.sidebar.metric("Queue remaining", len(queue))
        st.sidebar.metric("Queue built", built)
        current_cycle_id = str(st.session_state.get("current_cycle_id", "")).strip()
        if current_cycle_id in {"", "cycle_1"}:
            st.sidebar.info("Cycle 1 should mostly use Random spot. Active queue becomes more useful from cycle_2 onward.")
        meta = st.session_state.get("current_queue_meta", {}) or {}
        if meta:
            st.sidebar.markdown("<div class='sidebar-section-title'>Current target</div>", unsafe_allow_html=True)
            st.sidebar.caption(
                f"score={meta.get('candidate_score', 0):.4f} | top_gap={meta.get('top_gap', 0):.4f} | "
                f"top_two={meta.get('top_label', 'NA')} {meta.get('top_prob', 0):.4f} vs {meta.get('second_label', 'NA')} {meta.get('second_prob', 0):.4f}"
            )
            if meta.get("targeting_cycle_id"):
                st.sidebar.caption(
                    f"guided by {meta.get('targeting_cycle_id')} | slice_bonus={meta.get('slice_priority_bonus', 0):.3f} | "
                    f"spot_bonus={meta.get('spot_priority_bonus', 0):.3f} | exploration={meta.get('exploration_ratio', 0):.2f}"
                )
        st.sidebar.markdown(
            "<div class='small-note'>Active mode now passes Current cycle ID and Exploration share into the active queue builder. Use it mainly for weak slices after benchmark/eval cycles.</div>",
            unsafe_allow_html=True,
        )
    elif mode == "Blueprint targeted scenarios":
        queue = st.session_state.get(_blueprint_queue_key(), [])
        built = int(st.session_state.get("blueprint_queue_built", 0))
        info = st.session_state.get("blueprint_queue_mode_info", {}) or {}
        st.sidebar.metric("Batch remaining", len(queue))
        st.sidebar.metric("Batch built", built)
        if info:
            st.sidebar.caption(f"Last batch: {info.get('blueprint_label', 'NA')} | requested={info.get('count', 'NA')} | seed={info.get('seed', 'random')}")
        meta = st.session_state.get("current_queue_meta", {}) or {}
        if meta:
            st.sidebar.markdown("<div class='sidebar-section-title'>Current blueprint target</div>", unsafe_allow_html=True)
            if meta.get("hybrid_blueprint_batch"):
                st.sidebar.caption(
                    f"Hybrid block {meta.get('hybrid_blueprint_index', 'NA')} | "
                    f"{meta.get('hybrid_blueprint_position', 'NA')} / {meta.get('hybrid_blueprint_quota', 'NA')} in this blueprint | "
                    f"total built {meta.get('hybrid_total_generated_count', 'NA')} / {meta.get('hybrid_total_requested_count', 'NA')}"
                )
                if meta.get("candidate_score") is not None:
                    st.sidebar.caption(
                        f"active score={float(meta.get('candidate_score') or 0):.4f} | "
                        f"top_gap={float(meta.get('top_gap') or 0):.4f} | "
                        f"model={meta.get('model_version', 'NA')}"
                    )
            target_bits = []
            for key, label in [
                ("target_hand_bucket", "bucket"),
                ("target_node", "node"),
                ("target_street", "street"),
                ("target_draw_outcome", "draw"),
                ("target_size_band", "size"),
            ]:
                if meta.get(key):
                    target_bits.append(f"{label}={meta.get(key)}")
            if target_bits:
                st.sidebar.caption("Target: " + " | ".join(target_bits))
            actual_bits = [
                f"actual_bucket={meta.get('actual_hand_bucket', 'NA')}",
                f"equity={float(meta.get('actual_hand_equity') or 0):.3f}",
                f"aggr={meta.get('actual_current_aggressor', 'NA')}",
            ]
            if meta.get("actual_bet_ratio_vs_street_base") is not None:
                actual_bits.append(f"bet={float(meta.get('actual_bet_ratio_vs_street_base')):.2f}x pot")
            if meta.get("actual_raise_multiplier") is not None:
                actual_bits.append(f"raise={float(meta.get('actual_raise_multiplier')):.2f}x")
            if meta.get("actual_draw_outcome"):
                actual_bits.append(f"river_draw={meta.get('actual_draw_outcome')}")
            st.sidebar.caption("Actual: " + " | ".join(actual_bits))
            failed = int(meta.get("blueprint_failed_count") or 0)
            if failed > 0:
                st.sidebar.warning(f"This batch could not fill {failed} requested target(s). Try a larger count, no filters, or a different seed.")
        st.sidebar.markdown(
            "<div class='small-note'>Blueprint mode fixes the curriculum variables and randomizes the rest, so you get targeted volume without manually creating every spot.</div>",
            unsafe_allow_html=True,
        )
    elif mode == "Contrast batches":
        queue = st.session_state.get(_contrast_queue_key(), [])
        built = int(st.session_state.get("contrast_queue_built", 0))
        info = st.session_state.get("contrast_queue_mode_info", {}) or {}
        st.sidebar.metric("Batch remaining", len(queue))
        st.sidebar.metric("Batch built", built)
        if info:
            st.sidebar.caption(
                f"Last batch: {info.get('contrast_label', 'NA')} | base={info.get('base_count', 'NA')} | "
                f"seed={info.get('seed', 'random')}"
            )
            variant_counts = info.get("variant_counts") or {}
            if variant_counts:
                st.sidebar.caption(
                    "Variants: "
                    + " | ".join(f"{label}={count}" for label, count in variant_counts.items())
                )
                if info.get("contrast_id") == "facing_raise_size_ladder" and int(variant_counts.get("all-in", 0)) <= 0:
                    st.sidebar.warning("This facing-raise ladder batch has no all-in variants. Rebuild the batch after restarting Streamlit.")
        meta = st.session_state.get("current_queue_meta", {}) or {}
        if meta:
            st.sidebar.markdown("<div class='sidebar-section-title'>Current contrast target</div>", unsafe_allow_html=True)
            st.sidebar.caption(
                f"{meta.get('contrast_label', 'NA')} | base spot {meta.get('contrast_group_index', 'NA')} / "
                f"{meta.get('contrast_generated_base_count', 'NA')} | variant "
                f"{meta.get('contrast_variant_index', 'NA')} / {meta.get('contrast_group_size', 'NA')}"
            )
            st.sidebar.caption(
                f"Changed variable: {meta.get('contrast_variant_label', 'NA')} | "
                f"target={meta.get('contrast_target_value', 'NA')}"
            )
            if meta.get("candidate_score") is not None:
                st.sidebar.caption(
                    f"active score={float(meta.get('candidate_score') or 0):.4f} | "
                    f"top_two={meta.get('top_label', 'NA')} {float(meta.get('top_prob') or 0):.3f} vs "
                    f"{meta.get('second_label', 'NA')} {float(meta.get('second_prob') or 0):.3f}"
                )
            st.sidebar.caption(
                f"total built {meta.get('contrast_total_generated_count', 'NA')} | "
                f"base pool {meta.get('contrast_base_pool_size', 'NA')} | "
                f"exploration={float(meta.get('contrast_exploration_ratio') or 0):.2f}"
            )
        st.sidebar.markdown(
            "<div class='small-note'>Contrast mode uses the active queue to pick meaningful base spots, then shows all variants from that base spot before moving on.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            "<div class='small-note'>Random mode gives you standard bulk labeling with your current filters.</div>",
            unsafe_allow_html=True,
        )


def _render_hero() -> None:

    st.markdown("<div class='panel hero-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Local labeling UI</div>", unsafe_allow_html=True)
    st.markdown("<div class='title'>Villain Calibration Lab</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Clean spot review, fast 5% distribution entry, and active-targeted queue labeling inside Streamlit.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    last_saved = st.session_state.get("last_saved")
    if last_saved:
        size_text = f" | size {last_saved['size']}" if last_saved["size"] is not None else ""
        st.markdown(
            "<div class='success-banner'>"
            f"Saved • {escape(_human_action(last_saved['top_action']))} • "
            f"{escape(last_saved['distribution'])}{escape(size_text)}"
            "</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_css()
    ensure_state()
    _render_sidebar()
    _render_hero()

    spot = st.session_state.get("current_spot")

    if spot is None:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>No spot loaded yet</div>", unsafe_allow_html=True)
        mode = st.session_state.get("collection_mode")
        if mode == "Active targeted queue":
            st.markdown(
                "<div class='section-subtitle'>Click <strong>Build queue</strong> in the sidebar to generate the next targeted batch. "
                "For cycle_1, prefer <strong>Random spot</strong> for broad base coverage.</div>",
                unsafe_allow_html=True,
            )
        elif mode == "Blueprint targeted scenarios":
            st.markdown(
                "<div class='section-subtitle'>Choose a blueprint, specify a batch count, then click <strong>Build batch</strong> in the sidebar. "
                "The batch will enforce the blueprint variables and randomize the rest.</div>",
                unsafe_allow_html=True,
            )
        elif mode == "Contrast batches":
            st.markdown(
                "<div class='section-subtitle'>Choose a contrast batch, then click <strong>Build contrast batch</strong> in the sidebar. "
                "The batch uses active queue logic to choose base spots and then varies one key input at a time.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='section-subtitle'>Click <strong>New spot</strong> in the sidebar to load a random spot.</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    _normalize_spot_pot(spot)
    st.session_state.current_predictors = derive_predictors(spot)

    left, right = st.columns([1.12, 0.92], gap="small")
    with left:
        _render_spot_panel(spot)
    with right:
        _render_distribution_panel(spot)


if __name__ == "__main__":
    main()
