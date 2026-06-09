from __future__ import annotations

from copy import deepcopy
import random
from typing import Any
from uuid import uuid4

from api.app.data.villain_profiles import list_villain_profiles
from lab.active_queue import build_active_queue
from lab.db import CalibrationDB
from lab.features import derive_predictors
from lab.generator import CalibrationSpotGenerator
from lab.pot_utils import (
    decision_pot_before_latest_action,
    latest_facing_event_index,
    previous_bet_before_facing_raise,
)
from lab.schemas import FacingAction, GeneratedSpot, utc_now_iso


CONTRAST_BATCH_TYPES: dict[str, dict[str, object]] = {
    "facing_bet_size_ladder": {
        "label": "Facing-bet size ladder",
        "node": "facing_bet",
        "default_base_count": 50,
        "default_base_pool_multiplier": 3,
        "variants": ["27%", "60%", "120%", "250%"],
    },
    "facing_raise_size_ladder": {
        "label": "Facing-raise size ladder",
        "node": "facing_raise",
        "default_base_count": 40,
        "default_base_pool_multiplier": 4,
        "variants": ["2x", "3.5x", "6x", "all-in"],
    },
    "open_action_villain_comparison": {
        "label": "Open-action villain comparison",
        "node": "open_action",
        "default_base_count": 30,
        "default_base_pool_multiplier": 3,
        "variants": "villains",
    },
    "facing_bet_villain_comparison": {
        "label": "Facing-bet villain comparison",
        "node": "facing_bet",
        "default_base_count": 20,
        "default_base_pool_multiplier": 3,
        "variants": "villains",
    },
}

FACING_BET_SIZE_RATIOS: tuple[float, ...] = (0.27, 0.60, 1.20, 2.50)
FACING_RAISE_MULTIPLES: tuple[float, ...] = (2.00, 3.50, 6.00)
FACING_RAISE_ALL_IN_MULTIPLE_RANGE: tuple[float, float] = (4.00, 8.00)


def list_contrast_batch_types() -> list[dict[str, object]]:
    return [
        {"contrast_id": contrast_id, **payload}
        for contrast_id, payload in CONTRAST_BATCH_TYPES.items()
    ]


def get_contrast_batch_type(contrast_id: str) -> dict[str, object]:
    if contrast_id not in CONTRAST_BATCH_TYPES:
        raise ValueError(f"Unknown contrast batch type: {contrast_id}")
    return {"contrast_id": contrast_id, **CONTRAST_BATCH_TYPES[contrast_id]}


def _villain_names() -> list[str]:
    return [profile.meta.display_name for profile in list_villain_profiles()]


def _clone_spot(spot: GeneratedSpot) -> GeneratedSpot:
    cloned = deepcopy(spot)
    cloned.spot_id = str(uuid4())
    cloned.created_at = utc_now_iso()
    return cloned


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


def _normalize_spot_pot(spot: GeneratedSpot) -> None:
    spot.pot_size = decision_pot_before_latest_action(spot)


def _ensure_stack_covers(spot: GeneratedSpot, amount: float, *, buffer: float = 1.15) -> None:
    required = max(1.0, round(float(amount) * buffer, 1))
    if float(spot.effective_stack_size) < required:
        spot.effective_stack_size = required


def _variant_entry(
    *,
    base_entry: dict[str, Any],
    spot: GeneratedSpot,
    batch_id: str,
    contrast_id: str,
    contrast_label: str,
    group_index: int,
    variant_index: int,
    group_size: int,
    variant_label: str,
    target_value: float | str,
    base_count: int,
) -> dict[str, Any] | None:
    try:
        _normalize_spot_pot(spot)
        spot.__post_init__()
        predictors = derive_predictors(spot)
    except Exception:
        return None

    return {
        "spot": spot,
        "predictors": predictors,
        "queue_source": "contrast_batch",
        "queue_batch_id": batch_id,
        "contrast_id": contrast_id,
        "contrast_label": contrast_label,
        "contrast_group_id": f"{batch_id}:{group_index:04d}",
        "contrast_group_index": group_index,
        "contrast_variant_index": variant_index,
        "contrast_group_size": group_size,
        "contrast_variant_label": variant_label,
        "contrast_target_value": target_value,
        "contrast_base_count": base_count,
        "base_candidate_score": base_entry.get("candidate_score"),
        "base_top_label": base_entry.get("top_label"),
        "base_top_prob": base_entry.get("top_prob"),
        "base_second_label": base_entry.get("second_label"),
        "base_second_prob": base_entry.get("second_prob"),
    }


def _facing_bet_size_ladder_entries(
    *,
    base_entry: dict[str, Any],
    batch_id: str,
    group_index: int,
    base_count: int,
) -> list[dict[str, Any]]:
    base_spot = base_entry["spot"]
    decision_pot = decision_pot_before_latest_action(base_spot)
    max_amount = max(decision_pot * max(FACING_BET_SIZE_RATIOS), float(base_spot.facing_action.amount or 0.0))
    entries: list[dict[str, Any]] = []
    for idx, ratio in enumerate(FACING_BET_SIZE_RATIOS, start=1):
        spot = _clone_spot(base_spot)
        _ensure_stack_covers(spot, max_amount)
        amount = round(decision_pot * ratio, 1)
        if not _set_latest_facing_amount(spot, amount):
            continue
        entry = _variant_entry(
            base_entry=base_entry,
            spot=spot,
            batch_id=batch_id,
            contrast_id="facing_bet_size_ladder",
            contrast_label=str(CONTRAST_BATCH_TYPES["facing_bet_size_ladder"]["label"]),
            group_index=group_index,
            variant_index=idx,
            group_size=len(FACING_BET_SIZE_RATIOS),
            variant_label=f"{int(round(ratio * 100))}% pot",
            target_value=ratio,
            base_count=base_count,
        )
        if entry is not None:
            entries.append(entry)
    return entries


def _facing_raise_size_ladder_entries(
    *,
    base_entry: dict[str, Any],
    batch_id: str,
    group_index: int,
    base_count: int,
) -> list[dict[str, Any]]:
    base_spot = base_entry["spot"]
    previous_bet = previous_bet_before_facing_raise(base_spot)
    if previous_bet <= 0.0:
        return []
    max_non_all_in = previous_bet * max(FACING_RAISE_MULTIPLES)
    group_size = len(FACING_RAISE_MULTIPLES) + 1
    entries: list[dict[str, Any]] = []
    for idx, multiple in enumerate(FACING_RAISE_MULTIPLES, start=1):
        spot = _clone_spot(base_spot)
        _ensure_stack_covers(spot, max_non_all_in)
        amount = round(previous_bet * multiple, 1)
        if not _set_latest_facing_amount(spot, amount):
            continue
        entry = _variant_entry(
            base_entry=base_entry,
            spot=spot,
            batch_id=batch_id,
            contrast_id="facing_raise_size_ladder",
            contrast_label=str(CONTRAST_BATCH_TYPES["facing_raise_size_ladder"]["label"]),
            group_index=group_index,
            variant_index=idx,
            group_size=group_size,
            variant_label=f"{multiple:g}x",
            target_value=multiple,
            base_count=base_count,
        )
        if entry is not None:
            entries.append(entry)

    all_in_rng = random.Random(f"facing_raise_all_in:{batch_id}:{group_index}:{base_spot.spot_id}")
    all_in_multiple = round(all_in_rng.uniform(*FACING_RAISE_ALL_IN_MULTIPLE_RANGE), 2)
    all_in_spot = _clone_spot(base_spot)
    all_in_amount = round(previous_bet * all_in_multiple, 1)
    all_in_spot.effective_stack_size = max(1.0, all_in_amount)
    all_in_spot.legal_actions = ["f", "c"]
    if _set_latest_facing_amount(all_in_spot, all_in_amount):
        entry = _variant_entry(
            base_entry=base_entry,
            spot=all_in_spot,
            batch_id=batch_id,
            contrast_id="facing_raise_size_ladder",
            contrast_label=str(CONTRAST_BATCH_TYPES["facing_raise_size_ladder"]["label"]),
            group_index=group_index,
            variant_index=len(FACING_RAISE_MULTIPLES) + 1,
            group_size=group_size,
            variant_label="all-in",
            target_value=f"all-in:{all_in_multiple:g}x",
            base_count=base_count,
        )
        if entry is not None:
            entries.append(entry)
    return entries


def _villain_comparison_entries(
    *,
    base_entry: dict[str, Any],
    batch_id: str,
    contrast_id: str,
    group_index: int,
    base_count: int,
) -> list[dict[str, Any]]:
    label = str(CONTRAST_BATCH_TYPES[contrast_id]["label"])
    villains = _villain_names()
    entries: list[dict[str, Any]] = []
    for idx, villain in enumerate(villains, start=1):
        spot = _clone_spot(base_entry["spot"])
        spot.villain_type = villain
        entry = _variant_entry(
            base_entry=base_entry,
            spot=spot,
            batch_id=batch_id,
            contrast_id=contrast_id,
            contrast_label=label,
            group_index=group_index,
            variant_index=idx,
            group_size=len(villains),
            variant_label=villain,
            target_value=villain,
            base_count=base_count,
        )
        if entry is not None:
            entries.append(entry)
    return entries


def build_contrast_queue(
    *,
    db: CalibrationDB,
    generator: CalibrationSpotGenerator,
    contrast_id: str,
    base_count: int | None = None,
    seed: int | None = None,
    villain_type: str | None = None,
    scenario_id: str | None = None,
    street: str | None = None,
    base_pool_multiplier: int = 6,
    exploration_ratio: float = 0.20,
    current_cycle_id: str | None = None,
) -> list[dict[str, Any]]:
    spec = get_contrast_batch_type(contrast_id)
    node = str(spec["node"])
    resolved_base_count = int(base_count or spec["default_base_count"])
    batch_id = f"contrast_{contrast_id}_{uuid4().hex[:10]}"
    base_pool_size = max(resolved_base_count, resolved_base_count * max(1, int(base_pool_multiplier)))

    base_queue = build_active_queue(
        db=db,
        generator=generator,
        count=resolved_base_count,
        pool_size=base_pool_size,
        seed=seed,
        villain_type=villain_type,
        scenario_id=scenario_id,
        street=street,
        node=node,
        current_cycle_id=current_cycle_id,
        exploration_ratio=exploration_ratio,
    )

    queue: list[dict[str, Any]] = []
    for group_index, base_entry in enumerate(base_queue, start=1):
        if contrast_id == "facing_bet_size_ladder":
            group = _facing_bet_size_ladder_entries(
                base_entry=base_entry,
                batch_id=batch_id,
                group_index=group_index,
                base_count=resolved_base_count,
            )
        elif contrast_id == "facing_raise_size_ladder":
            group = _facing_raise_size_ladder_entries(
                base_entry=base_entry,
                batch_id=batch_id,
                group_index=group_index,
                base_count=resolved_base_count,
            )
        elif contrast_id in {"open_action_villain_comparison", "facing_bet_villain_comparison"}:
            group = _villain_comparison_entries(
                base_entry=base_entry,
                batch_id=batch_id,
                contrast_id=contrast_id,
                group_index=group_index,
                base_count=resolved_base_count,
            )
        else:
            group = []
        queue.extend(group)

    for item in queue:
        item["contrast_requested_base_count"] = resolved_base_count
        item["contrast_generated_base_count"] = len(base_queue)
        item["contrast_total_generated_count"] = len(queue)
        item["contrast_base_pool_size"] = base_pool_size
        item["contrast_exploration_ratio"] = exploration_ratio

    return queue
