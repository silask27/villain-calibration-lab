# File: scripts/generate_priority_batch.py
# Purpose: Generate a prioritized unlabeled queue by scoring a large candidate
# pool with the current trained models, then saving only the highest-value spots.
#
# This version adds a data-gap-focused strategy that emphasizes:
# - low sample / under-covered slices
# - modest model uncertainty
# - avoiding near-coinflip spots
# - preserving some aggression / size-bin coverage

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.db import CalibrationDB, from_json
from lab.features import derive_predictors, flatten_predictors_for_model
from lab.generator import CalibrationSpotGenerator
from lab.model_inference import (
    ensure_required_action_artifacts_exist,
    extract_action_probabilities,
    predict_for_spot,
)
from lab.repository import CalibrationRepository

DEFAULT_SAVE_COUNT = 250
DEFAULT_CANDIDATE_POOL = 5000
PRIORITY_QUEUE_SOURCE = "priority"


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass(slots=True)
class CoverageTargets:
    villain_target: float
    street_target: float
    node_target: float
    scenario_target: float
    node_villain_target: float
    node_street_target: float
    node_villain_street_target: float
    node_scenario_target: float
    size_bin_targets_by_node: dict[str, dict[str, float]]


@dataclass(slots=True)
class CandidateScore:
    priority: float
    uncertainty: float
    confidence_window: float
    coinflip_penalty: float
    coverage_debt: float
    aggression_bonus: float
    size_bin_bonus: float


@dataclass(slots=True)
class CandidateRow:
    spot: object
    predictors: object
    model_result: dict[str, object]
    action_probs: dict[str, float]
    score: CandidateScore
    facing_size_bin: str


def _build_schedule(values: list[str], count: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _deficit_score(current_count: int, target_count: float) -> float:
    if target_count <= 0:
        return 0.0
    return max(0.0, (float(target_count) - float(current_count)) / float(target_count))


def _facing_size_bin_from_pct(value: float) -> str:
    if value <= 0.33:
        return "xs"
    if value <= 0.66:
        return "sm"
    if value <= 1.00:
        return "md"
    if value <= 1.50:
        return "lg"
    return "ob"


def _compute_coverage_targets(
    *,
    total_labeled_rows: int,
    villains: list[str],
    streets: list[str],
    nodes: list[str],
    scenarios: list[str],
) -> CoverageTargets:
    size_bins = ["xs", "sm", "md", "lg", "ob"]
    return CoverageTargets(
        villain_target=(total_labeled_rows / max(1, len(villains))),
        street_target=(total_labeled_rows / max(1, len(streets))),
        node_target=(total_labeled_rows / max(1, len(nodes))),
        scenario_target=(total_labeled_rows / max(1, len(scenarios))),
        node_villain_target=(total_labeled_rows / max(1, len(nodes) * len(villains))),
        node_street_target=(total_labeled_rows / max(1, len(nodes) * len(streets))),
        node_villain_street_target=(
            total_labeled_rows / max(1, len(nodes) * len(villains) * len(streets))
        ),
        node_scenario_target=(total_labeled_rows / max(1, len(nodes) * len(scenarios))),
        size_bin_targets_by_node={
            node: {
                size_bin: (total_labeled_rows / max(1, len(nodes) * len(size_bins)))
                for size_bin in size_bins
            }
            for node in nodes
            if node != "open_action"
        },
    )


def _load_labeled_coverage(
    db: CalibrationDB,
    *,
    allowed_villains: set[str],
    allowed_streets: set[str],
    allowed_nodes: set[str],
    allowed_scenarios: set[str],
) -> dict[str, Counter]:
    villain_counts: Counter[str] = Counter()
    street_counts: Counter[str] = Counter()
    node_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    node_villain_counts: Counter[tuple[str, str]] = Counter()
    node_street_counts: Counter[tuple[str, str]] = Counter()
    node_villain_street_counts: Counter[tuple[str, str, str]] = Counter()
    node_scenario_counts: Counter[tuple[str, str]] = Counter()
    size_bin_counts: dict[str, Counter[str]] = {
        node: Counter() for node in allowed_nodes if node != "open_action"
    }
    total_labeled_rows = 0

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT villain_type, scenario_id, street, node, predictors_json
            FROM spots
            WHERE is_labeled = 1
            """
        ).fetchall()

    for row in rows:
        villain_type = str(row["villain_type"])
        scenario_id = str(row["scenario_id"])
        street = str(row["street"])
        node = str(row["node"])

        if villain_type not in allowed_villains:
            continue
        if scenario_id not in allowed_scenarios:
            continue
        if street not in allowed_streets:
            continue
        if node not in allowed_nodes:
            continue

        total_labeled_rows += 1
        villain_counts[villain_type] += 1
        street_counts[street] += 1
        node_counts[node] += 1
        scenario_counts[scenario_id] += 1
        node_villain_counts[(node, villain_type)] += 1
        node_street_counts[(node, street)] += 1
        node_villain_street_counts[(node, villain_type, street)] += 1
        node_scenario_counts[(node, scenario_id)] += 1

        if node != "open_action" and row["predictors_json"] is not None:
            payload = from_json(row["predictors_json"])
            facing_size_pct_pot = float(payload.get("facing_size_pct_pot", 0.0))
            size_bin = _facing_size_bin_from_pct(facing_size_pct_pot)
            size_bin_counts[node][size_bin] += 1

    return {
        "villain_counts": villain_counts,
        "street_counts": street_counts,
        "node_counts": node_counts,
        "scenario_counts": scenario_counts,
        "node_villain_counts": node_villain_counts,
        "node_street_counts": node_street_counts,
        "node_villain_street_counts": node_villain_street_counts,
        "node_scenario_counts": node_scenario_counts,
        "size_bin_counts": size_bin_counts,
        "total_labeled_rows": Counter({"total": total_labeled_rows}),
    }


def _confidence_window_score(top1: float, *, center: float = 0.68, radius: float = 0.18) -> float:
    distance = abs(top1 - center)
    if distance >= radius:
        return 0.0
    return 1.0 - (distance / radius)


def _coinflip_penalty(top1: float, *, threshold: float = 0.56) -> float:
    if top1 >= threshold:
        return 0.0
    return max(0.0, min(1.0, (threshold - top1) / threshold))


def _score_candidate(
    *,
    spot,
    predictors,
    action_probs: dict[str, float],
    coverage: dict[str, Counter],
    coverage_targets: CoverageTargets,
    strategy: str,
) -> tuple[CandidateScore, str]:
    sorted_probs = sorted((float(v) for v in action_probs.values()), reverse=True)
    top1 = sorted_probs[0] if sorted_probs else 0.0
    top2 = sorted_probs[1] if len(sorted_probs) >= 2 else 0.0

    uncertainty = max(0.0, min(1.0, 1.0 - top1))
    confidence_window = _confidence_window_score(top1)
    coinflip_penalty = _coinflip_penalty(top1)
    close_call = max(0.0, min(1.0, 1.0 - (top1 - top2)))

    villain_counts = coverage["villain_counts"]
    street_counts = coverage["street_counts"]
    node_counts = coverage["node_counts"]
    scenario_counts = coverage["scenario_counts"]
    node_villain_counts = coverage["node_villain_counts"]
    node_street_counts = coverage["node_street_counts"]
    node_villain_street_counts = coverage["node_villain_street_counts"]
    node_scenario_counts = coverage["node_scenario_counts"]

    coverage_components = [
        _deficit_score(villain_counts[spot.villain_type], coverage_targets.villain_target),
        _deficit_score(street_counts[spot.street], coverage_targets.street_target),
        _deficit_score(node_counts[spot.node], coverage_targets.node_target),
        _deficit_score(scenario_counts[spot.scenario_id], coverage_targets.scenario_target),
        _deficit_score(
            node_villain_counts[(spot.node, spot.villain_type)],
            coverage_targets.node_villain_target,
        ),
        _deficit_score(
            node_street_counts[(spot.node, spot.street)],
            coverage_targets.node_street_target,
        ),
        _deficit_score(
            node_villain_street_counts[(spot.node, spot.villain_type, spot.street)],
            coverage_targets.node_villain_street_target,
        ),
        _deficit_score(
            node_scenario_counts[(spot.node, spot.scenario_id)],
            coverage_targets.node_scenario_target,
        ),
    ]
    coverage_debt = sum(coverage_components) / len(coverage_components)

    aggression_bonus = float(
        action_probs.get("b", 0.0) if spot.node == "open_action" else action_probs.get("r", 0.0)
    )

    facing_size_bin = "na"
    size_bin_bonus = 0.0
    if spot.node != "open_action":
        facing_size_bin = _facing_size_bin_from_pct(float(predictors.facing_size_pct_pot))
        target = coverage_targets.size_bin_targets_by_node[spot.node][facing_size_bin]
        current = coverage["size_bin_counts"][spot.node][facing_size_bin]
        size_bin_bonus = _deficit_score(current, target)

    if strategy == "legacy":
        priority = (
            0.40 * uncertainty
            + 0.25 * close_call
            + 0.20 * coverage_debt
            + 0.10 * aggression_bonus
            + 0.05 * size_bin_bonus
        )
    else:
        # Focus on under-covered slices + middling confidence, and actively avoid
        # pure coin-flip spots. This is meant for "fill the gaps" collection.
        priority = (
            0.55 * coverage_debt
            + 0.20 * confidence_window
            + 0.15 * uncertainty
            + 0.05 * aggression_bonus
            + 0.05 * size_bin_bonus
            - 0.20 * coinflip_penalty
        )

    priority = max(0.0, priority)

    return (
        CandidateScore(
            priority=round(priority, 6),
            uncertainty=round(uncertainty, 6),
            confidence_window=round(confidence_window, 6),
            coinflip_penalty=round(coinflip_penalty, 6),
            coverage_debt=round(coverage_debt, 6),
            aggression_bonus=round(aggression_bonus, 6),
            size_bin_bonus=round(size_bin_bonus, 6),
        ),
        facing_size_bin,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a prioritized unlabeled calibration batch.")
    parser.add_argument("--count", type=int, default=DEFAULT_SAVE_COUNT, help="How many top-priority spots to save.")
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=DEFAULT_CANDIDATE_POOL,
        help="How many candidate spots to generate and score before saving the best ones.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility.")
    parser.add_argument("--batch-id", type=str, default=None, help="Optional queue batch identifier.")
    parser.add_argument("--villain-type", type=str, default=None, help="Optional villain filter.")
    parser.add_argument("--street", type=str, default=None, choices=["flop", "turn", "river"], help="Optional street filter.")
    parser.add_argument(
        "--node",
        type=str,
        default=None,
        choices=["open_action", "facing_bet", "facing_raise"],
        help="Optional node filter.",
    )
    parser.add_argument("--scenario-id", type=str, default=None, help="Optional scenario filter.")
    parser.add_argument(
        "--strategy",
        type=str,
        default="data_gap",
        choices=["data_gap", "legacy"],
        help="Scoring strategy. data_gap prioritizes under-covered slices and avoids coin-flips.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Score candidates and print the proposed queue without saving anything.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be > 0")
    if args.candidate_pool < args.count:
        raise SystemExit("--candidate-pool must be >= --count")

    return args


def main() -> None:
    args = _parse_args()
    ensure_required_action_artifacts_exist()

    db = CalibrationDB()
    repo = CalibrationRepository(db=db)
    generator = CalibrationSpotGenerator(seed=args.seed)
    rng = random.Random(args.seed)

    scenario_ids = [scenario.id for scenario in list_scenarios()]
    villain_types = [profile.meta.display_name for profile in list_villain_profiles()]
    streets = ["flop", "turn", "river"]
    nodes = ["open_action", "facing_bet", "facing_raise"]

    active_scenarios = [args.scenario_id] if args.scenario_id else scenario_ids
    active_villains = [args.villain_type] if args.villain_type else villain_types
    active_streets = [args.street] if args.street else streets
    active_nodes = [args.node] if args.node else nodes

    if args.villain_type and args.villain_type not in villain_types:
        raise SystemExit(f"Unknown --villain-type: {args.villain_type}")
    if args.scenario_id and args.scenario_id not in scenario_ids:
        raise SystemExit(f"Unknown --scenario-id: {args.scenario_id}")

    coverage = _load_labeled_coverage(
        db,
        allowed_villains=set(active_villains),
        allowed_streets=set(active_streets),
        allowed_nodes=set(active_nodes),
        allowed_scenarios=set(active_scenarios),
    )
    total_labeled_rows = int(coverage["total_labeled_rows"]["total"])
    coverage_targets = _compute_coverage_targets(
        total_labeled_rows=total_labeled_rows,
        villains=active_villains,
        streets=active_streets,
        nodes=active_nodes,
        scenarios=active_scenarios,
    )

    batch_id = args.batch_id or f"priority_{_utc_now_compact()}"

    scenario_schedule = _build_schedule(active_scenarios, args.candidate_pool, rng)
    villain_schedule = _build_schedule(active_villains, args.candidate_pool, rng)
    street_schedule = _build_schedule(active_streets, args.candidate_pool, rng)
    node_schedule = _build_schedule(active_nodes, args.candidate_pool, rng)

    candidates: list[CandidateRow] = []

    print("=" * 72)
    print("Generate Priority Batch")
    print("=" * 72)
    print(f"Save count:           {args.count}")
    print(f"Candidate pool:       {args.candidate_pool}")
    print(f"Batch ID:             {batch_id}")
    print(f"Strategy:             {args.strategy}")
    print(f"Preview only:         {args.preview_only}")
    print(f"Labeled rows in scope:{total_labeled_rows}")
    print(f"Active villains:      {active_villains}")
    print(f"Active streets:       {active_streets}")
    print(f"Active nodes:         {active_nodes}")
    print(f"Active scenarios:     {len(active_scenarios)}")
    print()

    for idx in range(args.candidate_pool):
        spot = generator.generate_spot(
            villain_type=villain_schedule[idx],
            scenario_id=scenario_schedule[idx],
            street=street_schedule[idx],
            node=node_schedule[idx],
        )
        predictors = derive_predictors(spot)
        flat_predictors = flatten_predictors_for_model(predictors)
        model_result = predict_for_spot(spot, flat_predictors)
        action_probs = extract_action_probabilities(spot, model_result)
        score, facing_size_bin = _score_candidate(
            spot=spot,
            predictors=predictors,
            action_probs=action_probs,
            coverage=coverage,
            coverage_targets=coverage_targets,
            strategy=args.strategy,
        )
        candidates.append(
            CandidateRow(
                spot=spot,
                predictors=predictors,
                model_result=model_result,
                action_probs=action_probs,
                score=score,
                facing_size_bin=facing_size_bin,
            )
        )
        if (idx + 1) % 500 == 0 or idx + 1 == args.candidate_pool:
            print(f"Scored {idx + 1} / {args.candidate_pool} candidates")

    candidates.sort(key=lambda row: row.score.priority, reverse=True)
    selected = candidates[: args.count]

    if not args.preview_only:
        for item in selected:
            repo.save_spot(
                item.spot,
                queue_source=PRIORITY_QUEUE_SOURCE,
                queue_priority=item.score.priority,
                queue_batch_id=batch_id,
            )
            repo.save_predictors(item.spot.spot_id, item.predictors)

    selected_node_counts = Counter(item.spot.node for item in selected)
    selected_street_counts = Counter(item.spot.street for item in selected)
    selected_villain_counts = Counter(item.spot.villain_type for item in selected)
    selected_scenario_counts = Counter(item.spot.scenario_id for item in selected)
    selected_size_bins = Counter(item.facing_size_bin for item in selected if item.facing_size_bin != "na")

    mean_priority = sum(item.score.priority for item in selected) / max(1, len(selected))
    mean_uncertainty = sum(item.score.uncertainty for item in selected) / max(1, len(selected))
    mean_conf_window = sum(item.score.confidence_window for item in selected) / max(1, len(selected))
    mean_coinflip_penalty = sum(item.score.coinflip_penalty for item in selected) / max(1, len(selected))

    print()
    print("=" * 72)
    print("Priority Queue Summary")
    print("=" * 72)
    print(f"Selected spots:        {len(selected)}")
    print(f"Saved to DB:           {not args.preview_only}")
    print(f"Mean priority:         {mean_priority:.4f}")
    print(f"Mean uncertainty:      {mean_uncertainty:.4f}")
    print(f"Mean conf-window:      {mean_conf_window:.4f}")
    print(f"Mean coinflip penalty: {mean_coinflip_penalty:.4f}")
    print(f"By node:               {dict(selected_node_counts)}")
    print(f"By street:             {dict(selected_street_counts)}")
    print(f"By villain:            {dict(selected_villain_counts)}")
    print(f"By size bin:           {dict(selected_size_bins)}")
    print(f"Scenario sample:       {dict(selected_scenario_counts.most_common(8))}")
    print()

    print("Top queue preview:")
    for rank, item in enumerate(selected[: min(15, len(selected))], start=1):
        probs_text = ", ".join(f"{k}={v:.3f}" for k, v in item.action_probs.items())
        print(
            f"  #{rank:<2} score={item.score.priority:.4f} | "
            f"{item.spot.villain_type:>5} | {item.spot.street:>5} | {item.spot.node:>12} | "
            f"{item.spot.scenario_id} | {probs_text}"
        )

    if not args.preview_only:
        print()
        print("Label these next with:")
        print(f"  python3 scripts/label_existing_spots.py {args.count}")
        print("The labeler will now pull higher queue_priority rows before older random rows.")


if __name__ == "__main__":
    main()
