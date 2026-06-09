# File: scripts/evaluate_dataset.py
# Purpose: Quick sanity-check / evaluation script for the calibration dataset.
#
# This script does NOT train models yet.
# It simply inspects the labeled dataset and prints:
# - total counts
# - counts by villain / street / node
# - action distributions by node
# - average aggressive sizes for b / r
#
# This is useful for:
# - spotting imbalance
# - checking whether data collection is covering the right spots
# - verifying that labels and predictors are being saved correctly

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys

# Ensure project root is importable when running:
#   python scripts/evaluate_dataset.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.repository import CalibrationRepository


def _print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _format_counter(counter: Counter[str]) -> str:
    if not counter:
        return "none"
    parts = [f"{k}: {v}" for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))]
    return " | ".join(parts)


def _safe_mean(values: list[float]) -> str:
    if not values:
        return "NA"
    return f"{statistics.mean(values):.2f}"


def _safe_median(values: list[float]) -> str:
    if not values:
        return "NA"
    return f"{statistics.median(values):.2f}"


def evaluate_dataset() -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id
            FROM spots
            WHERE is_labeled = 1
            ORDER BY created_at ASC
            """
        ).fetchall()

    labeled_spot_ids = [str(row["spot_id"]) for row in rows]

    total_spots = repo.count_spots()
    total_labeled_spots = repo.count_labeled_spots()
    total_labels = repo.count_labels()

    _print_header("Dataset Overview")
    print(f"Total spots:         {total_spots}")
    print(f"Labeled spots:       {total_labeled_spots}")
    print(f"Total labels:        {total_labels}")
    print(f"Evaluation rows:     {len(labeled_spot_ids)}")

    by_villain = Counter()
    by_street = Counter()
    by_node = Counter()
    by_scenario = Counter()
    by_action = Counter()
    by_labeling_mode = Counter()

    action_by_node: dict[str, Counter[str]] = defaultdict(Counter)
    action_by_villain: dict[str, Counter[str]] = defaultdict(Counter)
    action_by_street: dict[str, Counter[str]] = defaultdict(Counter)

    aggressive_sizes_by_action: dict[str, list[float]] = defaultdict(list)
    aggressive_sizes_by_node: dict[str, list[float]] = defaultdict(list)
    facing_size_pct_by_node: dict[str, list[float]] = defaultdict(list)
    spr_by_node: dict[str, list[float]] = defaultdict(list)
    equity_by_node: dict[str, list[float]] = defaultdict(list)

    unlabeled_with_predictors = 0

    for spot_id in labeled_spot_ids:
        spot = repo.get_spot(spot_id)
        predictors = repo.get_predictors(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)

        if spot is None or label is None:
            continue

        if predictors is None:
            unlabeled_with_predictors += 1
            continue

        by_villain[spot.villain_type] += 1
        by_street[spot.street] += 1
        by_node[spot.node] += 1
        by_scenario[spot.scenario_id] += 1
        by_action[label.action] += 1
        by_labeling_mode[label.labeling_mode] += 1

        action_by_node[spot.node][label.action] += 1
        action_by_villain[spot.villain_type][label.action] += 1
        action_by_street[spot.street][label.action] += 1

        spr_by_node[spot.node].append(float(predictors.spr))
        equity_by_node[spot.node].append(float(predictors.hand_equity))
        facing_size_pct_by_node[spot.node].append(float(predictors.facing_size_pct_pot))

        if label.action in {"b", "r"} and label.size is not None:
            aggressive_sizes_by_action[label.action].append(float(label.size))
            aggressive_sizes_by_node[spot.node].append(float(label.size))

    _print_header("Counts by Villain")
    print(_format_counter(by_villain))

    _print_header("Counts by Street")
    print(_format_counter(by_street))

    _print_header("Counts by Node")
    print(_format_counter(by_node))

    _print_header("Counts by Scenario")
    print(_format_counter(by_scenario))

    _print_header("Overall Action Distribution")
    print(_format_counter(by_action))

    _print_header("Labeling Modes")
    print(_format_counter(by_labeling_mode))

    _print_header("Action Distribution by Node")
    for node in sorted(action_by_node.keys()):
        print(f"{node:>12}: {_format_counter(action_by_node[node])}")

    _print_header("Action Distribution by Villain")
    for villain in sorted(action_by_villain.keys()):
        print(f"{villain:>12}: {_format_counter(action_by_villain[villain])}")

    _print_header("Action Distribution by Street")
    for street in sorted(action_by_street.keys()):
        print(f"{street:>12}: {_format_counter(action_by_street[street])}")

    _print_header("Aggressive Size Summary")
    for action_code in ["b", "r"]:
        sizes = aggressive_sizes_by_action[action_code]
        print(
            f"action={action_code} | n={len(sizes)} | "
            f"mean={_safe_mean(sizes)} | median={_safe_median(sizes)}"
        )

    _print_header("Per-Node Numeric Summary")
    for node in sorted(by_node.keys()):
        node_sizes = aggressive_sizes_by_node[node]
        node_facing = facing_size_pct_by_node[node]
        node_spr = spr_by_node[node]
        node_equity = equity_by_node[node]

        print(f"{node}:")
        print(f"  rows                  = {by_node[node]}")
        print(f"  mean SPR              = {_safe_mean(node_spr)}")
        print(f"  mean hand equity      = {_safe_mean(node_equity)}")
        print(f"  mean facing size %pot = {_safe_mean(node_facing)}")
        print(f"  mean aggressive size  = {_safe_mean(node_sizes)}")
        print(f"  median aggressive size= {_safe_median(node_sizes)}")

    _print_header("Integrity Notes")
    print(f"Labeled rows missing predictors: {unlabeled_with_predictors}")
    if total_labeled_spots == 0:
        print("No labeled data yet. Run the CLI quiz first.")
    else:
        print("Dataset evaluation complete.")


if __name__ == "__main__":
    evaluate_dataset()