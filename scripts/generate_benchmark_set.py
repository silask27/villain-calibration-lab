from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app.data.catalog import list_scenarios
from api.app.data.villain_profiles import list_villain_profiles
from lab.generator import CalibrationSpotGenerator
from lab.model_inference import (
    OPEN_ACTION_MODEL_FILE as V1_OPEN_ACTION_MODEL_FILE,
    FACING_BET_FOLD_CONTINUE_MODEL_FILE as V1_FACING_BET_STAGE1_FILE,
    FACING_BET_CALL_RAISE_MODEL_FILE as V1_FACING_BET_STAGE2_FILE,
    FACING_RAISE_FOLD_CONTINUE_MODEL_FILE as V1_FACING_RAISE_STAGE1_FILE,
    FACING_RAISE_CALL_RERAISE_MODEL_FILE as V1_FACING_RAISE_STAGE2_FILE,
)
from lab.model_inference_v2 import (
    OPEN_ACTION_MODEL_FILE as V2_OPEN_ACTION_MODEL_FILE,
    FACING_BET_STAGE1_MODEL_FILE as V2_FACING_BET_STAGE1_FILE,
    FACING_BET_STAGE2_MODEL_FILE as V2_FACING_BET_STAGE2_FILE,
    FACING_RAISE_STAGE1_MODEL_FILE as V2_FACING_RAISE_STAGE1_FILE,
    FACING_RAISE_STAGE2_MODEL_FILE as V2_FACING_RAISE_STAGE2_FILE,
)
from lab.model_inference_v3 import (
    OPEN_ACTION_PROB_MODEL_FILE as V3_OPEN_ACTION_MODEL_FILE,
    FACING_BET_CONTINUE_MODEL_FILE as V3_FACING_BET_STAGE1_FILE,
    FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE as V3_FACING_BET_STAGE2_FILE,
    FACING_RAISE_CONTINUE_MODEL_FILE as V3_FACING_RAISE_STAGE1_FILE,
    FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE as V3_FACING_RAISE_STAGE2_FILE,
)
from lab.schemas import dataclass_to_dict

BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark_sets"

VERSION_NODE_REQUIREMENTS = {
    "v1": {
        "open_action": [V1_OPEN_ACTION_MODEL_FILE],
        "facing_bet": [V1_FACING_BET_STAGE1_FILE, V1_FACING_BET_STAGE2_FILE],
        "facing_raise": [V1_FACING_RAISE_STAGE1_FILE, V1_FACING_RAISE_STAGE2_FILE],
    },
    "v2": {
        "open_action": [V2_OPEN_ACTION_MODEL_FILE],
        "facing_bet": [V2_FACING_BET_STAGE1_FILE, V2_FACING_BET_STAGE2_FILE],
        "facing_raise": [V2_FACING_RAISE_STAGE1_FILE, V2_FACING_RAISE_STAGE2_FILE],
    },
    "v3": {
        "open_action": [V3_OPEN_ACTION_MODEL_FILE],
        "facing_bet": [V3_FACING_BET_STAGE1_FILE, V3_FACING_BET_STAGE2_FILE],
        "facing_raise": [V3_FACING_RAISE_STAGE1_FILE, V3_FACING_RAISE_STAGE2_FILE],
    },
}


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _build_balanced_schedule(values: list[Any], count: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < count:
        chunk = list(values)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:count]


def _supported_nodes_for_version(version: str) -> list[str]:
    mapping = VERSION_NODE_REQUIREMENTS[version]
    supported = []
    for node, paths in mapping.items():
        if all(path.exists() for path in paths):
            supported.append(node)
    return supported


def _parse_csv_arg(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    values = [part.strip() for part in raw.split(",") if part.strip()]
    return values or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a frozen manual benchmark spot set.")
    parser.add_argument("--count", type=int, default=15, help="Number of benchmark spots to generate.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    parser.add_argument("--cycle-id", type=str, default=None, help="Cycle identifier, e.g. cycle_20260414_a")
    parser.add_argument(
        "--versions",
        type=str,
        default="v1,v2,v3",
        help="Comma-separated versions to consider when checking supported nodes.",
    )
    parser.add_argument(
        "--nodes",
        type=str,
        default=None,
        help="Optional comma-separated node override. Default chooses common supported nodes for the selected versions.",
    )
    parser.add_argument(
        "--all-nodes",
        action="store_true",
        help="Ignore model artifact availability and include all nodes.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be > 0")

    versions = _parse_csv_arg(args.versions) or ["v1", "v2", "v3"]
    invalid_versions = [v for v in versions if v not in VERSION_NODE_REQUIREMENTS]
    if invalid_versions:
        raise SystemExit(f"Invalid versions: {invalid_versions}")

    manual_nodes = _parse_csv_arg(args.nodes)
    if manual_nodes is not None:
        nodes = manual_nodes
    elif args.all_nodes:
        nodes = ["open_action", "facing_bet", "facing_raise"]
    else:
        supported_sets = [set(_supported_nodes_for_version(v)) for v in versions]
        nodes = sorted(set.intersection(*supported_sets)) if supported_sets else []

    if not nodes:
        raise SystemExit("No nodes selected. Either train the versions first or pass --nodes/--all-nodes.")

    cycle_id = args.cycle_id or f"cycle_{_utc_now_compact()}"
    rng = random.Random(args.seed)
    generator = CalibrationSpotGenerator(seed=args.seed)

    scenarios = list_scenarios()
    villain_profiles = list_villain_profiles()
    scenario_ids = [scenario.id for scenario in scenarios]
    villain_types = [profile.meta.display_name for profile in villain_profiles]
    streets = ["flop", "turn", "river"]

    scenario_schedule = _build_balanced_schedule(scenario_ids, args.count, rng)
    villain_schedule = _build_balanced_schedule(villain_types, args.count, rng)
    street_schedule = _build_balanced_schedule(streets, args.count, rng)
    node_schedule = _build_balanced_schedule(nodes, args.count, rng)

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = BENCHMARK_DIR / f"{cycle_id}.jsonl"
    meta_path = BENCHMARK_DIR / f"{cycle_id}.meta.json"

    rows: list[dict[str, Any]] = []
    for idx in range(args.count):
        spot = generator.generate_spot(
            scenario_id=scenario_schedule[idx],
            villain_type=villain_schedule[idx],
            street=street_schedule[idx],
            node=node_schedule[idx],
        )
        rows.append(dataclass_to_dict(spot))

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    node_counts = Counter(row["node"] for row in rows)
    villain_counts = Counter(row["villain_type"] for row in rows)
    street_counts = Counter(row["street"] for row in rows)
    scenario_counts = Counter(row["scenario_id"] for row in rows)

    meta = {
        "cycle_id": cycle_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "count": len(rows),
        "seed": args.seed,
        "versions_checked": versions,
        "nodes": nodes,
        "common_supported_only": bool(manual_nodes is None and not args.all_nodes),
        "jsonl_path": str(jsonl_path),
        "node_counts": dict(node_counts),
        "villain_counts": dict(villain_counts),
        "street_counts": dict(street_counts),
        "scenario_counts": dict(scenario_counts),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _print_header("Benchmark Set Created")
    print(f"Cycle ID:              {cycle_id}")
    print(f"JSONL path:            {jsonl_path}")
    print(f"Metadata path:         {meta_path}")
    print(f"Spot count:            {len(rows)}")
    print(f"Versions checked:      {versions}")
    print(f"Nodes used:            {nodes}")
    print()
    print(f"Node coverage:         {dict(node_counts)}")
    print(f"Villain coverage:      {dict(villain_counts)}")
    print(f"Street coverage:       {dict(street_counts)}")
    print()
    print("Keep this benchmark set OUT of calibration.db until you intentionally retire it.")


if __name__ == "__main__":
    main()
