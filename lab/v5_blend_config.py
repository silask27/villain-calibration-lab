from __future__ import annotations

"""Configuration loader for the finalized V5 action stack.

V5 is a deployment-focused blend of the raw action-probability distributions
from v1/v2/v3/v4. The blend is tuned to minimize distribution error against two
manually labeled targets, weighted equally at the dataset level:

1. The full honest OOF distribution-labeled set (currently 628 rows)
2. The frozen benchmark library (currently 100 unique spots)

Routing hierarchy:
- node-global fallback
- villain_type × node override
- villain_type × node × street override

This keeps villain_type central while allowing street-level specialization in
high-signal slices.
"""

from pathlib import Path
import json
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_V5_DIR = PROJECT_ROOT / "data" / "trained_models_v5"
TRAINED_V5_CONFIG_PATH = TRAINED_V5_DIR / "blend_config_v5.json"

MODEL_ORDER_V5 = ["v1", "v2", "v3", "v4"]
V5_SIZE_STACK = "size_model_v2"

DEFAULT_V5_CONFIG: dict[str, Any] = {
    "config_version": "v5_dual_target_villain_street_blend_v1_defaults",
    "config_source": "default embedded config (run train_models_v5.py to materialize tuned config)",
    "target_priority": "equal-weight OOF distribution rows + benchmark rows; avg_prob_abs_error first, soft_brier second",
    "size_model_stack": V5_SIZE_STACK,
    "expert_model_order": MODEL_ORDER_V5,
    "node_global_blend_weights": {
        "open_action": {"v1": 0.75, "v2": 0.10, "v3": 0.00, "v4": 0.15},
        "facing_bet": {"v1": 0.85, "v2": 0.15, "v3": 0.00, "v4": 0.00},
        "facing_raise": {"v1": 0.00, "v2": 0.65, "v3": 0.00, "v4": 0.35},
    },
    "villain_node_blend_weights": {},
    "villain_node_street_blend_weights": {},
}


def _normalize_weight_map(weights: dict[str, float]) -> dict[str, float]:
    cleaned = {version: max(0.0, float(weights.get(version, 0.0))) for version in MODEL_ORDER_V5}
    total = float(sum(cleaned.values()))
    if total <= 0.0:
        return {version: (1.0 if version == "v1" else 0.0) for version in MODEL_ORDER_V5}
    return {version: value / total for version, value in cleaned.items()}


_cached_config: dict[str, Any] | None = None


def load_trained_v5_config(force_reload: bool = False) -> dict[str, Any]:
    global _cached_config
    if _cached_config is not None and not force_reload:
        return _cached_config

    config = json.loads(json.dumps(DEFAULT_V5_CONFIG))
    if TRAINED_V5_CONFIG_PATH.exists():
        loaded = json.loads(TRAINED_V5_CONFIG_PATH.read_text(encoding="utf-8"))
        for key in [
            "config_version",
            "config_source",
            "target_priority",
            "size_model_stack",
            "expert_model_order",
            "node_global_blend_weights",
            "villain_node_blend_weights",
            "villain_node_street_blend_weights",
            "design_reference",
            "notes",
            "training_context",
            "selection_thresholds",
        ]:
            if key in loaded:
                config[key] = loaded[key]

    config["node_global_blend_weights"] = {
        str(node): _normalize_weight_map(weights)
        for node, weights in dict(config.get("node_global_blend_weights") or {}).items()
    }
    config["villain_node_blend_weights"] = {
        str(key): _normalize_weight_map(weights)
        for key, weights in dict(config.get("villain_node_blend_weights") or {}).items()
    }
    config["villain_node_street_blend_weights"] = {
        str(key): _normalize_weight_map(weights)
        for key, weights in dict(config.get("villain_node_street_blend_weights") or {}).items()
    }

    _cached_config = config
    return config


def get_v5_metadata() -> dict[str, Any]:
    config = load_trained_v5_config()
    return {
        "config_version": str(config.get("config_version")),
        "config_source": str(config.get("config_source")),
        "target_priority": str(config.get("target_priority")),
        "size_model_stack": str(config.get("size_model_stack", V5_SIZE_STACK)),
    }


def get_blend_weights_v5(*, villain_type: str, node: str, street: str | None = None) -> tuple[dict[str, float], str]:
    config = load_trained_v5_config()
    villain_type = str(villain_type)
    node = str(node)
    street = None if street is None else str(street)

    if street is not None:
        key = f"{villain_type}__{node}__{street}"
        weights = dict(config.get("villain_node_street_blend_weights") or {}).get(key)
        if weights:
            return dict(weights), "villain_node_street_local"

    key = f"{villain_type}__{node}"
    weights = dict(config.get("villain_node_blend_weights") or {}).get(key)
    if weights:
        return dict(weights), "villain_node_local"

    weights = dict(config.get("node_global_blend_weights") or {}).get(node)
    if weights:
        return dict(weights), "node_global_fallback"

    return _normalize_weight_map({"v1": 1.0}), "hardcoded_fallback"


def active_experts_for_v5(*, villain_type: str, node: str, street: str | None = None) -> list[str]:
    weights, _ = get_blend_weights_v5(villain_type=villain_type, node=node, street=street)
    return [version for version in MODEL_ORDER_V5 if float(weights.get(version, 0.0)) > 0.0]
