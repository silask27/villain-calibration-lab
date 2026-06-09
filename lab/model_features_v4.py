from __future__ import annotations

from typing import Any

FEATURE_VERSION_V4 = "v4"

OPEN_ACTION_FEATURE_COLUMNS_V4 = [
    "villain_type",
    "scenario_id",
    "street",
    "open_action_type",
    "current_aggressor",
    "previous_action_summary",
    "board_type_compact",
    "hand_subgroup",
    "hand_equity",
    "hand_equity_bucket",
    "current_strength",
    "current_strength_bucket",
    "opponent_perceived_strength",
    "opponent_perceived_strength_bucket",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_current_aggressor",
    "vx_scenario_id",
    "vx_street",
    "vx_board_type_compact",
]

FACING_ACTION_FEATURE_COLUMNS_V4 = [
    "villain_type",
    "scenario_id",
    "street",
    "current_aggressor",
    "previous_action_summary",
    "board_type_compact",
    "draw_missed",
    "hand_subgroup",
    "hand_equity",
    "hand_equity_bucket",
    "current_strength",
    "current_strength_bucket",
    "opponent_perceived_strength",
    "opponent_perceived_strength_bucket",
    "spr",
    "spr_bucket",
    "facing_size_raw",
    "facing_size_pct_pot",
    "facing_size_bucket",
    "vulnerability_score",
    "vulnerability_bucket",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_current_aggressor",
    "vx_scenario_id",
    "vx_street",
    "vx_spr_bucket",
    "vx_facing_size_bucket",
    "vx_vulnerability_bucket",
    "vx_board_type_compact",
]

OPEN_ACTION_CATEGORICAL_COLUMNS_V4 = [
    "villain_type",
    "scenario_id",
    "street",
    "open_action_type",
    "current_aggressor",
    "previous_action_summary",
    "board_type_compact",
    "hand_subgroup",
    "hand_equity_bucket",
    "current_strength_bucket",
    "opponent_perceived_strength_bucket",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_current_aggressor",
    "vx_scenario_id",
    "vx_street",
    "vx_board_type_compact",
]

FACING_ACTION_CATEGORICAL_COLUMNS_V4 = [
    "villain_type",
    "scenario_id",
    "street",
    "current_aggressor",
    "previous_action_summary",
    "board_type_compact",
    "draw_missed",
    "hand_subgroup",
    "hand_equity_bucket",
    "current_strength_bucket",
    "opponent_perceived_strength_bucket",
    "spr_bucket",
    "facing_size_bucket",
    "vulnerability_bucket",
    "vx_hand_subgroup",
    "vx_hand_equity_bucket",
    "vx_current_strength_bucket",
    "vx_previous_action_summary",
    "vx_current_aggressor",
    "vx_scenario_id",
    "vx_street",
    "vx_spr_bucket",
    "vx_facing_size_bucket",
    "vx_vulnerability_bucket",
    "vx_board_type_compact",
]


def _bool_to_int(value: object) -> object:
    if isinstance(value, bool):
        return int(value)
    return value


def build_v4_feature_dict(raw_features_v3: dict[str, object], *, node: str) -> dict[str, object]:
    villain_type = str(raw_features_v3.get("villain_type") or "NA")
    board_type_compact = str(raw_features_v3.get("board_type_compact") or "NA")
    out_source: dict[str, object] = {
        "feature_version": FEATURE_VERSION_V4,
        "villain_type": villain_type,
        "scenario_id": raw_features_v3.get("scenario_id"),
        "street": raw_features_v3.get("street"),
        "open_action_type": raw_features_v3.get("open_action_type"),
        "current_aggressor": raw_features_v3.get("current_aggressor"),
        "previous_action_summary": raw_features_v3.get("previous_action_summary"),
        "board_type_compact": board_type_compact,
        "draw_missed": raw_features_v3.get("draw_missed"),
        "hand_subgroup": raw_features_v3.get("hand_subgroup"),
        "hand_equity": raw_features_v3.get("hand_equity"),
        "hand_equity_bucket": raw_features_v3.get("hand_equity_bucket"),
        "current_strength": raw_features_v3.get("current_strength"),
        "current_strength_bucket": raw_features_v3.get("current_strength_bucket"),
        "opponent_perceived_strength": raw_features_v3.get("opponent_perceived_strength"),
        "opponent_perceived_strength_bucket": raw_features_v3.get("opponent_perceived_strength_bucket"),
        "spr": raw_features_v3.get("spr"),
        "spr_bucket": raw_features_v3.get("spr_bucket"),
        "facing_size_raw": raw_features_v3.get("facing_size_raw"),
        "facing_size_pct_pot": raw_features_v3.get("facing_size_pct_pot"),
        "facing_size_bucket": raw_features_v3.get("facing_size_bucket"),
        "vulnerability_score": raw_features_v3.get("vulnerability_score"),
        "vulnerability_bucket": raw_features_v3.get("vulnerability_bucket"),
        "vx_hand_subgroup": raw_features_v3.get("vx_hand_subgroup") or f"{villain_type}__{raw_features_v3.get('hand_subgroup')}",
        "vx_hand_equity_bucket": raw_features_v3.get("vx_hand_equity_bucket") or f"{villain_type}__{raw_features_v3.get('hand_equity_bucket')}",
        "vx_current_strength_bucket": raw_features_v3.get("vx_current_strength_bucket") or f"{villain_type}__{raw_features_v3.get('current_strength_bucket')}",
        "vx_previous_action_summary": raw_features_v3.get("vx_previous_action_summary") or f"{villain_type}__{raw_features_v3.get('previous_action_summary')}",
        "vx_current_aggressor": raw_features_v3.get("vx_current_aggressor") or f"{villain_type}__{raw_features_v3.get('current_aggressor')}",
        "vx_scenario_id": raw_features_v3.get("vx_scenario_id") or f"{villain_type}__{raw_features_v3.get('scenario_id')}",
        "vx_street": f"{villain_type}__{raw_features_v3.get('street')}",
        "vx_spr_bucket": f"{villain_type}__{raw_features_v3.get('spr_bucket')}",
        "vx_facing_size_bucket": raw_features_v3.get("vx_facing_size_bucket") or f"{villain_type}__{raw_features_v3.get('facing_size_bucket')}",
        "vx_vulnerability_bucket": f"{villain_type}__{raw_features_v3.get('vulnerability_bucket')}",
        "vx_board_type_compact": f"{villain_type}__{board_type_compact}",
    }

    out: dict[str, object] = {}
    cat_cols = set(categorical_columns_for_node_v4(node))
    for col in feature_columns_for_node_v4(node):
        value = _bool_to_int(out_source.get(col))
        if col in cat_cols:
            out[col] = "NA" if value is None else str(value)
        else:
            out[col] = 0.0 if value is None else value
    return out



def feature_columns_for_node_v4(node: str) -> list[str]:
    if node == "open_action":
        return list(OPEN_ACTION_FEATURE_COLUMNS_V4)
    return list(FACING_ACTION_FEATURE_COLUMNS_V4)



def categorical_columns_for_node_v4(node: str) -> list[str]:
    if node == "open_action":
        return list(OPEN_ACTION_CATEGORICAL_COLUMNS_V4)
    return list(FACING_ACTION_CATEGORICAL_COLUMNS_V4)
