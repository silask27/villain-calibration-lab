# File: lab/repository.py
# Purpose: Persistence helpers for saving and loading generated calibration spots,
# derived predictors, and user labels from the standalone calibration lab SQLite DB.

from __future__ import annotations

from typing import Any

from lab.db import CalibrationDB, from_json, to_json
from lab.schemas import (
    ActionLabel,
    BoardStateFlags,
    DerivedPredictors,
    FacingAction,
    GeneratedSpot,
    PriorActionEvent,
    action_label_to_dict,
    generated_spot_to_dict,
    predictors_to_dict,
)


def _row_to_spot(row: Any) -> GeneratedSpot:
    payload = from_json(row["raw_spot_json"])

    prior_actions = [
        PriorActionEvent(**event_payload)
        for event_payload in payload["prior_actions"]
    ]
    facing_action = FacingAction(**payload["facing_action"])

    return GeneratedSpot(
        spot_id=payload["spot_id"],
        created_at=payload["created_at"],
        villain_type=payload["villain_type"],
        scenario_id=payload["scenario_id"],
        scenario_name=payload["scenario_name"],
        hero_position=payload["hero_position"],
        villain_position=payload["villain_position"],
        villain_is_ip=bool(payload["villain_is_ip"]),
        hero_is_aggressor_preflop=bool(payload["hero_is_aggressor_preflop"]),
        street=payload["street"],
        node=payload["node"],
        open_action_type=payload["open_action_type"],
        pot_size=float(payload["pot_size"]),
        effective_stack_size=float(payload["effective_stack_size"]),
        board=list(payload["board"]),
        villain_hand=list(payload["villain_hand"]),
        prior_actions=prior_actions,
        facing_action=facing_action,
        legal_actions=list(payload["legal_actions"]),
    )


def _row_to_predictors(row: Any) -> DerivedPredictors | None:
    if row["predictors_json"] is None:
        return None

    payload = from_json(row["predictors_json"])
    board_state = BoardStateFlags(**payload["board_state"])

    return DerivedPredictors(
        feature_version=payload["feature_version"],
        villain_type=payload["villain_type"],
        scenario_id=payload["scenario_id"],
        street=payload["street"],
        node=payload["node"],
        open_action_type=payload["open_action_type"],
        villain_is_ip=bool(payload["villain_is_ip"]),
        pot_size=float(payload["pot_size"]),
        effective_stack_size=float(payload["effective_stack_size"]),
        spr=float(payload["spr"]),
        facing_size_raw=float(payload["facing_size_raw"]),
        facing_size_pct_pot=float(payload["facing_size_pct_pot"]),
        facing_size_pct_stack=float(payload.get("facing_size_pct_stack", 0.0)),
        hand_equity=float(payload["hand_equity"]),
        current_strength=float(payload.get("current_strength", payload["hand_equity"])),
        hand_subgroup=payload["hand_subgroup"],
        previous_action_summary=payload["previous_action_summary"],
        current_aggressor=payload.get("current_aggressor", "NA"),
        previous_street_villain_last_action=payload.get("previous_street_villain_last_action", "NA"),
        hero_prev_street_last_action_type=payload.get("hero_prev_street_last_action_type", "NA"),
        hero_prev_street_last_aggressive_size_pct_pot=float(payload.get("hero_prev_street_last_aggressive_size_pct_pot", 0.0)),
        hero_prev_street_total_investment_pct_pot=float(payload.get("hero_prev_street_total_investment_pct_pot", 0.0)),
        hero_prev_street_called_raise=bool(payload.get("hero_prev_street_called_raise", False)),
        previous_street_ended_aggressive=bool(payload.get("previous_street_ended_aggressive", False)),
        board_high_card_bucket=payload.get("board_high_card_bucket", "low"),
        board_state=board_state,
        opponent_perceived_strength=float(payload.get("opponent_perceived_strength", 0.0)),
        vulnerability_score=float(payload.get("vulnerability_score", 0.0)),
        street_start_pot=float(payload.get("street_start_pot", 0.0)),
        facing_pot_before_action=float(payload.get("facing_pot_before_action", payload.get("pot_size", 0.0))),
        facing_previous_bet_raw=float(payload.get("facing_previous_bet_raw", 0.0)),
        facing_raise_multiple=float(payload.get("facing_raise_multiple", 0.0)),
    )


def _row_to_label(row: Any) -> ActionLabel:
    payload = from_json(row["label_json"])

    return ActionLabel(
        label_id=payload["label_id"],
        spot_id=payload["spot_id"],
        created_at=payload["created_at"],
        action=payload["action"],
        size=None if payload["size"] is None else float(payload["size"]),
        note=payload.get("note"),
        action_distribution=dict(payload.get("action_distribution") or {}),
        labeling_mode=payload.get("labeling_mode", "hard"),
    )


class CalibrationRepository:
    """
    High-level save/load API for the calibration lab.

    This class intentionally hides raw SQL from the rest of the lab code.
    """

    def __init__(self, db: CalibrationDB | None = None) -> None:
        self.db = db or CalibrationDB()
        self.db.initialize()

    # ----------------------------
    # Save methods
    # ----------------------------

    def save_spot(
        self,
        spot: GeneratedSpot,
        *,
        queue_source: str | None = None,
        queue_priority: float | None = None,
        queue_batch_id: str | None = None,
    ) -> None:
        """
        Insert or replace a generated raw spot.

        queue_* metadata is optional and is used by prioritized unlabeled queues.
        """
        raw_payload = generated_spot_to_dict(spot)

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO spots (
                    spot_id,
                    created_at,
                    villain_type,
                    scenario_id,
                    scenario_name,
                    hero_position,
                    villain_position,
                    villain_is_ip,
                    hero_is_aggressor_preflop,
                    street,
                    node,
                    open_action_type,
                    pot_size,
                    effective_stack_size,
                    board_json,
                    villain_hand_json,
                    prior_actions_json,
                    facing_action_json,
                    legal_actions_json,
                    raw_spot_json,
                    predictors_json,
                    feature_version,
                    is_labeled,
                    queue_source,
                    queue_priority,
                    queue_batch_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(spot_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    villain_type=excluded.villain_type,
                    scenario_id=excluded.scenario_id,
                    scenario_name=excluded.scenario_name,
                    hero_position=excluded.hero_position,
                    villain_position=excluded.villain_position,
                    villain_is_ip=excluded.villain_is_ip,
                    hero_is_aggressor_preflop=excluded.hero_is_aggressor_preflop,
                    street=excluded.street,
                    node=excluded.node,
                    open_action_type=excluded.open_action_type,
                    pot_size=excluded.pot_size,
                    effective_stack_size=excluded.effective_stack_size,
                    board_json=excluded.board_json,
                    villain_hand_json=excluded.villain_hand_json,
                    prior_actions_json=excluded.prior_actions_json,
                    facing_action_json=excluded.facing_action_json,
                    legal_actions_json=excluded.legal_actions_json,
                    raw_spot_json=excluded.raw_spot_json,
                    queue_source=excluded.queue_source,
                    queue_priority=excluded.queue_priority,
                    queue_batch_id=excluded.queue_batch_id
                """,
                (
                    spot.spot_id,
                    spot.created_at,
                    spot.villain_type,
                    spot.scenario_id,
                    spot.scenario_name,
                    spot.hero_position,
                    spot.villain_position,
                    int(spot.villain_is_ip),
                    int(spot.hero_is_aggressor_preflop),
                    spot.street,
                    spot.node,
                    spot.open_action_type,
                    float(spot.pot_size),
                    float(spot.effective_stack_size),
                    to_json(spot.board),
                    to_json(spot.villain_hand),
                    to_json(
                        [
                            {
                                "street": event.street,
                                "actor": event.actor,
                                "action": event.action,
                                "amount": event.amount,
                            }
                            for event in spot.prior_actions
                        ]
                    ),
                    to_json(
                        {
                            "kind": spot.facing_action.kind,
                            "amount": spot.facing_action.amount,
                        }
                    ),
                    to_json(spot.legal_actions),
                    to_json(raw_payload),
                    None,
                    None,
                    0,
                    queue_source,
                    None if queue_priority is None else float(queue_priority),
                    queue_batch_id,
                ),
            )
            conn.commit()

    def save_predictors(self, spot_id: str, predictors: DerivedPredictors) -> None:
        """
        Attach derived predictor variables to an existing spot.
        """
        predictors_payload = predictors_to_dict(predictors)

        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM spots WHERE spot_id = ?",
                (spot_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown spot_id: {spot_id}")

            conn.execute(
                """
                UPDATE spots
                SET predictors_json = ?,
                    feature_version = ?
                WHERE spot_id = ?
                """,
                (
                    to_json(predictors_payload),
                    predictors.feature_version,
                    spot_id,
                ),
            )
            conn.commit()

    def save_label(self, label: ActionLabel) -> None:
        """
        Save a user label and mark the related spot as labeled.
        """
        label_payload = action_label_to_dict(label)

        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM spots WHERE spot_id = ?",
                (label.spot_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Cannot save label for unknown spot_id: {label.spot_id}")

            conn.execute(
                """
                INSERT OR REPLACE INTO labels (
                    label_id,
                    spot_id,
                    created_at,
                    action,
                    size,
                    note,
                    label_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    label.label_id,
                    label.spot_id,
                    label.created_at,
                    label.action,
                    None if label.size is None else float(label.size),
                    label.note,
                    to_json(label_payload),
                ),
            )

            conn.execute(
                """
                UPDATE spots
                SET is_labeled = 1
                WHERE spot_id = ?
                """,
                (label.spot_id,),
            )
            conn.commit()

    # ----------------------------
    # Read methods
    # ----------------------------

    def get_spot(self, spot_id: str) -> GeneratedSpot | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM spots WHERE spot_id = ?",
                (spot_id,),
            ).fetchone()

        if row is None:
            return None
        return _row_to_spot(row)

    def get_predictors(self, spot_id: str) -> DerivedPredictors | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM spots WHERE spot_id = ?",
                (spot_id,),
            ).fetchone()

        if row is None:
            return None
        return _row_to_predictors(row)

    def get_latest_label_for_spot(self, spot_id: str) -> ActionLabel | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM labels
                WHERE spot_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (spot_id,),
            ).fetchone()

        if row is None:
            return None
        return _row_to_label(row)

    def list_unlabeled_spots(
        self,
        limit: int = 100,
        *,
        queue_batch_id: str | None = None,
        queue_source: str | None = None,
    ) -> list[GeneratedSpot]:
        query = """
            SELECT *
            FROM spots
            WHERE is_labeled = 0
        """
        params: list[object] = []

        if queue_batch_id is not None:
            query += " AND queue_batch_id = ?"
            params.append(queue_batch_id)

        if queue_source is not None:
            query += " AND queue_source = ?"
            params.append(queue_source)

        query += """
            ORDER BY
                COALESCE(queue_priority, -1000000000.0) DESC,
                created_at ASC
            LIMIT ?
        """
        params.append(limit)

        with self.db.connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()

        return [_row_to_spot(row) for row in rows]

    def list_labeled_spots(self, limit: int = 100) -> list[GeneratedSpot]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM spots
                WHERE is_labeled = 1
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [_row_to_spot(row) for row in rows]

    def count_spots(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM spots").fetchone()
        return int(row["n"])

    def count_labeled_spots(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM spots WHERE is_labeled = 1"
            ).fetchone()
        return int(row["n"])

    def count_labels(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM labels").fetchone()
        return int(row["n"])
