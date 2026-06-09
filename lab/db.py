# File: lab/db.py
# Purpose: SQLite storage layer for the standalone villain calibration lab.

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "calibration.db"

SCHEMA_VERSION = "3"
REQUIRED_SPOTS_COLUMNS: dict[str, str] = {
    "queue_source": "TEXT NULL",
    "queue_priority": "REAL NULL",
    "queue_batch_id": "TEXT NULL",
}


def _ensure_parent_dir(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)


def to_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def from_json(value: str | None) -> Any:
    if value is None:
        return None
    return json.loads(value)


def _ensure_spots_columns(conn: sqlite3.Connection) -> None:
    existing_columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(spots)").fetchall()
    }
    for column_name, column_def in REQUIRED_SPOTS_COLUMNS.items():
        if column_name not in existing_columns:
            conn.execute(f"ALTER TABLE spots ADD COLUMN {column_name} {column_def}")


class CalibrationDB:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        _ensure_parent_dir(self.db_path)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS spots (
                    spot_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,

                    villain_type TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    scenario_name TEXT NOT NULL,

                    hero_position TEXT NOT NULL,
                    villain_position TEXT NOT NULL,
                    villain_is_ip INTEGER NOT NULL,
                    hero_is_aggressor_preflop INTEGER NOT NULL,

                    street TEXT NOT NULL,
                    node TEXT NOT NULL,
                    open_action_type TEXT NULL,

                    pot_size REAL NOT NULL,
                    effective_stack_size REAL NOT NULL,

                    board_json TEXT NOT NULL,
                    villain_hand_json TEXT NOT NULL,
                    prior_actions_json TEXT NOT NULL,
                    facing_action_json TEXT NOT NULL,
                    legal_actions_json TEXT NOT NULL,

                    raw_spot_json TEXT NOT NULL,

                    predictors_json TEXT NULL,
                    feature_version TEXT NULL,

                    is_labeled INTEGER NOT NULL DEFAULT 0,

                    CHECK (villain_is_ip IN (0, 1)),
                    CHECK (hero_is_aggressor_preflop IN (0, 1)),
                    CHECK (is_labeled IN (0, 1))
                );

                CREATE TABLE IF NOT EXISTS labels (
                    label_id TEXT PRIMARY KEY,
                    spot_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,

                    action TEXT NOT NULL,
                    size REAL NULL,
                    note TEXT NULL,

                    label_json TEXT NOT NULL,

                    FOREIGN KEY (spot_id) REFERENCES spots(spot_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS lab_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_spots_is_labeled
                    ON spots (is_labeled);

                CREATE INDEX IF NOT EXISTS idx_spots_villain_type
                    ON spots (villain_type);

                CREATE INDEX IF NOT EXISTS idx_spots_node
                    ON spots (node);

                CREATE INDEX IF NOT EXISTS idx_spots_street
                    ON spots (street);

                CREATE INDEX IF NOT EXISTS idx_spots_scenario_id
                    ON spots (scenario_id);

                CREATE INDEX IF NOT EXISTS idx_labels_spot_id
                    ON labels (spot_id);

                CREATE INDEX IF NOT EXISTS idx_labels_action
                    ON labels (action);
                """
            )

            _ensure_spots_columns(conn)

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_spots_unlabeled_priority
                    ON spots (is_labeled, queue_priority DESC, created_at ASC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_spots_queue_batch_id
                    ON spots (queue_batch_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_spots_queue_source
                    ON spots (queue_source)
                """
            )

            conn.execute(
                """
                INSERT INTO lab_meta (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                ("schema_version", SCHEMA_VERSION),
            )

            conn.commit()

    def get_schema_version(self) -> str | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM lab_meta WHERE key = ?",
                ("schema_version",),
            ).fetchone()
            return None if row is None else str(row["value"])
