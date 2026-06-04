"""SQLite persistence for PPE violation events."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.logger import setup_logger

logger = setup_logger(__name__)

DB_PATH = Path("violations.db")


@dataclass
class EventRecord:
    id: int
    timestamp: str
    source: str
    person_bbox: str
    missing_ppe: str
    screenshot_path: str
    notified: bool


class DatabaseManager:
    """Manages violations.db and event CRUD."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    person_bbox TEXT NOT NULL,
                    missing_ppe TEXT NOT NULL,
                    screenshot_path TEXT NOT NULL,
                    notified INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()
        logger.info("Database initialized: %s", self.db_path)

    def add_event(
        self,
        source: str,
        person_bbox: tuple[int, int, int, int],
        missing_ppe: list[str],
        screenshot_path: str,
        notified: bool = False,
    ) -> int:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (timestamp, source, person_bbox, missing_ppe,
                                    screenshot_path, notified)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    source,
                    json.dumps(list(person_bbox)),
                    json.dumps(missing_ppe),
                    screenshot_path,
                    int(notified),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def set_notified(self, event_id: int, notified: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE events SET notified = ? WHERE id = ?",
                (int(notified), event_id),
            )
            conn.commit()

    def get_events_between(
        self, start_date: str, end_date: str
    ) -> list[EventRecord]:
        """Dates in YYYY-MM-DD format (inclusive)."""
        start = f"{start_date} 00:00:00"
        end = f"{end_date} 23:59:59"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                WHERE timestamp BETWEEN ? AND ?
                ORDER BY timestamp DESC
                """,
                (start, end),
            ).fetchall()

        return [self._row_to_record(r) for r in rows]

    def get_recent_events(self, limit: int = 100) -> list[EventRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EventRecord:
        return EventRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            source=row["source"],
            person_bbox=row["person_bbox"],
            missing_ppe=row["missing_ppe"],
            screenshot_path=row["screenshot_path"],
            notified=bool(row["notified"]),
        )

    def export_to_csv(self, events: list[EventRecord], output_path: Path) -> None:
        with output_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                [
                    "id",
                    "timestamp",
                    "source",
                    "person_bbox",
                    "missing_ppe",
                    "screenshot_path",
                    "notified",
                ]
            )
            for e in events:
                writer.writerow(
                    [
                        e.id,
                        e.timestamp,
                        e.source,
                        e.person_bbox,
                        e.missing_ppe,
                        e.screenshot_path,
                        int(e.notified),
                    ]
                )
        logger.info("Exported %d events to %s", len(events), output_path)

    def export_journal_csv(self, output_path: Path, limit: int = 1000) -> None:
        self.export_to_csv(self.get_recent_events(limit), output_path)
