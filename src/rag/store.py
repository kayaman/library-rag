"""Persist conversations across server restarts (SQLite, stdlib only).

Two tables:

* conversations: id, title, timestamps, and the full Claude message history
  as JSON. Assistant turns are stored exactly as the API returned them
  (`to_dict`), thinking-block signatures included, so a conversation can be
  continued after a restart.
* runs: one row per question, holding the replayable UI event log used to
  redraw the chat and to export answers.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id       TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    created  REAL NOT NULL,
    updated  REAL NOT NULL,
    messages TEXT NOT NULL,
    owner    TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS runs (
    conv_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    idx      INTEGER NOT NULL,
    question TEXT NOT NULL,
    effort   TEXT,
    asked_at REAL NOT NULL,
    events   TEXT NOT NULL,
    PRIMARY KEY (conv_id, idx)
);
"""


def to_jsonable(value: Any) -> Any:
    """Convert SDK objects (content blocks) inside message history to plain JSON."""
    if hasattr(value, "to_dict"):
        return value.to_dict(mode="json")
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()  # one connection, used from the event loop and worker threads
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(conversations)")}
        if "owner" not in columns:
            self.db.execute("ALTER TABLE conversations ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
            self.db.commit()

    def save(self, conv, run_index: int | None = None, record: dict | None = None) -> None:
        """Upsert a conversation and, optionally, one of its runs."""
        owner = getattr(conv, "owner", "") or ""
        with self._lock, self.db:
            self.db.execute(
                "INSERT INTO conversations (id, title, created, updated, messages, owner) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, updated=excluded.updated, messages=excluded.messages, "
                "owner=CASE WHEN excluded.owner <> '' THEN excluded.owner ELSE conversations.owner END",
                (conv.id, conv.title or "", conv.created, time.time(), json.dumps(to_jsonable(conv.messages)), owner),
            )
            if record is not None and run_index is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO runs (conv_id, idx, question, effort, asked_at, events) VALUES (?, ?, ?, ?, ?, ?)",
                    (conv.id, run_index, record["question"], record.get("effort"), record["asked_at"],
                     json.dumps(record["events"], default=str)),
                )

    def load(self) -> tuple[list[dict], dict[str, list[dict]]]:
        """All conversations (oldest first) and their runs, as plain dicts."""
        with self._lock:
            convs = [
                {"id": r[0], "title": r[1], "created": r[2], "updated": r[3], "messages": json.loads(r[4]), "owner": r[5] or ""}
                for r in self.db.execute("SELECT id, title, created, updated, messages, owner FROM conversations ORDER BY created")
            ]
            runs: dict[str, list[dict]] = {}
            for cid, question, effort, asked_at, events in self.db.execute(
                "SELECT conv_id, question, effort, asked_at, events FROM runs ORDER BY conv_id, idx"
            ):
                runs.setdefault(cid, []).append(
                    {"question": question, "effort": effort, "asked_at": asked_at, "events": json.loads(events)}
                )
        return convs, runs

    def delete(self, conv_id: str) -> None:
        with self._lock, self.db:
            self.db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
