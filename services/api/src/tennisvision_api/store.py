"""Session metadata (SQLite) and per-session files on local disk.

Local v1 stand-ins for Postgres and object storage (see docs/ARCHITECTURE.md, M6).
Both sit behind this module so they can be swapped without touching the API.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Status = Literal["queued", "processing", "done", "failed"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    progress REAL NOT NULL DEFAULT 0,
    error TEXT
)
"""


@dataclass
class Session:
    id: str
    title: str
    filename: str
    created_at: float
    status: Status
    stage: str = ""
    progress: float = 0.0
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class SessionStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.sessions_dir = data_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(data_dir / "app.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    # ---- files

    def session_dir(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def video_path(self, session: Session) -> Path:
        return (
            self.session_dir(session.id) / f"video{Path(session.filename).suffix.lower() or '.mp4'}"
        )

    def analysis_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "analysis"

    # ---- rows

    def create(self, title: str, filename: str) -> Session:
        s = Session(uuid.uuid4().hex[:12], title, filename, time.time(), "queued")
        self.session_dir(s.id).mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions (id, title, filename, created_at, status)"
                " VALUES (?, ?, ?, ?, ?)",
                (s.id, s.title, s.filename, s.created_at, s.status),
            )
            self._db.commit()
        return s

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return Session(**dict(row)) if row else None

    def list(self) -> list[Session]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
        return [Session(**dict(r)) for r in rows]

    def update(self, session_id: str, **fields: object) -> None:
        allowed = {"title", "status", "stage", "progress", "error"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"cannot update {sorted(bad)}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(
                f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), session_id)
            )
            self._db.commit()

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._db.commit()
        shutil.rmtree(self.session_dir(session_id), ignore_errors=True)

    def unfinished(self) -> list[Session]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM sessions WHERE status IN ('queued', 'processing')"
                " ORDER BY created_at"
            ).fetchall()
        return [Session(**dict(r)) for r in rows]
