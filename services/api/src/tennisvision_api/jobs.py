"""Background analysis worker.

Local v1: one thread consuming an in-process queue (stand-in for Redis + a GPU worker).
A session goes queued -> processing -> done/failed, with stage and progress for the UI.
"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from tennisvision_api.store import Session, SessionStore

logger = logging.getLogger(__name__)

Progress = Callable[[str, float], None]


class Runner(Protocol):
    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None: ...


class Worker:
    def __init__(self, store: SessionStore, runner: Runner):
        self.store = store
        self.runner = runner
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        for s in self.store.unfinished():
            self.store.update(s.id, status="queued", stage="", progress=0.0)
            self._queue.put(s.id)
        self._thread = threading.Thread(target=self._loop, name="analysis-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=5)
        self._thread = None

    def submit(self, session: Session) -> None:
        self._queue.put(session.id)

    def wait_idle(self) -> None:
        self._queue.join()

    def _loop(self) -> None:
        while True:
            session_id = self._queue.get()
            try:
                if session_id is None:
                    return
                self._run(session_id)
            finally:
                self._queue.task_done()

    def _run(self, session_id: str) -> None:
        session = self.store.get(session_id)
        if session is None:
            return
        self.store.update(
            session_id, status="processing", stage="starting", progress=0.0, error=None
        )

        def progress(stage: str, frac: float) -> None:
            self.store.update(session_id, stage=stage, progress=round(max(0.0, min(frac, 1.0)), 3))

        try:
            self.runner(
                self.store.video_path(session), self.store.analysis_dir(session_id), progress
            )
        except Exception as exc:
            logger.exception("analysis failed", extra={"session_id": session_id})
            self.store.update(
                session_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}"[:500],
                stage="failed",
            )
            logger.debug(
                "traceback", extra={"session_id": session_id, "tb": traceback.format_exc()}
            )
            return
        self.store.update(session_id, status="done", stage="done", progress=1.0)
