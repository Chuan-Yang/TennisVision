"""Pull loop: claim a queued session, analyze its video, publish results.

The Mac only makes outbound requests (Supabase + object storage), so it needs no tunnel
and jobs simply wait in the queue while it is off.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

Progress = Callable[[str, float], None]

EXPORTS = {
    "rallies.mp4": "video/mp4",
    "highlights.mp4": "video/mp4",
    "bounces.png": "image/png",
    "court_overlay.jpg": "image/jpeg",
}
STALE_UPLOAD_AGE = dt.timedelta(hours=24)
CLEANUP_EVERY_S = 600.0
PROGRESS_EVERY_S = 2.0


class Runner(Protocol):
    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None: ...


class DbLike(Protocol):
    def claim(self, worker: str) -> dict[str, Any] | None: ...
    def update(self, session_id: str, **fields: Any) -> None: ...
    def requeue_unfinished(self, worker: str) -> int: ...
    def stale_uploads(self, older_than: dt.timedelta) -> list[dict[str, Any]]: ...
    def delete(self, session_id: str) -> None: ...


class StorageLike(Protocol):
    def download(self, key: str, dest: Path) -> None: ...
    def upload(self, src: Path, key: str, content_type: str) -> None: ...
    def delete(self, key: str) -> None: ...
    def abort_upload(self, key: str, upload_id: str) -> None: ...


class Shrinker(Protocol):
    """Writes a smaller playback copy of `src` to `dest`; returns False when not needed."""

    def __call__(self, src: Path, dest: Path, progress: Callable[[float], None]) -> bool: ...


def pipeline_shrinker(src: Path, dest: Path, progress: Callable[[float], None]) -> bool:
    from tennisvision.playback import make_playback_copy, needs_shrink

    if not needs_shrink(src):
        return False
    make_playback_copy(src, dest, progress=progress)
    return True


NO_COURT = (
    "Couldn't find the tennis court in this video. Record in landscape from behind a "
    "baseline, a little above ground level, with the whole court (both baselines and "
    "sidelines) in view."
)


def failure_message(exc: Exception, video: Path | None = None) -> str:
    """What the session page shows when analysis fails."""
    if isinstance(exc, ValueError) and "no court model fit" in str(exc):
        return " ".join([NO_COURT, *video_hints(video)])[:1000]
    return f"{type(exc).__name__}: {exc}"[:500]


def video_hints(video: Path | None) -> list[str]:
    """Setup problems readable from the file alone (portrait, frame rate, resolution)."""
    if video is None or not video.exists():
        return []
    try:
        from tennisvision.setup_check import video_issues
        from tennisvision.video import probe

        info = probe(video)
        return [i.message for i in video_issues(info.avg_fps, info.width, info.height)]
    except Exception:
        return []


def finite_json(value: Any) -> Any:
    """Replace inf/NaN (valid in Python's json, rejected by the database API) with None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    return value


def session_prefix(session_id: str) -> str:
    return f"sessions/{session_id}"


class Worker:
    def __init__(
        self,
        db: DbLike,
        storage: StorageLike,
        runner: Runner,
        work_dir: Path,
        name: str,
        *,
        shrink: Shrinker = pipeline_shrinker,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.db = db
        self.storage = storage
        self.runner = runner
        self.work_dir = work_dir
        self.name = name
        self.shrink = shrink
        self.clock = clock
        self._last_cleanup = float("-inf")

    def start(self) -> None:
        requeued = self.db.requeue_unfinished(self.name)
        if requeued:
            logger.info("requeued interrupted sessions", extra={"count": requeued})

    def run_forever(self, poll_seconds: float) -> None:
        self.start()
        logger.info("worker started", extra={"worker": self.name})
        while True:
            try:
                worked = self.run_once()
            except Exception:
                logger.exception("worker loop error")
                worked = False
            if not worked:
                time.sleep(poll_seconds)

    def run_once(self) -> bool:
        """Process at most one session. Returns whether one was processed."""
        self._maybe_cleanup()
        row = self.db.claim(self.name)
        if row is None:
            return False
        self.process(row)
        return True

    def process(self, row: dict[str, Any]) -> None:
        sid = row["id"]
        job_dir = self.work_dir / sid
        out_dir = job_dir / "analysis"
        video = job_dir / f"video{Path(row['video_key']).suffix or '.mp4'}"
        logger.info("session claimed", extra={"session_id": sid, "worker": self.name})
        copy_key: str | None = None
        try:
            if job_dir.exists():
                shutil.rmtree(job_dir)
            self.db.update(sid, stage="downloading video", progress=0)
            self.storage.download(row["video_key"], video)
            report = self._progress(sid)
            self.runner(video, out_dir, report)
            copy_key, video_bytes = self._store_playback_copy(sid, video, report)
            report("saving results", 0.99)
            self._publish(sid, out_dir, copy_key or row["video_key"], video_bytes)
            # Only now, with the row pointing at the copy, is the original safe to drop.
            if copy_key and copy_key != row["video_key"]:
                self.storage.delete(row["video_key"])
        except Exception as exc:
            logger.exception("analysis failed", extra={"session_id": sid})
            if copy_key and copy_key != row["video_key"]:
                self._quietly(self.storage.delete, copy_key)
            self.db.update(sid, status="failed", stage="failed", error=failure_message(exc, video))
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    @staticmethod
    def _quietly(fn: Callable[..., Any], *args: Any) -> None:
        try:
            fn(*args)
        except Exception:
            logger.warning("cleanup failed", extra={"call": getattr(fn, "__name__", "?")})

    def _store_playback_copy(
        self, sid: str, video: Path, report: Progress
    ) -> tuple[str | None, int]:
        """Upload a smaller copy of the video; returns its key (None = keep the original).

        The original is deleted by the caller once the results row points at the copy.
        """
        copy = video.with_name("playback.mp4")
        try:
            if not self.shrink(video, copy, lambda f: report("compressing video", 0.9 + 0.09 * f)):
                return None, video.stat().st_size
            new_key = f"{session_prefix(sid)}/playback.mp4"
            self.storage.upload(copy, new_key, "video/mp4")
            logger.info(
                "video compressed",
                extra={
                    "session_id": sid,
                    "from_bytes": video.stat().st_size,
                    "to_bytes": copy.stat().st_size,
                },
            )
            return new_key, copy.stat().st_size
        except Exception:
            logger.exception(
                "video compression failed; keeping the original", extra={"session_id": sid}
            )
            return None, video.stat().st_size

    def _publish(self, sid: str, out_dir: Path, video_key: str, video_bytes: int) -> None:
        analysis = finite_json(json.loads((out_dir / "analysis.json").read_text()))
        meta_path = out_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        files = []
        stored = video_bytes
        for name, content_type in EXPORTS.items():
            path = out_dir / name
            if path.exists():
                self.storage.upload(path, f"{session_prefix(sid)}/{name}", content_type)
                files.append(name)
                stored += path.stat().st_size
        self.db.update(
            sid,
            status="done",
            stage="done",
            progress=1,
            error=None,
            analysis=analysis,
            video_meta=meta,
            files=sorted(files),
            video_key=video_key,
            stored_bytes=stored,
        )
        logger.info("session done", extra={"session_id": sid, "files": len(files)})

    def _progress(self, sid: str) -> Progress:
        last: dict[str, Any] = {"t": float("-inf"), "stage": None}

        def report(stage: str, frac: float) -> None:
            now = self.clock()
            if stage == last["stage"] and now - last["t"] < PROGRESS_EVERY_S:
                return
            last.update(t=now, stage=stage)
            try:
                self.db.update(sid, stage=stage, progress=round(max(0.0, min(frac, 1.0)), 3))
            except Exception:
                logger.warning("progress update failed", extra={"session_id": sid})

        return report

    def _maybe_cleanup(self) -> None:
        now = self.clock()
        if now - self._last_cleanup < CLEANUP_EVERY_S:
            return
        self._last_cleanup = now
        for row in self.db.stale_uploads(STALE_UPLOAD_AGE):
            try:
                if row.get("upload_id"):
                    self.storage.abort_upload(row["video_key"], row["upload_id"])
            except Exception:
                logger.warning("abort upload failed", extra={"session_id": row["id"]})
            self.db.delete(row["id"])
            logger.info("removed abandoned upload", extra={"session_id": row["id"]})
