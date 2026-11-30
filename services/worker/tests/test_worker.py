from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

from tennisvision_worker.cloud import Storage
from tennisvision_worker.worker import NO_COURT, Progress, Worker, failure_message, finite_json


class FakeDb:
    def __init__(
        self, queue: list[dict[str, Any]] | None = None, stale: list[dict[str, Any]] | None = None
    ):
        self.queue = list(queue or [])
        self.stale = list(stale or [])
        self.updates: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[str] = []

    def claim(self, worker: str) -> dict[str, Any] | None:
        return self.queue.pop(0) if self.queue else None

    def update(self, session_id: str, **fields: Any) -> None:
        self.updates.append((session_id, fields))

    def requeue_unfinished(self, worker: str) -> int:
        return 0

    def stale_uploads(self, older_than: dt.timedelta) -> list[dict[str, Any]]:
        rows, self.stale = self.stale, []
        return rows

    def delete(self, session_id: str) -> None:
        self.deleted.append(session_id)

    def last(self) -> dict[str, Any]:
        return self.updates[-1][1]


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {"sessions/s1/video.mov": b"video-bytes"}
        self.aborted: list[tuple[str, str]] = []

    def download(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.objects[key])

    def upload(self, src: Path, key: str, content_type: str) -> None:
        self.objects[key] = src.read_bytes()

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def abort_upload(self, key: str, upload_id: str) -> None:
        self.aborted.append((key, upload_id))


class FakeRunner:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.videos: list[bytes] = []

    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None:
        self.videos.append(video.read_bytes())
        progress("tracking ball", 0.5)
        if self.fail:
            raise RuntimeError("detector exploded")
        out_dir.mkdir(parents=True)
        (out_dir / "analysis.json").write_text(json.dumps({"bounces": [{"t": 1.0}], "hits": []}))
        (out_dir / "meta.json").write_text(json.dumps({"width": 1280, "height": 720, "fps": 30.0}))
        (out_dir / "highlights.mp4").write_bytes(b"mp4")


ROW = {"id": "s1", "video_key": "sessions/s1/video.mov"}


def no_shrink(src: Path, dest: Path, progress: Any) -> bool:
    return False


def shrink_to_small(src: Path, dest: Path, progress: Any) -> bool:
    progress(0.5)
    dest.write_bytes(b"small")
    return True


def make(
    tmp_path: Path, db: FakeDb, runner: FakeRunner, shrink: Any = no_shrink
) -> tuple[Worker, FakeStorage]:
    storage = FakeStorage()
    return Worker(db, storage, runner, tmp_path, "test-mac", shrink=shrink), storage


def test_processes_queued_session_and_publishes_results(tmp_path: Path) -> None:
    db = FakeDb(queue=[dict(ROW)])
    runner = FakeRunner()
    worker, storage = make(tmp_path, db, runner)

    assert worker.run_once() is True

    assert runner.videos == [b"video-bytes"]
    done = db.last()
    assert done["status"] == "done"
    assert done["analysis"] == {"bounces": [{"t": 1.0}], "hits": []}
    assert done["video_meta"] == {"width": 1280, "height": 720, "fps": 30.0}
    assert done["files"] == ["highlights.mp4"]
    assert storage.objects["sessions/s1/highlights.mp4"] == b"mp4"
    assert any(f.get("stage") == "tracking ball" for _, f in db.updates)
    assert done["video_key"] == "sessions/s1/video.mov"
    assert done["stored_bytes"] == len(b"video-bytes") + len(b"mp4")
    assert not (tmp_path / "s1").exists()


def test_replaces_upload_with_smaller_playback_copy(tmp_path: Path) -> None:
    db = FakeDb(queue=[dict(ROW)])
    worker, storage = make(tmp_path, db, FakeRunner(), shrink=shrink_to_small)

    worker.run_once()

    done = db.last()
    assert done["video_key"] == "sessions/s1/playback.mp4"
    assert storage.objects["sessions/s1/playback.mp4"] == b"small"
    assert "sessions/s1/video.mov" not in storage.objects
    assert done["stored_bytes"] == len(b"small") + len(b"mp4")
    assert any(f.get("stage") == "compressing video" for _, f in db.updates)


def test_failed_compression_keeps_original(tmp_path: Path) -> None:
    def broken(src: Path, dest: Path, progress: Any) -> bool:
        raise RuntimeError("encoder missing")

    db = FakeDb(queue=[dict(ROW)])
    worker, storage = make(tmp_path, db, FakeRunner(), shrink=broken)

    worker.run_once()

    done = db.last()
    assert done["status"] == "done"
    assert done["video_key"] == "sessions/s1/video.mov"
    assert storage.objects["sessions/s1/video.mov"] == b"video-bytes"


def test_failure_marks_session_failed_and_cleans_up(tmp_path: Path) -> None:
    db = FakeDb(queue=[dict(ROW)])
    worker, _ = make(tmp_path, db, FakeRunner(fail=True))

    worker.run_once()

    failed = db.last()
    assert failed["status"] == "failed"
    assert "detector exploded" in failed["error"]
    assert not (tmp_path / "s1").exists()


def test_idle_when_queue_empty_and_removes_abandoned_uploads(tmp_path: Path) -> None:
    db = FakeDb(stale=[{"id": "old", "video_key": "sessions/old/video.mp4", "upload_id": "u1"}])
    worker, storage = make(tmp_path, db, FakeRunner())

    assert worker.run_once() is False
    assert storage.aborted == [("sessions/old/video.mp4", "u1")]
    assert db.deleted == ["old"]


def test_progress_updates_are_throttled(tmp_path: Path) -> None:
    now = [0.0]
    db = FakeDb()
    worker = Worker(
        db, FakeStorage(), FakeRunner(), tmp_path, "m", shrink=no_shrink, clock=lambda: now[0]
    )
    report = worker._progress("s1")

    report("tracking ball", 0.1)
    report("tracking ball", 0.2)
    now[0] = 5.0
    report("tracking ball", 0.3)
    report("cutting videos", 0.9)

    assert [f["progress"] for _, f in db.updates] == [0.1, 0.3, 0.9]


@pytest.fixture
def s3_storage() -> Storage:
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="tennisvision")
        yield Storage("https://s3.amazonaws.com", "us-east-1", "tennisvision", "k", "s")


def test_storage_round_trip(tmp_path: Path, s3_storage: Storage) -> None:
    src = tmp_path / "a.png"
    src.write_bytes(b"png")
    s3_storage.upload(src, "sessions/x/a.png", "image/png")
    s3_storage.download("sessions/x/a.png", tmp_path / "out" / "a.png")
    assert (tmp_path / "out" / "a.png").read_bytes() == b"png"


class InfRunner(FakeRunner):
    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None:
        super().__call__(video, out_dir, progress)
        (out_dir / "analysis.json").write_text(json.dumps({"shots": [{"speed": float("inf")}]}))


def test_non_finite_numbers_are_stored_as_null(tmp_path: Path) -> None:
    db = FakeDb(queue=[dict(ROW)])
    worker, _ = make(tmp_path, db, InfRunner())
    worker.run_once()
    assert db.last()["analysis"] == {"shots": [{"speed": None}]}
    assert finite_json([1.0, float("nan"), {"a": -float("inf")}]) == [1.0, None, {"a": None}]


def test_failed_save_keeps_original_and_drops_the_copy(tmp_path: Path) -> None:
    class FailingDb(FakeDb):
        def update(self, session_id: str, **fields: Any) -> None:
            if fields.get("status") == "done":
                raise RuntimeError("database down")
            super().update(session_id, **fields)

    db = FailingDb(queue=[dict(ROW)])
    worker, storage = make(tmp_path, db, FakeRunner(), shrink=shrink_to_small)
    worker.run_once()
    assert db.last()["status"] == "failed"
    assert storage.objects["sessions/s1/video.mov"] == b"video-bytes"
    assert "sessions/s1/playback.mp4" not in storage.objects


def test_no_court_failure_explains_how_to_film() -> None:
    assert failure_message(ValueError("no court model fit found")) == NO_COURT
    assert failure_message(RuntimeError("boom")) == "RuntimeError: boom"
