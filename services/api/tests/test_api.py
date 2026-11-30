from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tennisvision_api.app import Settings, create_app
from tennisvision_api.jobs import Progress


class FakeRunner:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list[Path] = []

    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None:
        self.calls.append(video)
        progress("tracking ball", 0.5)
        if self.fail:
            raise RuntimeError("detector exploded")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "analysis.json").write_text(
            json.dumps({"bounces": [], "hits": [], "rallies": []})
        )
        (out_dir / "meta.json").write_text(json.dumps({"width": 1280, "height": 720, "fps": 30.0}))
        (out_dir / "highlights.mp4").write_bytes(b"mp4")


def make_client(tmp_path: Path, runner: FakeRunner) -> TestClient:
    settings = Settings(data_dir=tmp_path, weights=tmp_path / "missing.pth")
    return TestClient(create_app(settings, runner=runner))


def upload(client: TestClient, name: str = "rally.mp4", data: bytes = b"video-bytes"):  # type: ignore[no-untyped-def]
    return client.post(
        "/api/sessions", files={"file": (name, data, "video/mp4")}, data={"title": "Sunday"}
    )


def test_upload_analyze_and_fetch_results(tmp_path: Path) -> None:
    runner = FakeRunner()
    with make_client(tmp_path, runner) as client:
        r = upload(client)
        assert r.status_code == 201
        sid = r.json()["id"]
        assert r.json()["title"] == "Sunday"
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]

        s = client.get(f"/api/sessions/{sid}").json()
        assert (s["status"], s["progress"]) == ("done", 1.0)
        assert runner.calls and runner.calls[0].read_bytes() == b"video-bytes"

        a = client.get(f"/api/sessions/{sid}/analysis").json()
        assert a["video"]["width"] == 1280
        assert a["files"] == ["highlights.mp4"]
        assert client.get(f"/api/sessions/{sid}/files/highlights.mp4").content == b"mp4"
        assert client.get(f"/api/sessions/{sid}/files/rallies.mp4").status_code == 404
        assert client.get(f"/api/sessions/{sid}/files/secret.txt").status_code == 404

        video = client.get(f"/api/sessions/{sid}/video", headers={"Range": "bytes=0-4"})
        assert video.status_code == 206
        assert video.content == b"video"

        assert [x["id"] for x in client.get("/api/sessions").json()] == [sid]


def test_failed_analysis_is_reported(tmp_path: Path) -> None:
    with make_client(tmp_path, FakeRunner(fail=True)) as client:
        sid = upload(client).json()["id"]
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
        s = client.get(f"/api/sessions/{sid}").json()
        assert s["status"] == "failed"
        assert "detector exploded" in s["error"]
        assert client.get(f"/api/sessions/{sid}/analysis").status_code == 404


@pytest.mark.parametrize(
    ("name", "data", "code"), [("notes.txt", b"x", 415), ("empty.mp4", b"", 400)]
)
def test_rejects_bad_uploads(tmp_path: Path, name: str, data: bytes, code: int) -> None:
    with make_client(tmp_path, FakeRunner()) as client:
        assert upload(client, name, data).status_code == code
        assert client.get("/api/sessions").json() == []


def test_delete_session_removes_files(tmp_path: Path) -> None:
    with make_client(tmp_path, FakeRunner()) as client:
        sid = upload(client).json()["id"]
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
        assert client.delete(f"/api/sessions/{sid}").status_code == 204
        assert client.get(f"/api/sessions/{sid}").status_code == 404
        assert not (tmp_path / "sessions" / sid).exists()


def test_unfinished_sessions_resume_on_restart(tmp_path: Path) -> None:
    from tennisvision_api.store import SessionStore

    store = SessionStore(tmp_path)
    s = store.create("old", "old.mp4")
    store.video_path(s).write_bytes(b"v")
    store.update(s.id, status="processing", progress=0.4)
    runner = FakeRunner()
    with make_client(tmp_path, runner) as client:
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
        assert client.get(f"/api/sessions/{s.id}").json()["status"] == "done"
    assert len(runner.calls) == 1


def test_reanalyze_requeues(tmp_path: Path) -> None:
    runner = FakeRunner()
    with make_client(tmp_path, runner) as client:
        sid = upload(client).json()["id"]
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
        assert client.post(f"/api/sessions/{sid}/reanalyze").status_code == 202
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
        assert client.get(f"/api/sessions/{sid}").json()["status"] == "done"
    assert len(runner.calls) == 2


def test_token_auth_and_cors(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        weights=tmp_path / "w",
        token="s3cret",
        cors_origins=("https://tv.example.vercel.app",),
    )
    with TestClient(create_app(settings, runner=FakeRunner())) as client:
        assert client.get("/api/health").json() == {"ok": True, "auth_required": True}
        r = client.get("/api/sessions", headers={"Origin": "https://tv.example.vercel.app"})
        assert r.status_code == 401
        assert r.headers["access-control-allow-origin"] == "https://tv.example.vercel.app"
        assert (
            client.get("/api/sessions", headers={"Authorization": "Bearer nope"}).status_code == 401
        )
        assert (
            client.get("/api/sessions", headers={"Authorization": "Bearer s3cret"}).status_code
            == 200
        )
        assert client.get("/api/status?token=s3cret").status_code == 200
        pre = client.options(
            "/api/sessions",
            headers={
                "Origin": "https://tv.example.vercel.app",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert pre.status_code == 200
        other = client.get("/api/sessions", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in other.headers


def test_chunked_upload(tmp_path: Path) -> None:
    runner = FakeRunner()
    settings = Settings(data_dir=tmp_path, weights=tmp_path / "w", chunk_bytes=4)
    data = b"0123456789"
    with TestClient(create_app(settings, runner=runner)) as client:
        r = client.post(
            "/api/uploads", json={"filename": "big.mp4", "size": len(data), "title": "Big"}
        )
        assert r.status_code == 201
        up = r.json()
        assert (up["chunk_bytes"], up["chunks"]) == (4, 3)
        uid = up["upload_id"]
        assert client.post(f"/api/uploads/{uid}/complete").status_code == 400
        for i in (2, 0, 1):
            chunk = data[i * 4 : (i + 1) * 4]
            assert client.put(f"/api/uploads/{uid}/chunks/{i}", content=chunk).status_code == 204
        assert client.put(f"/api/uploads/{uid}/chunks/1", content=b"xx").status_code == 400
        assert client.put(f"/api/uploads/{uid}/chunks/9", content=b"xxxx").status_code == 400
        s = client.post(f"/api/uploads/{uid}/complete")
        assert s.status_code == 201
        assert s.json()["title"] == "Big"
        client.app.state.worker.wait_idle()  # type: ignore[attr-defined]
    assert runner.calls[0].read_bytes() == data
    assert not any((tmp_path / "uploads").iterdir())


def test_chunked_upload_rejects_bad_requests(tmp_path: Path) -> None:
    with make_client(tmp_path, FakeRunner()) as client:
        assert client.post("/api/uploads", json={"filename": "a.txt", "size": 5}).status_code == 415
        assert client.post("/api/uploads", json={"filename": "a.mp4", "size": 0}).status_code == 413
        assert client.put("/api/uploads/../../etc/chunks/0", content=b"x").status_code == 404
        assert client.post("/api/uploads/doesnotexist/complete").status_code == 404
