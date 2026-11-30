from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from tennisvision_api.jobs import Runner, Worker
from tennisvision_api.store import Session, SessionStore

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}
EXPORT_FILES = {"rallies.mp4", "highlights.mp4", "bounces.png", "court_overlay.jpg"}
UPLOAD_CHUNK = 1 << 20


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("TV_DATA_DIR", "data")).resolve()
    )
    weights: Path = field(
        default_factory=lambda: Path(
            os.environ.get("TV_WASB_WEIGHTS", "data/models/wasb/wasb_tennis_best.pth.tar")
        ).resolve()
    )
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_upload_bytes: int = 4 << 30


def create_app(settings: Settings | None = None, runner: Runner | None = None) -> FastAPI:
    settings = settings or Settings()
    store = SessionStore(settings.data_dir)
    if runner is None:
        from tennisvision_api.pipeline_runner import PipelineRunner

        runner = PipelineRunner(settings.weights, settings.data_dir / "cache")
    worker = Worker(store, runner)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="TennisVision API", lifespan=lifespan)
    app.state.store = store
    app.state.worker = worker
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_session(session_id: str) -> Session:
        s = store.get(session_id)
        if s is None:
            raise HTTPException(404, "session not found")
        return s

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "detector_weights": settings.weights.exists()}

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, object]]:
        return [s.as_dict() for s in store.list()]

    @app.post("/api/sessions", status_code=201)
    async def create_session(file: UploadFile, title: str = Form("")) -> dict[str, object]:
        name = Path(file.filename or "video.mp4").name
        if Path(name).suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(415, f"unsupported file type; use {sorted(VIDEO_SUFFIXES)}")
        session = store.create(title.strip() or Path(name).stem, name)
        dest = store.video_path(session)
        written = 0
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(UPLOAD_CHUNK):
                    written += len(chunk)
                    if written > settings.max_upload_bytes:
                        raise HTTPException(413, "file too large")
                    out.write(chunk)
        except BaseException:
            store.delete(session.id)
            raise
        if written == 0:
            store.delete(session.id)
            raise HTTPException(400, "empty upload")
        worker.submit(session)
        logger.info("session uploaded", extra={"session_id": session.id, "bytes": written})
        return session.as_dict()

    @app.get("/api/sessions/{session_id}")
    def read_session(session_id: str) -> dict[str, object]:
        return get_session(session_id).as_dict()

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> None:
        s = get_session(session_id)
        if s.status == "processing":
            raise HTTPException(409, "session is being analyzed")
        store.delete(session_id)

    @app.post("/api/sessions/{session_id}/reanalyze", status_code=202)
    def reanalyze(session_id: str) -> dict[str, object]:
        s = get_session(session_id)
        if s.status in ("queued", "processing"):
            raise HTTPException(409, "already queued")
        store.update(session_id, status="queued", stage="", progress=0.0, error=None)
        worker.submit(s)
        return get_session(session_id).as_dict()

    @app.get("/api/sessions/{session_id}/analysis")
    def read_analysis(session_id: str) -> dict[str, object]:
        get_session(session_id)
        path = store.analysis_dir(session_id) / "analysis.json"
        if not path.exists():
            raise HTTPException(404, "analysis not ready")
        data = json.loads(path.read_text())
        meta = store.analysis_dir(session_id) / "meta.json"
        if meta.exists():
            data["video"] = json.loads(meta.read_text())
        data["files"] = sorted(
            f for f in EXPORT_FILES if (store.analysis_dir(session_id) / f).exists()
        )
        return data

    @app.get("/api/sessions/{session_id}/video")
    def read_video(session_id: str) -> FileResponse:
        s = get_session(session_id)
        path = store.video_path(s)
        if not path.exists():
            raise HTTPException(404, "video missing")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/sessions/{session_id}/files/{name}")
    def read_file(session_id: str, name: str) -> FileResponse:
        get_session(session_id)
        if name not in EXPORT_FILES:
            raise HTTPException(404, "unknown file")
        path = store.analysis_dir(session_id) / name
        if not path.exists():
            raise HTTPException(404, "file not ready")
        return FileResponse(path, filename=name if name.endswith(".mp4") else None)

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    host = os.environ.get("TV_API_HOST", "127.0.0.1")
    port = int(os.environ.get("TV_API_PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)
