from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from tennisvision_api.auth import TokenAuthMiddleware
from tennisvision_api.jobs import Runner, Worker
from tennisvision_api.store import Session, SessionStore
from tennisvision_api.uploads import ChunkedUploads, UploadStart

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
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: (
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            *(o.strip() for o in os.environ.get("TV_CORS_ORIGINS", "").split(",") if o.strip()),
        )
    )
    # This project's Vercel deployments (production and previews).
    cors_origin_regex: str | None = field(
        default_factory=lambda: (
            os.environ.get("TV_CORS_ORIGIN_REGEX", r"https://tennisvision[-a-z0-9]*\.vercel\.app")
            or None
        )
    )
    # Shared secret required on every /api request except /api/health: TV_API_TOKEN, else
    # the contents of <data_dir>/api_token. Neither = open (local development only).
    token: str | None = field(default_factory=lambda: _token_from_env_or_file())
    max_upload_bytes: int = 4 << 30
    chunk_bytes: int = 16 << 20


def _token_from_env_or_file() -> str | None:
    if token := os.environ.get("TV_API_TOKEN"):
        return token
    path = Path(os.environ.get("TV_DATA_DIR", "data")) / "api_token"
    return path.read_text().strip() or None if path.exists() else None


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
    if settings.token:
        app.add_middleware(TokenAuthMiddleware, token=settings.token)
    # Added last so it wraps auth: 401 responses still carry CORS headers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_origin_regex=settings.cors_origin_regex,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    uploads = ChunkedUploads(settings.data_dir / "uploads", settings.chunk_bytes)

    def get_session(session_id: str) -> Session:
        s = store.get(session_id)
        if s is None:
            raise HTTPException(404, "session not found")
        return s

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "auth_required": bool(settings.token)}

    @app.get("/api/status")
    def status() -> dict[str, object]:
        """Authenticated check (the web app's connect screen uses it to verify the token)."""
        return {"ok": True, "detector_weights": settings.weights.exists()}

    @app.post("/api/uploads", status_code=201)
    def start_upload(body: UploadStart) -> dict[str, object]:
        if Path(body.filename).suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(415, f"unsupported file type; use {sorted(VIDEO_SUFFIXES)}")
        if not 0 < body.size <= settings.max_upload_bytes:
            raise HTTPException(413, "file too large or empty")
        up = uploads.start(body.filename, body.size, body.title)
        return {"upload_id": up.id, "chunk_bytes": uploads.chunk_bytes, "chunks": up.chunks}

    @app.put("/api/uploads/{upload_id}/chunks/{index}", status_code=204)
    async def put_chunk(upload_id: str, index: int, request: Request) -> None:
        data = await request.body()
        try:
            uploads.write_chunk(upload_id, index, data)
        except KeyError:
            raise HTTPException(404, "unknown upload") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/uploads/{upload_id}/complete", status_code=201)
    def complete_upload(upload_id: str) -> dict[str, object]:
        try:
            up = uploads.get(upload_id)
            uploads.check_complete(upload_id)
        except KeyError:
            raise HTTPException(404, "unknown upload") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        session = store.create(up.title.strip() or Path(up.filename).stem, up.filename)
        uploads.finish(upload_id, store.video_path(session))
        worker.submit(session)
        logger.info("session uploaded", extra={"session_id": session.id, "bytes": up.size})
        return session.as_dict()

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
