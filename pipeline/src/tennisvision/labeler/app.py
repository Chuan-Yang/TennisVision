from __future__ import annotations

import logging
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tennisvision.court import COURT_KEYPOINTS
from tennisvision.frames import FrameCache
from tennisvision.labels import LabelError, LabelSet, load_labels, save_labels

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(cache: FrameCache, labels_path: Path) -> FastAPI:
    index = cache.index
    if labels_path.exists():
        load_labels(labels_path).normalized(index)
    write_lock = threading.Lock()

    app = FastAPI(title="TennisVision labeler")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/meta")
    def meta() -> dict[str, object]:
        return {
            "video_id": index.video_id,
            "source": index.source,
            "width": index.width,
            "height": index.height,
            "fps": index.fps,
            "timestamps": index.timestamps,
            "court_keypoints": list(COURT_KEYPOINTS),
            "labels_path": str(labels_path),
        }

    @app.get("/api/frames/{i}.jpg", include_in_schema=False)
    def frame(i: int) -> FileResponse:
        try:
            path = cache.frame_path(i)
        except IndexError:
            raise HTTPException(404, f"no frame {i}") from None
        return FileResponse(
            path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"}
        )

    @app.get("/api/labels")
    def get_labels() -> LabelSet:
        if labels_path.exists():
            return load_labels(labels_path).normalized(index)
        return LabelSet.empty(index)

    @app.put("/api/labels")
    def put_labels(labels: LabelSet) -> LabelSet:
        try:
            normalized = labels.normalized(index)
        except LabelError as exc:
            raise HTTPException(409, str(exc)) from None
        with write_lock:
            save_labels(normalized, labels_path)
        logger.info(
            "labels saved",
            extra={
                "events": len(normalized.events),
                "ball": len(normalized.ball),
                "path": str(labels_path),
            },
        )
        return normalized

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
