from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from tennisvision.video import fingerprint, iter_frames, probe

logger = logging.getLogger(__name__)

INDEX_FILE = "index.json"
INDEX_VERSION = 1


@dataclass(frozen=True)
class FrameIndex:
    version: int
    video_id: str
    source: str
    width: int
    height: int
    timestamps: list[float]

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    @property
    def fps(self) -> float:
        if self.frame_count < 2:
            return 0.0
        return (self.frame_count - 1) / (self.timestamps[-1] - self.timestamps[0])


class FrameCache:
    def __init__(self, directory: Path, index: FrameIndex):
        self.directory = directory
        self.index = index

    def frame_path(self, i: int) -> Path:
        if not 0 <= i < self.index.frame_count:
            raise IndexError(i)
        return self.directory / f"{i:06d}.jpg"

    @classmethod
    def load(cls, directory: Path) -> FrameCache | None:
        index_path = directory / INDEX_FILE
        if not index_path.exists():
            return None
        data = json.loads(index_path.read_text())
        if data.get("version") != INDEX_VERSION:
            return None
        return cls(directory, FrameIndex(**data))


def _save(image: Image.Image, path: Path, quality: int) -> None:
    image.save(path, format="JPEG", quality=quality)


def extract_frames(
    video: str | Path,
    cache_root: Path,
    *,
    quality: int = 90,
    force: bool = False,
) -> FrameCache:
    """Decode every frame to JPEG once; later calls reuse the cache."""
    video = Path(video)
    video_id = fingerprint(video)
    directory = cache_root / video_id / "frames"
    if not force and (cached := FrameCache.load(directory)) is not None:
        logger.info(
            "frame cache hit", extra={"video_id": video_id, "frames": cached.index.frame_count}
        )
        return cached

    directory.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    timestamps: list[float] = []
    with ThreadPoolExecutor() as pool:
        futures = []
        for frame in iter_frames(video):
            timestamps.append(round(frame.t, 6))
            futures.append(
                pool.submit(_save, frame.image, directory / f"{frame.index:06d}.jpg", quality)
            )
        for future in futures:
            future.result()

    index = FrameIndex(
        version=INDEX_VERSION,
        video_id=video_id,
        source=str(video.resolve()),
        width=info.width,
        height=info.height,
        timestamps=timestamps,
    )
    (directory / INDEX_FILE).write_text(json.dumps(asdict(index)))
    logger.info("frames extracted", extra={"video_id": video_id, "frames": index.frame_count})
    return FrameCache(directory, index)
