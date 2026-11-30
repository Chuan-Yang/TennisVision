from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image

FINGERPRINT_CHUNK = 1 << 20


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    codec: str
    duration_s: float
    avg_fps: float
    frame_count_estimate: int


@dataclass(frozen=True)
class DecodedFrame:
    index: int
    t: float
    image: Image.Image


def rotation_of(path: str | Path) -> int:
    """Display rotation (degrees counterclockwise: 0, 90, 180, 270) phones store as a flag
    instead of rotating the pixels. Frames must be turned by this to appear upright."""
    import av

    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            return round(float(getattr(frame, "rotation", 0) or 0) / 90) * 90 % 360
    return 0


def upright_size(width: int, height: int, rotation: int) -> tuple[int, int]:
    return (height, width) if rotation in (90, 270) else (width, height)


def upright_array(frame_rgb, rotation: int):  # type: ignore[no-untyped-def]
    """Rotate an HxWx3 array by the display rotation (counterclockwise)."""
    import numpy as np

    return np.ascontiguousarray(np.rot90(frame_rgb, k=rotation // 90)) if rotation else frame_rgb


def probe(path: str | Path) -> VideoInfo:
    import av

    path = Path(path)
    rotation = rotation_of(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or Fraction(0)
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = 0.0
        width, height = upright_size(
            stream.codec_context.width, stream.codec_context.height, rotation
        )
        return VideoInfo(
            path=path,
            width=width,
            height=height,
            codec=stream.codec_context.name,
            duration_s=duration,
            avg_fps=float(rate),
            frame_count_estimate=stream.frames or round(duration * float(rate)),
        )


def iter_frames(path: str | Path) -> Iterator[DecodedFrame]:
    """Yield frames in presentation order with their real timestamps.

    Phones record variable frame rate, so `t` comes from each frame's pts,
    never from index / fps.
    """
    import av

    rotation = rotation_of(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        t0: float | None = None
        for index, frame in enumerate(container.decode(stream)):
            t = frame.time if frame.time is not None else 0.0
            if t0 is None:
                t0 = t
            image = frame.to_image()
            if rotation:
                image = image.rotate(rotation, expand=True)
            yield DecodedFrame(index=index, t=t - t0, image=image)


def fingerprint(path: str | Path) -> str:
    """Cheap stable id: file size + hash of first and last 1 MiB."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_CHUNK))
        if size > FINGERPRINT_CHUNK:
            f.seek(max(size - FINGERPRINT_CHUNK, FINGERPRINT_CHUNK))
            h.update(f.read(FINGERPRINT_CHUNK))
    return h.hexdigest()[:16]
