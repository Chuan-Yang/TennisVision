from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from tennisvision.frames import FrameCache, extract_frames


def write_video(path: Path, pts_ms: list[int], size: tuple[int, int] = (96, 64)) -> Path:
    """Encode a small test video; each frame's pixel value encodes its index."""
    w, h = size
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(pts_ms):
            img = np.full((h, w, 3), (i * 8) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


CFR_PTS = [round(i * 1000 / 30) for i in range(30)]
VFR_PTS = [0, 33, 66, 120, 133, 166, 250, 283, 316, 350]


@pytest.fixture
def cfr_video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "cfr.mp4", CFR_PTS)


@pytest.fixture
def vfr_video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "vfr.mp4", VFR_PTS)


@pytest.fixture
def cache(cfr_video: Path, tmp_path: Path) -> FrameCache:
    return extract_frames(cfr_video, tmp_path / "cache")
