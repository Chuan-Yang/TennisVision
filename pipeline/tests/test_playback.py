from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from tennisvision.playback import make_playback_copy, scaled_size, summarize
from tennisvision.video import iter_frames


def write_clip(path: Path, frames: int = 20, size: tuple[int, int] = (640, 480)) -> None:
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(frames):
            img = np.full((size[1], size[0], 3), (i * 12) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = 500 + round(i * 1000 / 30)  # stream starts late, like phone video
            frame.time_base = Fraction(1, 1000)
            for p in stream.encode(frame):
                out.mux(p)
        for p in stream.encode():
            out.mux(p)


def test_scaled_size_keeps_aspect_and_even_dims() -> None:
    assert scaled_size(1920, 1080, 720) == (1280, 720)
    assert scaled_size(1080, 1920, 720) == (404, 720)
    assert scaled_size(1281, 719, 720) == (1280, 718)


def test_playback_copy_is_smaller_and_keeps_pipeline_timestamps(tmp_path: Path) -> None:
    src, dst = tmp_path / "src.mp4", tmp_path / "copy.mp4"
    write_clip(src)

    make_playback_copy(src, dst, max_height=240, bit_rate=200_000, codec="libx264")

    s = summarize(dst)
    assert (s.width, s.height) == (320, 240)
    expected = [f.t for f in iter_frames(src)]
    with av.open(str(dst)) as c:
        got = [float(f.time) for f in c.decode(c.streams.video[0])]
    assert len(got) == len(expected)
    assert got[0] == 0.0
    assert max(abs(a - b) for a, b in zip(got, expected, strict=True)) < 0.002


def test_upright_helpers_turn_portrait_flags() -> None:
    from tennisvision.video import upright_array, upright_size

    assert upright_size(1920, 1080, 270) == (1080, 1920)
    assert upright_size(1920, 1080, 180) == (1920, 1080)
    img = np.zeros((2, 3, 3), np.uint8)
    img[0, 0] = 255  # top-left
    turned = upright_array(img, 270)  # 90 degrees clockwise
    assert turned.shape == (3, 2, 3)
    assert turned[0, 1, 0] == 255  # top-left moves to top-right


def test_iter_frames_applies_rotation_flag(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from tennisvision import video

    src = tmp_path / "src.mp4"
    write_clip(src, frames=2, size=(64, 32))
    monkeypatch.setattr(video, "rotation_of", lambda path: 270)
    frame = next(video.iter_frames(src))
    assert frame.image.size == (32, 64)
