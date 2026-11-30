from __future__ import annotations

from pathlib import Path

import pytest
from conftest import CFR_PTS, VFR_PTS

from tennisvision.frames import FrameCache, extract_frames
from tennisvision.video import fingerprint, iter_frames, probe


def test_probe(cfr_video: Path) -> None:
    info = probe(cfr_video)
    assert (info.width, info.height) == (96, 64)
    assert info.codec == "mpeg4"
    assert info.duration_s == pytest.approx(1.0, abs=0.05)


def test_iter_frames_cfr_timestamps(cfr_video: Path) -> None:
    frames = list(iter_frames(cfr_video))
    assert [f.index for f in frames] == list(range(len(CFR_PTS)))
    assert [f.t for f in frames] == pytest.approx([p / 1000 for p in CFR_PTS], abs=1e-3)


def test_iter_frames_keeps_variable_frame_rate(vfr_video: Path) -> None:
    frames = list(iter_frames(vfr_video))
    assert [f.t for f in frames] == pytest.approx([p / 1000 for p in VFR_PTS], abs=1e-3)


def test_frames_decode_in_presentation_order(cfr_video: Path) -> None:
    values = [f.image.getpixel((48, 32))[0] for f in iter_frames(cfr_video)]
    assert values == pytest.approx([(i * 8) % 256 for i in range(len(CFR_PTS))], abs=6)


def test_fingerprint_stable_and_content_sensitive(cfr_video: Path, vfr_video: Path) -> None:
    assert fingerprint(cfr_video) == fingerprint(cfr_video)
    assert fingerprint(cfr_video) != fingerprint(vfr_video)


def test_extract_writes_frames_and_index(cfr_video: Path, tmp_path: Path) -> None:
    cache = extract_frames(cfr_video, tmp_path / "cache")
    assert cache.index.frame_count == len(CFR_PTS)
    assert cache.index.fps == pytest.approx(30, rel=0.02)
    assert all(cache.frame_path(i).exists() for i in range(cache.index.frame_count))
    with pytest.raises(IndexError):
        cache.frame_path(len(CFR_PTS))


def test_extract_reuses_cache_unless_forced(cfr_video: Path, tmp_path: Path) -> None:
    first = extract_frames(cfr_video, tmp_path / "cache")
    marker = first.frame_path(0)
    marker.write_bytes(b"sentinel")
    assert extract_frames(cfr_video, tmp_path / "cache").frame_path(0).read_bytes() == b"sentinel"
    extract_frames(cfr_video, tmp_path / "cache", force=True)
    assert marker.read_bytes() != b"sentinel"


def test_cache_load_missing_returns_none(tmp_path: Path) -> None:
    assert FrameCache.load(tmp_path / "nope") is None
