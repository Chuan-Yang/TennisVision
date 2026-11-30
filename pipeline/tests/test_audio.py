from __future__ import annotations

import numpy as np
import pytest

from tennisvision.analyze import Analysis, refine_with_audio_hits
from tennisvision.audio import (
    DEFAULT_AV_OFFSET_S,
    estimate_av_offset,
    onset_envelope,
    pick_peaks,
    racket_hits,
)
from tennisvision.events import BallEvent

SR = 48000


def burst(freq: float, amp: float, dur: float = 0.04) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    return (amp * np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.008)).astype(np.float32)


def synth(events: list[tuple[float, float, float]], length_s: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.002, int(SR * length_s)).astype(np.float32)
    for t, freq, amp in events:
        b = burst(freq, amp)
        i = int(t * SR)
        y[i : i + len(b)] += b
    return y


def test_racket_hits_keeps_loud_pocks_drops_squeaks_and_quiet() -> None:
    y = synth(
        [
            (1.0, 2000, 0.4),
            (2.0, 2200, 0.35),
            (3.0, 6500, 0.4),
            (4.0, 2100, 0.03),
            (5.0, 1900, 0.3),
        ]
    )
    t, flux = onset_envelope(y, SR)
    peaks = pick_peaks(y, SR, t, flux)
    assert len(peaks) >= 4
    hits = racket_hits(peaks)
    assert [round(h.t) for h in hits] == [1, 2, 5]
    assert all(abs(h.t - round(h.t)) < 0.02 for h in hits)


def test_estimate_av_offset() -> None:
    video = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    audio = [v + 0.1 for v in video] + [9.0]
    assert estimate_av_offset(audio, video) == pytest.approx(0.1)
    assert estimate_av_offset(audio, video[:2]) == DEFAULT_AV_OFFSET_S
    assert estimate_av_offset([], video) == DEFAULT_AV_OFFSET_S


def test_refine_relabels_ambiguous_kinks_but_keeps_clear_bounces() -> None:
    ts = [i / 30 for i in range(300)]
    xy = np.full((300, 2), np.nan)
    events = [
        BallEvent("bounce", 30, 0, 0, 3.0, 0.95),
        BallEvent("bounce", 90, 0, 0, 3.0, 0.4),
    ]
    out = refine_with_audio_hits(events, xy, [1.0, 3.0], ts, 1280, search_min_kink=None)
    assert [(e.frame, e.kind) for e in out] == [(30, "hit"), (90, "bounce")]


def test_refine_searches_for_missing_bounce_between_hits() -> None:
    n = 120
    ts = [i / 30 for i in range(n)]
    xy = np.full((n, 2), np.nan)
    for f in range(30, 90):
        t = f - 60
        xy[f] = (400 + 4 * t, 450 - abs(t) * 1.2 + (0 if t < 0 else 0.5 * t))
    out = refine_with_audio_hits([], xy, [1.0, 3.0], ts, 1280, search_min_kink=1.0)
    assert [e.kind for e in out] == ["bounce"]
    assert abs(out[0].frame - 60) <= 2


def test_analysis_drops_audio_hits_at_bounces(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from tennisvision.analyze import build_analysis
    from tennisvision.calibration import CourtCalibration
    from tennisvision.frames import FrameCache, FrameIndex

    index = FrameIndex(1, "v", "src", 1280, 720, [i / 30 for i in range(300)])
    cache = FrameCache(tmp_path, index)
    calib = CourtCalibration(np.eye(3), 1280, 720, 0.0, 0.0)
    xy = np.full((300, 2), np.nan)
    events = [BallEvent("bounce", 60, 1.0, -5.0, 3.0, 0.5)]
    a: Analysis = build_analysis(cache, calib, xy, events, [1.0, 2.0, 4.0])
    assert [h.t for h in a.hits] == [1.0, 4.0]
    assert all(h.source == "audio" for h in a.hits)
