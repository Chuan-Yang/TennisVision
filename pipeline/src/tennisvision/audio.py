"""Racket-hit detection from the video's audio track.

A racket hit is a sharp, loud transient ("pock") with most energy around 1.5-3 kHz.
Shoe squeaks, ball bounces and far-away courts are quieter and/or higher pitched.
Steps: high-band spectral flux -> peak picking -> keep peaks that are loud relative to
the session's loudest hits and not too bright. Phone audio lags video by a roughly
constant amount; it is estimated against video-detected hits and removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_AV_OFFSET_S = 0.09


@dataclass(frozen=True)
class AudioPeak:
    t: float
    flux: float
    amplitude: float
    centroid_hz: float


def load_audio(path: str | Path) -> tuple[np.ndarray, int] | None:
    """Mono float32 samples and sample rate, or None if the video has no audio."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        chunks = []
        for frame in container.decode(stream):
            x = frame.to_ndarray().astype(np.float32)
            if frame.format.is_planar:
                chunks.append(x.mean(axis=0))
            else:
                chunks.append(x.reshape(-1, len(frame.layout.channels)).mean(axis=1))
        if not chunks:
            return None
        return np.concatenate(chunks), int(stream.rate)


def onset_envelope(
    y: np.ndarray,
    sr: int,
    *,
    band: tuple[float, float] = (1500.0, 8000.0),
    n: int = 1024,
    hop_s: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectral flux (rise in log magnitude) restricted to a frequency band."""
    hop = max(1, int(sr * hop_s))
    if len(y) < n:
        return np.zeros(0), np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * np.hanning(n).astype(
        np.float32
    )
    spec = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    logs = np.log1p(spec[:, (freqs >= band[0]) & (freqs <= band[1])] * 100)
    flux = np.r_[0.0, np.maximum(np.diff(logs, axis=0), 0).sum(axis=1)]
    t = (np.arange(len(flux)) * hop + n / 2) / sr
    return t, flux


def pick_peaks(
    y: np.ndarray,
    sr: int,
    t: np.ndarray,
    flux: np.ndarray,
    *,
    k_mad: float = 12.0,
    min_sep_s: float = 0.15,
) -> list[AudioPeak]:
    """Local maxima well above the noise floor, at least `min_sep_s` apart."""
    if len(flux) < 3:
        return []
    base = float(np.median(flux))
    thr = base + k_mad * float(np.median(np.abs(flux - base)))
    idx: list[int] = []
    for i in range(1, len(flux) - 1):
        if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            if idx and t[i] - t[idx[-1]] < min_sep_s:
                if flux[i] > flux[idx[-1]]:
                    idx[-1] = i
                continue
            idx.append(i)
    return [_describe(y, sr, float(t[i]), float(flux[i])) for i in idx]


def _describe(y: np.ndarray, sr: int, t: float, flux: float) -> AudioPeak:
    i = int(t * sr)
    seg = y[max(0, i - int(0.01 * sr)) : i + int(0.05 * sr)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    m = (f >= 100) & (f < 12000)
    centroid = float((spec[m] * f[m]).sum() / max(spec[m].sum(), 1e-12))
    return AudioPeak(t, flux, float(np.abs(seg).max()), centroid)


def racket_hits(
    peaks: list[AudioPeak],
    *,
    rel_loudness: float = 0.25,
    max_centroid_hz: float = 3300.0,
    top_n: int = 10,
) -> list[AudioPeak]:
    """Peaks that sound like racket contact. Loudness is relative to the session's
    loudest peaks, so recording gain does not matter."""
    if not peaks:
        return []
    loud = sorted((p.amplitude for p in peaks), reverse=True)[:top_n]
    min_amp = rel_loudness * float(np.median(loud))
    return [p for p in peaks if p.amplitude >= min_amp and p.centroid_hz <= max_centroid_hz]


def estimate_av_offset(
    audio_t: list[float], video_hit_t: list[float], *, max_diff_s: float = 0.3, min_pairs: int = 5
) -> float:
    """How much later audio hits occur than video hits (median of nearest pairs)."""
    if not audio_t or not video_hit_t:
        return DEFAULT_AV_OFFSET_S
    at = np.array(audio_t)
    diffs = []
    for v in video_hit_t:
        d = at - v
        j = int(np.argmin(np.abs(d)))
        if abs(d[j]) <= max_diff_s:
            diffs.append(float(d[j]))
    return float(np.median(diffs)) if len(diffs) >= min_pairs else DEFAULT_AV_OFFSET_S


def detect_hits(path: str | Path, video_hit_t: list[float]) -> tuple[list[float], float] | None:
    """Racket-hit times on the video timeline, plus the audio/video offset used."""
    loaded = load_audio(path)
    if loaded is None:
        return None
    y, sr = loaded
    t, flux = onset_envelope(y, sr)
    hits = racket_hits(pick_peaks(y, sr, t, flux))
    offset = estimate_av_offset([h.t for h in hits], video_hit_t)
    return [h.t - offset for h in hits], offset
