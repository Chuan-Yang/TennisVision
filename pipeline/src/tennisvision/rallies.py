"""Rally segmentation, rally length, and dead-time-cut / highlight video export.

A rally is a run of ball events (hits and bounces) with no long silence. In play an
event happens every ~0.3-1.5 s; between rallies players pick up balls and reset, which
leaves a gap of 3.5 s or more. Using bounces as well as hits matters: quiet hits (the
far player's feed) are often missed by audio, but the ball still bounces.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Rally:
    index: int
    start_t: float
    end_t: float
    first_event_t: float
    last_event_t: float
    hits: int
    bounces: int
    shots: int

    @property
    def duration_s(self) -> float:
        return self.end_t - self.start_t


def segment_rallies(
    hit_t: Sequence[float],
    bounce_t: Sequence[float],
    *,
    video_end_t: float,
    dead_ball_t: Sequence[float] = (),
    ball_in_play: Callable[[float, float], bool] | None = None,
    ended_after_t: Sequence[float] = (),
    max_gap_s: float = 3.3,
    max_bridged_gap_s: float = 5.0,
    min_events: int = 2,
    lead_in_s: float = 1.5,
    tail_s: float = 1.5,
    default_tempo_s: float = 1.9,
) -> list[Rally]:
    """Group hits and bounces into rallies; lone events are noise, not rallies.

    Rally length (`shots`) cannot just count detections, since hits and bounces get
    missed. Rallies keep a steady tempo (one shot every ~1.9 s, measured from this
    session's hit gaps), so shots = span / tempo + 1, plus one when the rally opens
    with a bounce (the first hit, usually a quiet feed, was not heard). Never fewer
    than the hits or bounces actually detected.

    `dead_ball_t`: landings that end the point (net balls). The rally stops there even
    when the next feed follows quickly.

    `ended_after_t`: events (any kind) after which the point is known to be over, such
    as a hit after which the ball vanished.

    `ball_in_play(a, b)`: whether the ball was seen in play between two events. A
    silence longer than `max_gap_s` (missed hits and bounces) stays inside the rally
    when it is, up to `max_bridged_gap_s`.
    """
    events = sorted([(t, "hit") for t in hit_t] + [(t, "bounce") for t in bounce_t])
    dead = {round(t, 3) for t in dead_ball_t}
    over = {round(t, 3) for t in ended_after_t}
    groups: list[list[tuple[float, str]]] = []
    for ev in events:
        last = groups[-1][-1] if groups else None
        ended = last is not None and (
            (last[1] == "bounce" and round(last[0], 3) in dead) or round(last[0], 3) in over
        )
        gap = ev[0] - groups[-1][-1][0] if groups else float("inf")
        bridged = (
            ball_in_play is not None
            and gap <= max_bridged_gap_s
            and ball_in_play(groups[-1][-1][0], ev[0])
        )
        if groups and not ended and (gap <= max_gap_s or bridged):
            groups[-1].append(ev)
        else:
            groups.append([ev])
    groups = [g for g in groups if len(g) >= min_events]
    tempo = session_tempo(hit_t, default=default_tempo_s)

    rallies: list[Rally] = []
    for i, g in enumerate(groups):
        first, last = g[0][0], g[-1][0]
        next_first = groups[i + 1][0][0] if i + 1 < len(groups) else video_end_t
        start = max(0.0, first - lead_in_s, rallies[-1].end_t if rallies else 0.0)
        end = min(last + tail_s, next_first, video_end_t)
        hits = sum(1 for _, k in g if k == "hit")
        bounces = sum(1 for _, k in g if k == "bounce")
        by_tempo = round((last - first) / tempo) + 1 + int(g[0][1] == "bounce")
        rallies.append(
            Rally(
                index=i,
                start_t=round(start, 3),
                end_t=round(max(end, start), 3),
                first_event_t=round(first, 3),
                last_event_t=round(last, 3),
                hits=hits,
                bounces=bounces,
                shots=max(hits, bounces, by_tempo),
            )
        )
    return rallies


def session_tempo(
    hit_t: Sequence[float], *, default: float, lo: float = 1.0, hi: float = 2.8
) -> float:
    """Median time between consecutive in-rally hits."""
    hits = sorted(hit_t)
    gaps = [b - a for a, b in itertools.pairwise(hits) if lo < b - a < hi]
    return float(sorted(gaps)[len(gaps) // 2]) if len(gaps) >= 3 else default


def highlight_rallies(rallies: Sequence[Rally], count: int = 3) -> list[Rally]:
    """Longest rallies (by hits), returned in time order."""
    best = sorted(rallies, key=lambda r: (-r.shots, -r.duration_s))[:count]
    return sorted(best, key=lambda r: r.start_t)


def export_segments(
    video_path: Path,
    segments: Sequence[tuple[float, float]],
    out_path: Path,
    *,
    codec: str = "h264_videotoolbox",
    bit_rate: int = 8_000_000,
    max_height: int | None = None,
    progress: Callable[[float], None] = lambda frac: None,
) -> None:
    """Write the given [start, end) time ranges of a video, back to back, with audio.

    Re-encodes (cuts land on any frame, not just keyframes). Falls back to libx264 when
    the hardware encoder is unavailable.
    """
    import av

    segs = sorted((float(a), float(b)) for a, b in segments if b > a)
    if not segs:
        raise ValueError("nothing to export")
    total = sum(b - a for a, b in segs)

    def segment_offset(t: float) -> float | None:
        """Output time for source time t, or None if t is cut."""
        kept = 0.0
        for a, b in segs:
            if a <= t < b:
                return kept + (t - a)
            kept += b - a
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path)) as src, av.open(str(out_path), "w") as dst:
        vin = src.streams.video[0]
        ain = src.streams.audio[0] if src.streams.audio else None
        rate = vin.average_rate or Fraction(30)
        try:
            vout = dst.add_stream(codec, rate=rate)
        except (av.FFmpegError, ValueError):  # type: ignore[attr-defined]
            vout = dst.add_stream("libx264", rate=rate)
        from tennisvision.video import rotation_of, upright_array, upright_size

        rotation = rotation_of(video_path)
        width, height = upright_size(vin.codec_context.width, vin.codec_context.height, rotation)
        if max_height is not None:
            from tennisvision.playback import scaled_size

            width, height = scaled_size(width, height, max_height)
        vout.width, vout.height = width, height
        vout.pix_fmt = "yuv420p"
        vout.bit_rate = bit_rate
        # Millisecond clocks: phone video has a variable frame rate, and a nominal-fps
        # codec clock would round close frames onto the same tick.
        vout.codec_context.time_base = Fraction(1, 1000)
        vout.time_base = Fraction(1, 1000)
        aout = None
        if ain is not None:
            aout = dst.add_stream("aac", rate=ain.rate)
            aout.layout = ain.layout.name
            aout.time_base = Fraction(1, ain.rate)

        t0: float | None = None
        last_video_ms = -1
        audio_samples = 0
        streams = [vin] + ([ain] if ain is not None else [])
        for frame in src.decode(*streams):
            if frame.time is None:
                continue
            if t0 is None:
                t0 = frame.time
            t = frame.time - t0
            out_t = segment_offset(t)
            if out_t is None:
                continue
            if isinstance(frame, av.VideoFrame):
                ms = round(out_t * 1000)
                if ms <= last_video_ms:
                    continue
                last_video_ms = ms
                if rotation:
                    frame = av.VideoFrame.from_ndarray(
                        upright_array(frame.to_ndarray(format="rgb24"), rotation), format="rgb24"
                    )
                frame = frame.reformat(width=width, height=height, format="yuv420p")
                frame.pts = ms
                frame.time_base = Fraction(1, 1000)
                for packet in vout.encode(frame):
                    dst.mux(packet)
                progress(min(out_t / total, 1.0))
            elif aout is not None:
                frame.pts = audio_samples
                frame.time_base = Fraction(1, aout.rate)
                audio_samples += frame.samples
                for packet in aout.encode(frame):
                    dst.mux(packet)
        for packet in vout.encode():
            dst.mux(packet)
        if aout is not None:
            for packet in aout.encode():
                dst.mux(packet)
