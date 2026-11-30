"""Smaller playback copy of a session video (for cheap long-term storage).

Timestamps match the pipeline's (`video.iter_frames`): the first video frame is t = 0, so
analysis times line up with the copy's currentTime in the browser.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

PLAYBACK_HEIGHT = 720
PLAYBACK_BIT_RATE = 1_800_000
AUDIO_BIT_RATE = 96_000


@dataclass(frozen=True)
class VideoSummary:
    width: int
    height: int
    duration_s: float
    bit_rate: float


def summarize(path: Path) -> VideoSummary:
    import av

    from tennisvision.video import rotation_of, upright_size

    rotation = rotation_of(path)
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        duration = float(c.duration / 1e6) if c.duration else float(v.duration * v.time_base)
        width, height = upright_size(v.codec_context.width, v.codec_context.height, rotation)
        return VideoSummary(
            width,
            height,
            duration,
            path.stat().st_size * 8 / max(duration, 1e-6),
        )


def needs_shrink(path: Path, *, max_height: int = PLAYBACK_HEIGHT) -> bool:
    """Taller than the playback size, or encoded well above the playback bit rate."""
    s = summarize(path)
    return s.height > max_height or s.bit_rate > PLAYBACK_BIT_RATE * 1.5


def scaled_size(width: int, height: int, max_height: int) -> tuple[int, int]:
    if height <= max_height:
        return width - width % 2, height - height % 2
    w = round(width * max_height / height / 2) * 2
    return w, max_height


def make_playback_copy(
    src_path: Path,
    out_path: Path,
    *,
    max_height: int = PLAYBACK_HEIGHT,
    bit_rate: int = PLAYBACK_BIT_RATE,
    codec: str = "h264_videotoolbox",
    progress: Callable[[float], None] = lambda frac: None,
) -> None:
    import av

    from tennisvision.video import rotation_of, upright_array, upright_size

    duration = max(summarize(src_path).duration_s, 1e-6)
    rotation = rotation_of(src_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(src_path)) as src, av.open(str(out_path), "w") as dst:
        vin = src.streams.video[0]
        vin.thread_type = "AUTO"
        ain = src.streams.audio[0] if src.streams.audio else None
        # Rotation flags are applied to the pixels: the copy carries no flag.
        width, height = scaled_size(
            *upright_size(vin.codec_context.width, vin.codec_context.height, rotation), max_height
        )
        try:
            vout = dst.add_stream(codec, rate=vin.average_rate or Fraction(30))
        except (av.FFmpegError, ValueError):  # type: ignore[attr-defined]
            vout = dst.add_stream("libx264", rate=vin.average_rate or Fraction(30))
        vout.width, vout.height = width, height
        vout.pix_fmt = "yuv420p"
        vout.bit_rate = bit_rate
        # Millisecond clock: phone video has a variable frame rate.
        vout.codec_context.time_base = Fraction(1, 1000)
        vout.time_base = Fraction(1, 1000)
        aout = None
        if ain is not None:
            aout = dst.add_stream("aac", rate=ain.rate)
            aout.layout = ain.layout.name
            aout.bit_rate = AUDIO_BIT_RATE
            aout.time_base = Fraction(1, ain.rate)

        v_t0: float | None = None
        last_ms = -1
        audio_next: int | None = None
        streams = [vin] + ([ain] if ain is not None else [])
        for packet in src.demux(*streams):
            for frame in packet.decode():
                if frame.time is None:
                    continue
                if isinstance(frame, av.VideoFrame):
                    if v_t0 is None:
                        v_t0 = frame.time
                    t = frame.time - v_t0
                    ms = round(t * 1000)
                    if ms <= last_ms:
                        continue
                    last_ms = ms
                    if rotation:
                        frame = av.VideoFrame.from_ndarray(
                            upright_array(frame.to_ndarray(format="rgb24"), rotation),
                            format="rgb24",
                        )
                    out = frame.reformat(width=width, height=height, format="yuv420p")
                    out.pts = ms
                    out.time_base = Fraction(1, 1000)
                    for p in vout.encode(out):
                        dst.mux(p)
                    progress(min(t / duration, 1.0))
                elif aout is not None and v_t0 is not None:
                    t = frame.time - v_t0
                    if t < 0:
                        continue
                    if audio_next is None:
                        audio_next = round(t * aout.rate)
                    frame.pts = audio_next
                    frame.time_base = Fraction(1, aout.rate)
                    audio_next += frame.samples
                    for p in aout.encode(frame):
                        dst.mux(p)
        for p in vout.encode():
            dst.mux(p)
        if aout is not None:
            for p in aout.encode():
                dst.mux(p)
