"""End-to-end M1 analysis: court calibration -> ball track -> bounces in court meters."""

from __future__ import annotations

import itertools
import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from tennisvision.audio import detect_hits
from tennisvision.calibration import (
    MODEL_LINES,
    CourtCalibration,
    calibrate,
    draw_calibration,
    region_of_interest,
    video_backgrounds,
)
from tennisvision.camera import Camera, camera_from_calibration
from tennisvision.court import DOUBLES_WIDTH, LENGTH, in_singles_court
from tennisvision.events import BallEvent, clean_track, detect_events
from tennisvision.flight import predict_landing
from tennisvision.frames import FrameCache
from tennisvision.labels import BallPoint, Event, LabelSet
from tennisvision.rallies import Rally, segment_rallies
from tennisvision.setup_check import setup_report
from tennisvision.speed import Landing, ShotSpeed, shot_speeds

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Bounce:
    frame: int
    t: float
    img_x: float
    img_y: float
    court_x: float
    court_y: float
    half: str
    in_singles: bool
    result: str = ""
    speed_kmh: float | None = None
    predicted: bool = False


@dataclass(frozen=True)
class Hit:
    frame: int
    t: float
    img_x: float | None
    img_y: float | None
    source: str = "video"


@dataclass
class Analysis:
    video_id: str
    calibration_residual_px: float
    ball_frames: int
    frame_count: int
    bounces: list[Bounce]
    hits: list[Hit]
    audio_av_offset_s: float | None = None
    rallies: list[Rally] = field(default_factory=list)
    shots: list[ShotSpeed] = field(default_factory=list)
    setup: dict[str, object] | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


BallDetector = Callable[[FrameCache, np.ndarray, CourtCalibration], np.ndarray]


def run(
    cache: FrameCache,
    detect_ball: BallDetector,
    out_dir: Path,
    *,
    video_path: Path | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Analysis:
    """`detect_ball(cache, background_bgr, calib)` returns per-frame (x, y, ...), NaN rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    progress("calibrating court")
    backgrounds = video_backgrounds(cache)
    background = backgrounds[0]
    calib = calibrate(backgrounds)
    calib.save(out_dir / "court.json")
    cv2.imwrite(str(out_dir / "court_overlay.jpg"), draw_calibration(background, calib))

    progress("detecting ball")
    raw = detect_ball(cache, background, calib)
    analysis, xy, events = analyze_track(
        cache, calib, raw, video_path=video_path, progress=progress
    )
    analysis.setup = setup_report(
        cache.index.timestamps,
        cache.index.width,
        cache.index.height,
        calib,
        _camera_or_none(calib),
    ).as_dict()
    np.save(out_dir / "ball_xy.npy", xy)
    (out_dir / "analysis.json").write_text(json.dumps(analysis.as_dict(), indent=2))
    (out_dir / "predictions.labels.json").write_text(
        to_labelset(cache, xy, events).model_dump_json(indent=2, exclude_none=True)
    )
    cv2.imwrite(str(out_dir / "bounces.png"), draw_bounce_map(analysis.bounces))
    return analysis


def analyze_track(
    cache: FrameCache,
    calib: CourtCalibration,
    raw: np.ndarray,
    *,
    video_path: Path | None = None,
    audio_hits: tuple[list[float], float] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[Analysis, np.ndarray, list[BallEvent]]:
    """Everything after ball detection: events, hits, bounces, rallies, speeds.

    `audio_hits` (times, offset) can be passed to skip re-reading the audio.
    """
    cell = max(1, round(4 * cache.index.width / REFERENCE_WIDTH))
    xy = clean_track(raw[:, :2], region_of_interest(calib), cell_px=cell)

    progress("finding bounces and hits")
    events = detect_events_scaled(xy, cache.index.width)
    hits_t: list[float] = []
    av_offset: float | None = None
    found = audio_hits
    if found is None and video_path is not None:
        progress("listening for racket hits")
        found = detect_hits(
            video_path, [cache.index.timestamps[e.frame] for e in events if e.kind == "hit"]
        )
    if found is not None:
        hits_t, av_offset = found
        events = refine_with_audio_hits(
            events, xy, hits_t, cache.index.timestamps, cache.index.width
        )
    analysis = build_analysis(cache, calib, xy, events, hits_t)
    analysis.audio_av_offset_s = None if av_offset is None else round(av_offset, 3)
    camera = _camera_or_none(calib)
    if camera is not None:
        progress("predicting hidden landings")
        analysis.bounces = add_predicted_landings(
            analysis, xy, camera, cache.index.timestamps, cache.index.width
        )
    in_play = ball_in_play_check(xy, cache.index.timestamps, calib)
    analysis.rallies = rallies_for(analysis, cache.index.timestamps, in_play=in_play)
    if camera is not None:
        analysis.shots = shot_speeds(
            [(h.t, h.frame) for h in analysis.hits],
            [Landing(b.t, b.court_x, b.court_y, b.img_x, b.img_y) for b in analysis.bounces],
            xy,
            camera,
        )
        analysis.bounces = attach_shots(analysis.bounces, analysis.shots)
        analysis.bounces = add_unreturned_net_balls(analysis, xy, camera, cache.index.timestamps)
        # Now that landings are called in/out/net, a dead ball ends its rally.
        vanished = vanished_after_hits(analysis, xy, cache.index.timestamps, analysis.rallies)
        analysis.rallies = rallies_for(
            analysis,
            cache.index.timestamps,
            split_at_dead_balls=True,
            in_play=in_play,
            ended_after_t=vanished,
        )
    return analysis, xy, events


def add_predicted_landings(
    analysis: Analysis, xy: np.ndarray, camera: Camera, timestamps: list[float], width: int
) -> list[Bounce]:
    """Near-side landings a player hid, predicted from the ball's flight (`flight`).

    Before each hit, the shot it returns must have landed. When the last event before
    the hit is not already a near-side landing, fit the flight seen since that event
    and fly it to the ground. Predicted landings are marked `predicted`.
    """
    ts = np.asarray(timestamps)
    out = list(analysis.bounces)
    events = sorted(
        [(h.t, "hit", "") for h in analysis.hits] + [(b.t, "bounce", b.half) for b in out]
    )
    for i, (t, kind, _) in enumerate(events):
        if kind != "hit" or i == 0:
            continue
        prev_t, prev_kind, prev_half = events[i - 1]
        if prev_kind == "bounce" and prev_half == "near":
            continue
        if t - prev_t < 0.3:
            continue
        # A rally's first shot can follow a long pause; only the last 3 s can matter.
        after = max(prev_t, t - 3.0)
        p = predict_landing(xy, ts, camera, after, t, max_rms_px=3.0 * width / 1280)
        if p is None or not plausible_bounce(p.x, p.y):
            continue
        img = camera.project(np.array([[p.x, p.y, 0.0]]))[0]
        out.append(
            Bounce(
                frame=int(np.clip(np.searchsorted(ts, p.t), 0, len(ts) - 1)),
                t=p.t,
                img_x=round(float(img[0]), 1),
                img_y=round(float(img[1]), 1),
                court_x=p.x,
                court_y=p.y,
                half="near" if p.y < 0 else "far",
                in_singles=in_singles_court(p.x, p.y),
                predicted=True,
            )
        )
    return sorted(out, key=lambda b: b.t)


def dead_balls(bounces: list[Bounce]) -> list[float]:
    """Landings that end the point. Only net balls: after an out, players often still
    play the ball, so an out does not end the rally on its own."""
    return [b.t for b in bounces if b.result == "net"]


# Between rallies the ball is collected or tapped back; in a rally it flies court to
# court. On Session2 a missed-detections silence inside a rally showed 469 px of
# vertical travel and 3 net crossings; real breaks at most 201 px.
IN_PLAY_CROSSINGS = 2
IN_PLAY_TRAVEL_FRAC = 0.3


def ball_in_play_check(
    xy: np.ndarray, timestamps: list[float], calib: CourtCalibration
) -> Callable[[float, float], bool]:
    """`(a, b) -> bool`: was the ball seen flying across the net between two times?"""
    ts = np.asarray(timestamps)
    (lx, ly), (rx, ry) = calib.to_image(np.array([[-6.4, 0.0], [6.4, 0.0]]))

    def in_play(a: float, b: float) -> bool:
        f = np.flatnonzero((ts > a + 0.2) & (ts < b - 0.2))
        seen = f[~np.isnan(xy[f, 0])]
        if len(seen) < 2:
            return False
        px, py = xy[seen, 0], xy[seen, 1]
        net_row = ly + (ry - ly) * (px - lx) / (rx - lx)
        far = (py < net_row).astype(int)
        crossings = int(np.sum(np.diff(far) != 0))
        travel = float(np.nanmax(py) - np.nanmin(py))
        return crossings >= IN_PLAY_CROSSINGS and travel >= IN_PLAY_TRAVEL_FRAC * calib.height

    return in_play


# The ball vanishing right after a hit means the point is over (into the net or out of
# view) only when the tracker normally sees it: on Session2 (59% of rally frames seen)
# this marks exactly SwingVision's unseen net ball and a rally end; on a 30 fps
# low-camera clip (35% seen) the ball vanishes mid-rally all the time.
VANISH_S = 1.4
VANISH_MIN_GAP_S = 1.5
VANISH_MIN_VISIBILITY = 0.5


def vanished_after_hits(
    analysis: Analysis, xy: np.ndarray, timestamps: list[float], rallies: list[Rally]
) -> list[float]:
    """Hits after which the ball is not seen at all and nothing happens for a while."""
    ts = np.asarray(timestamps)
    seen = ~np.isnan(xy[:, 0])
    in_rally = np.zeros(len(ts), bool)
    for r in rallies:
        in_rally |= (ts >= r.first_event_t) & (ts <= r.last_event_t)
    if not in_rally.any() or seen[in_rally].mean() < VANISH_MIN_VISIBILITY:
        return []
    events = sorted([h.t for h in analysis.hits] + [b.t for b in analysis.bounces])
    out = []
    for h in analysis.hits:
        later = [e for e in events if e > h.t + 0.05]
        if later and later[0] - h.t < VANISH_MIN_GAP_S:
            continue
        window = (ts > h.t + 0.1) & (ts < h.t + VANISH_S)
        if window.any() and not seen[window].any():
            out.append(h.t)
    return out


def rallies_for(
    analysis: Analysis,
    timestamps: list[float],
    *,
    split_at_dead_balls: bool = False,
    in_play: Callable[[float, float], bool] | None = None,
    ended_after_t: list[float] | None = None,
) -> list[Rally]:
    return segment_rallies(
        [h.t for h in analysis.hits],
        [b.t for b in analysis.bounces],
        video_end_t=float(timestamps[-1]),
        dead_ball_t=dead_balls(analysis.bounces) if split_at_dead_balls else (),
        ball_in_play=in_play,
        ended_after_t=ended_after_t or (),
    )


def attach_shots(bounces: list[Bounce], shots: list[ShotSpeed]) -> list[Bounce]:
    """Give each landing its shot's speed and result; net balls move to the net line.

    `half` stays "the half opposite the hitter" so the UI can tell whose shot it was.
    """
    by_t = {round(s.bounce_t, 3): s for s in shots}
    out = []
    for b in bounces:
        s = by_t.get(round(b.t, 3))
        if s is None:
            out.append(replace(b, result="in" if b.in_singles else "out"))
            continue
        half = "far" if s.hitter == "near" else "near"
        out.append(
            replace(
                b,
                court_x=s.bounce_x,
                court_y=s.bounce_y,
                half=half,
                in_singles=s.result == "in",
                result=s.result,
                speed_kmh=s.speed_kmh,
            )
        )
    return out


# Where the ball is shortly after a rally-ending hit tells a net ball apart: it drops
# and rolls by the net, while a ball that cleared is over the other court or lost.
NET_WINDOW_S = (0.8, 2.2)
NET_NEAR_M = 3.0
NET_MIN_POINTS = 2


def net_evidence(
    xy: np.ndarray, ts: np.ndarray, camera: Camera, hit_t: float
) -> tuple[float, float] | None:
    """(court x, time) of the ball resting by the net after a hit, or None.

    Tracked points in the window after the hit are put on the ground; points that land
    off the court area are airborne or clutter and are dropped. It is a net ball when
    the rest sit, in the median, within NET_NEAR_M of the net. Requiring the net (not
    just the hitter's side) keeps balls lying around the baselines from counting.
    """
    f0, f1 = (int(np.searchsorted(ts, hit_t + w)) for w in NET_WINDOW_S)
    pts, times = [], []
    for f in np.flatnonzero(~np.isnan(xy[f0:f1, 0])) + f0:
        g = camera.point_on_plane_z(float(xy[f, 0]), float(xy[f, 1]), 0.0)
        if g is not None and abs(g[0]) < 8.0 and abs(g[1]) < 15.0:
            pts.append(g[:2])
            times.append(float(ts[f]))
    if len(pts) < NET_MIN_POINTS:
        return None
    ground = np.array(pts)
    if abs(float(np.median(ground[:, 1]))) >= NET_NEAR_M:
        return None
    first = next(i for i, p in enumerate(ground) if abs(p[1]) < NET_NEAR_M)
    return float(np.median(ground[:, 0])), times[first]


def add_unreturned_net_balls(
    analysis: Analysis, xy: np.ndarray, camera: Camera, timestamps: list[float]
) -> list[Bounce]:
    """A rally that ends on a hit with no landing after it, and the ball then seen by the
    net (`net_evidence`), ended in the net: place one on the net line.

    Without that evidence the rally just ends with no landing. Most such endings are a
    ball lost out of frame or an untracked return, not a net ball. Hitter: whoever
    received the previous landing.
    """
    ts = np.asarray(timestamps)
    shot_hits = {round(s.hit_t, 3) for s in analysis.shots}
    out = list(analysis.bounces)
    for rally in analysis.rallies:
        hits = [h for h in analysis.hits if rally.first_event_t <= h.t <= rally.last_event_t]
        if not hits or round(hits[-1].t, 3) in shot_hits:
            continue
        last = hits[-1]
        if any(last.t < b.t <= last.t + 2.5 for b in analysis.bounces):
            continue
        evidence = net_evidence(xy, ts, camera, last.t)
        if evidence is None:
            continue
        x_net, t = evidence
        before = [b for b in analysis.bounces if b.t < last.t]
        hitter = before[-1].half if before else "near"
        frame = int(np.clip(np.searchsorted(ts, t), 0, len(ts) - 1))
        out.append(
            Bounce(
                frame=frame,
                t=round(t, 3),
                img_x=-1.0,
                img_y=-1.0,
                court_x=round(x_net, 3),
                court_y=0.0,
                half="far" if hitter == "near" else "near",
                in_singles=False,
                result="net",
            )
        )
    return sorted(out, key=lambda b: b.t)


def plausible_bounce(
    court_x: float, court_y: float, *, side_m: float = 2.5, near_m: float = 2.5, far_m: float = 8.0
) -> bool:
    """A bounce is on the ground, so it must project onto our court (plus margin). Kinks
    in the air (far-side hits) or on a neighboring court project far outside it. The far
    margin is wide because the far half is compressed into a few pixels, where a pixel of
    error is meters on court."""
    half_w, half_l = DOUBLES_WIDTH / 2, LENGTH / 2
    return abs(court_x) <= half_w + side_m and -half_l - near_m <= court_y <= half_l + far_m


BOUNCE_CENTER_HEIGHT_M = 0.15


def _camera_or_none(calib: CourtCalibration) -> Camera | None:
    try:
        return camera_from_calibration(calib)
    except ValueError:
        return None


def bounce_on_court(
    px: float, py: float, calib: CourtCalibration, camera: Camera | None
) -> tuple[float, float]:
    """Court position of a bounce seen at pixel (px, py).

    The detected point is the ball's center (3.3 cm up), raised a little more by motion
    blur and by catching the bounce up to a frame early. From a low camera the far
    court is seen at a grazing angle, where treating that point as ground contact
    pushes bounces meters too deep. So intersect the camera ray with a plane at the
    effective center height (fitted on the reference clips: 0.15 m fixes near and far
    halves alike) rather than with the ground.
    """
    if camera is not None:
        p = camera.point_on_plane_z(px, py, BOUNCE_CENTER_HEIGHT_M)
        if p is not None:
            return float(p[0]), float(p[1])
    x, y = calib.to_court(np.array([[px, py]]))[0]
    return float(x), float(y)


def first_bounces_only(
    bounces: list[Bounce], hits: list[Hit], *, max_gap_s: float = 1.5
) -> list[Bounce]:
    """Keep each shot's landing spot; drop the ball's later bounces.

    A bounce is a follow-up when the previous kept bounce is on the same half, less than
    `max_gap_s` earlier, with no detected hit in between. A rally alternates halves, so a
    missed hit still leaves the next shot's bounce on the other half.
    """
    hit_times = sorted(h.t for h in hits)
    kept: list[Bounce] = []
    for b in sorted(bounces, key=lambda b: b.t):
        if kept:
            prev = kept[-1]
            hit_between = any(prev.t < t < b.t for t in hit_times)
            if b.half == prev.half and b.t - prev.t < max_gap_s and not hit_between:
                continue
        kept.append(b)
    return kept


def build_analysis(
    cache: FrameCache,
    calib: CourtCalibration,
    xy: np.ndarray,
    events: list[BallEvent],
    audio_hits: list[float] | None = None,
    *,
    same_hit_s: float = 0.15,
    video_hit_min_ratio: float = float("inf"),
) -> Analysis:
    """Audio hits, when available, are the hit list, minus ones that coincide with a
    bounce (a loud landing). Video hits are used when there is no audio; with audio,
    only video hits at least `video_hit_min_ratio` are added (off by default: on the
    reference clips they cost more precision than they added recall)."""
    ts = cache.index.timestamps
    ts_arr = np.asarray(ts)
    camera = _camera_or_none(calib)
    bounces: list[Bounce] = []
    hits: list[Hit] = []
    bounce_t = [ts[e.frame] for e in events if e.kind == "bounce"]
    audio_hits = [t for t in audio_hits or [] if all(abs(t - b) > same_hit_s for b in bounce_t)]
    for t in audio_hits:
        f = int(np.clip(np.searchsorted(ts_arr, t), 0, len(ts) - 1))
        x, y = (
            (None, None)
            if np.isnan(xy[f, 0])
            else (round(float(xy[f, 0]), 1), round(float(xy[f, 1]), 1))
        )
        hits.append(Hit(f, round(float(t), 3), x, y, "audio"))
    for e in events:
        if e.kind == "hit":
            confident = not audio_hits or e.speed_ratio >= video_hit_min_ratio
            if confident and not any(abs(ts[e.frame] - t) <= same_hit_s for t in audio_hits):
                hits.append(Hit(e.frame, round(ts[e.frame], 3), round(e.x, 1), round(e.y, 1)))
            continue
        cx, cy = bounce_on_court(e.x, e.y, calib, camera)
        if not plausible_bounce(cx, cy):
            continue
        bounces.append(
            Bounce(
                frame=e.frame,
                t=round(ts[e.frame], 3),
                img_x=round(e.x, 1),
                img_y=round(e.y, 1),
                court_x=round(cx, 3),
                court_y=round(cy, 3),
                half="far" if cy > 0 else "near",
                in_singles=in_singles_court(cx, cy),
            )
        )
    bounces = first_bounces_only(bounces, hits)
    return Analysis(
        video_id=cache.index.video_id,
        calibration_residual_px=calib.residual_px,
        ball_frames=int((~np.isnan(xy[:, 0])).sum()),
        frame_count=cache.index.frame_count,
        bounces=bounces,
        hits=sorted(hits, key=lambda h: h.t),
    )


REFERENCE_WIDTH = 1280


def detect_events_scaled(xy: np.ndarray, width: int, **kwargs: float) -> list[BallEvent]:
    """Event thresholds are in pixels tuned at 1280 px wide; run at that scale."""
    k = REFERENCE_WIDTH / width
    return [
        BallEvent(e.kind, e.frame, e.x / k, e.y / k, e.kink, e.speed_ratio)
        for e in detect_events(xy * k, **kwargs)  # type: ignore[arg-type]
    ]


def refine_with_audio_hits(
    events: list[BallEvent],
    xy: np.ndarray,
    hit_t: list[float],
    timestamps: list[float],
    width: int,
    *,
    hit_tol_s: float = 0.15,
    min_gap_s: float = 0.5,
    max_gap_s: float = 3.0,
    clear_bounce_ratio: float = 0.8,
    search_min_kink: float | None = 1.0,
) -> list[BallEvent]:
    """Use racket-hit times from audio to fix and complete the video events.

    - An ambiguous kink at a racket hit is a hit. A kink that clearly lost speed
      (ratio < `clear_bounce_ratio`) stays a bounce: a ball landing near the camera is
      loud enough to sound like a hit.
    - Between two consecutive hits there is one first bounce. When none was found,
      look again inside that window with a lower kink threshold.
    """
    ts = np.asarray(timestamps)
    hits = sorted(hit_t)

    def near_hit(frame: int) -> bool:
        return any(abs(ts[frame] - h) <= hit_tol_s for h in hits)

    out = [
        BallEvent("hit", e.frame, e.x, e.y, e.kink, e.speed_ratio)
        if near_hit(e.frame) and e.speed_ratio >= clear_bounce_ratio
        else e
        for e in events
    ]
    if search_min_kink is None:
        return out
    for h1, h2 in itertools.pairwise(hits):
        if not min_gap_s <= h2 - h1 <= max_gap_s:
            continue
        f1 = int(np.searchsorted(ts, h1 + hit_tol_s))
        f2 = int(np.searchsorted(ts, h2 - hit_tol_s))
        if f2 - f1 < 4 or any(e.kind == "bounce" and f1 <= e.frame < f2 for e in out):
            continue
        window = np.full_like(xy, np.nan)
        window[f1:f2] = xy[f1:f2]
        found = [
            e
            for e in detect_events_scaled(window, width, min_kink=search_min_kink)
            if f1 <= e.frame < f2 and not near_hit(e.frame)
        ]
        if found:
            best = max(found, key=lambda e: e.kink)
            out.append(BallEvent("bounce", best.frame, best.x, best.y, best.kink, best.speed_ratio))
    return sorted(out, key=lambda e: e.frame)


def to_labelset(cache: FrameCache, xy: np.ndarray, events: list[BallEvent]) -> LabelSet:
    """Predictions in label format, so they can be opened in `tv label` and corrected."""
    base = LabelSet.empty(cache.index)
    ball = [
        BallPoint(frame=int(f), x=round(float(xy[f, 0]), 1), y=round(float(xy[f, 1]), 1))
        for f in np.flatnonzero(~np.isnan(xy[:, 0]))
    ]
    evs = [
        Event(id=uuid.uuid4().hex[:8], kind=e.kind, frame=e.frame, x=round(e.x, 1), y=round(e.y, 1))
        for e in events
    ]
    return base.model_copy(update={"ball": ball, "events": evs}).normalized(cache.index)


def draw_bounce_map(bounces: list[Bounce], *, scale: int = 24) -> np.ndarray:
    """Top-down court with one dot per bounce (far half at the top)."""
    w, h = int(14 * scale), int(27 * scale)
    img = np.full((h, w, 3), (52, 40, 36), np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return int(w / 2 + x * scale), int(h / 2 - y * scale)

    for x1, y1, x2, y2 in MODEL_LINES.values():
        cv2.line(img, px(x1, y1), px(x2, y2), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(img, px(-6.4, 0), px(6.4, 0), (220, 220, 220), 2, cv2.LINE_AA)
    for b in bounces:
        color = (90, 200, 90) if b.in_singles else (60, 60, 230)
        cv2.circle(img, px(b.court_x, b.court_y), 6, color, -1, cv2.LINE_AA)
    return img


def compare_with_swingvision(
    analysis: Analysis, swingvision: dict, *, frame_tolerance: int = 6
) -> dict[str, object]:
    """Agreement with SwingVision's bounces and hits (a reference, not ground truth)."""
    shots = swingvision["shots"]
    # Net balls are drawn at the net, not where the ball touched the ground.
    sv_bounces = [
        s["bounce"] for s in shots if s.get("bounce") and s["bounce"].get("result") != "net"
    ]
    sv_net = sum(1 for s in shots if s.get("bounce") and s["bounce"].get("result") == "net")
    sv_hits = [s["hit_orig_frame"] for s in shots if s.get("hit_orig_frame") is not None]
    sv_hit_t = [s["hit_t"] for s in shots if s.get("hit_t") is not None]

    def match(pred: list[int], truth: list[int]) -> list[tuple[int, int]]:
        pairs = sorted(
            (abs(p - t), pi, ti)
            for pi, p in enumerate(pred)
            for ti, t in enumerate(truth)
            if abs(p - t) <= frame_tolerance
        )
        used_p: set[int] = set()
        used_t: set[int] = set()
        out = []
        for _, pi, ti in pairs:
            if pi not in used_p and ti not in used_t:
                used_p.add(pi)
                used_t.add(ti)
                out.append((pi, ti))
        return out

    b_pairs = match([b.frame for b in analysis.bounces], [b["orig_frame"] for b in sv_bounces])
    dists = [
        float(
            np.hypot(
                analysis.bounces[pi].court_x - sv_bounces[ti]["court_x"],
                analysis.bounces[pi].court_y - sv_bounces[ti]["court_y"],
            )
        )
        for pi, ti in b_pairs
    ]
    h_pairs = match([h.frame for h in analysis.hits], sv_hits)

    def by_half(half: str) -> dict[str, int]:
        truth = [b for b in sv_bounces if (b["court_y"] > 0) == (half == "far")]
        matched = sum(1 for _, ti in b_pairs if (sv_bounces[ti]["court_y"] > 0) == (half == "far"))
        return {"swingvision": len(truth), "matched": matched}

    sv_rallies = segment_rallies(
        [float(t) for t in sv_hit_t],
        [float(b["t"]) for b in sv_bounces],
        video_end_t=float("inf"),
    )
    speed_pairs = [
        (s, v)
        for s in analysis.shots
        for v in shots
        if v.get("hit_t") is not None
        and v.get("stroke") != "feed"
        and v.get("speed_kmh")
        and abs(v["hit_t"] - s.hit_t) <= 0.2
    ]
    ratios = np.array([s.speed_kmh / v["speed_kmh"] for s, v in speed_pairs])

    def speed_stats(who: str | None) -> dict[str, object]:
        r = np.array(
            [s.speed_kmh / v["speed_kmh"] for s, v in speed_pairs if who is None or s.hitter == who]
        )
        if not len(r):
            return {"n": 0}
        return {
            "n": len(r),
            "ratio_median": round(float(np.median(r)), 2),
            "abs_error_pct_median": round(float(np.median(np.abs(r - 1))) * 100, 1),
        }

    return {
        "speed_shots_ours": len(analysis.shots),
        "speed_vs_swingvision": speed_stats(None) if len(ratios) else {"n": 0},
        "speed_near_hitter": speed_stats("near"),
        "speed_far_hitter": speed_stats("far"),
        "rallies_ours": len(analysis.rallies),
        "rallies_swingvision": len(sv_rallies),
        "rally_shots_ours": [r.shots for r in analysis.rallies],
        "rally_shots_swingvision": [r.shots for r in sv_rallies],
        "bounces_ours": len(analysis.bounces),
        "bounces_swingvision": len(sv_bounces),
        "net_balls_swingvision_excluded": sv_net,
        "bounces_matched": len(b_pairs),
        "bounce_distance_m_median": round(float(np.median(dists)), 2) if dists else None,
        "near_half": by_half("near"),
        "far_half": by_half("far"),
        "hits_ours": len(analysis.hits),
        "hits_swingvision": len(sv_hits),
        "hits_matched": len(h_pairs),
    }
