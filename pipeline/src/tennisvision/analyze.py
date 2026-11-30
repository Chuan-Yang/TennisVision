"""End-to-end M1 analysis: court calibration -> ball track -> bounces in court meters."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from tennisvision.calibration import (
    MODEL_LINES,
    CourtCalibration,
    calibrate,
    draw_calibration,
    region_of_interest,
    video_backgrounds,
)
from tennisvision.court import DOUBLES_WIDTH, LENGTH, in_singles_court
from tennisvision.events import BallEvent, clean_track, detect_events
from tennisvision.frames import FrameCache
from tennisvision.labels import BallPoint, Event, LabelSet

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


@dataclass(frozen=True)
class Hit:
    frame: int
    t: float
    img_x: float
    img_y: float


@dataclass
class Analysis:
    video_id: str
    calibration_residual_px: float
    ball_frames: int
    frame_count: int
    bounces: list[Bounce]
    hits: list[Hit]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


BallDetector = Callable[[FrameCache, np.ndarray], np.ndarray]


def run(
    cache: FrameCache,
    detect_ball: BallDetector,
    out_dir: Path,
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> Analysis:
    """`detect_ball(cache, background_bgr)` returns per-frame (x, y, ...) with NaN rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    progress("calibrating court")
    backgrounds = video_backgrounds(cache)
    background = backgrounds[0]
    calib = calibrate(backgrounds)
    calib.save(out_dir / "court.json")
    cv2.imwrite(str(out_dir / "court_overlay.jpg"), draw_calibration(background, calib))

    progress("detecting ball")
    raw = detect_ball(cache, background)
    xy = clean_track(raw[:, :2], region_of_interest(calib))
    np.save(out_dir / "ball_xy.npy", xy)

    progress("finding bounces and hits")
    events = detect_events(xy)
    analysis = build_analysis(cache, calib, xy, events)
    (out_dir / "analysis.json").write_text(json.dumps(analysis.as_dict(), indent=2))
    (out_dir / "predictions.labels.json").write_text(
        to_labelset(cache, xy, events).model_dump_json(indent=2, exclude_none=True)
    )
    cv2.imwrite(str(out_dir / "bounces.png"), draw_bounce_map(analysis.bounces))
    return analysis


def plausible_bounce(
    court_x: float, court_y: float, *, side_m: float = 2.5, near_m: float = 2.5, far_m: float = 8.0
) -> bool:
    """A bounce is on the ground, so it must project onto our court (plus margin). Kinks
    in the air (far-side hits) or on a neighboring court project far outside it. The far
    margin is wide because the far half is compressed into a few pixels, where a pixel of
    error is meters on court."""
    half_w, half_l = DOUBLES_WIDTH / 2, LENGTH / 2
    return abs(court_x) <= half_w + side_m and -half_l - near_m <= court_y <= half_l + far_m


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
    cache: FrameCache, calib: CourtCalibration, xy: np.ndarray, events: list[BallEvent]
) -> Analysis:
    ts = cache.index.timestamps
    bounces, hits = [], []
    for e in events:
        if e.kind == "hit":
            hits.append(Hit(e.frame, round(ts[e.frame], 3), round(e.x, 1), round(e.y, 1)))
            continue
        cx, cy = (float(v) for v in calib.to_court(np.array([[e.x, e.y]]))[0])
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
        hits=hits,
    )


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

    return {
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
