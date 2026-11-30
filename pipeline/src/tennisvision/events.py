"""Bounce and hit detection from a 2D ball track.

Gravity makes the ball accelerate downward in the image; a bounce or a hit is an
impulse that abruptly removes downward image velocity. We compare a line fit to the
few frames before each point with one fit to the frames after: a large drop in
vertical image velocity is a kink. A bounce loses energy (the ball leaves the ground
slower than it arrived) while a racket adds it, so the speed ratio after/before
separates the two. The bounce pixel lies on the ground, so the court homography gives
its exact court position.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class BallEvent:
    kind: Literal["bounce", "hit"]
    frame: int
    x: float
    y: float
    kink: float
    speed_ratio: float


def clean_track(
    xy: np.ndarray, roi: np.ndarray | None = None, *, cell_px: int = 4, max_static_frames: int = 30
) -> np.ndarray:
    """Drop detections outside the region of interest and ones that never move
    (balls lying on the court are detected in hundreds of frames at one spot)."""
    xy = xy.copy()
    ok = ~np.isnan(xy[:, 0])
    if roi is not None:
        ij = np.round(xy[ok]).astype(int)
        inside = (
            (ij[:, 0] >= 0)
            & (ij[:, 0] < roi.shape[1])
            & (ij[:, 1] >= 0)
            & (ij[:, 1] < roi.shape[0])
        )
        keep = np.zeros(len(ij), bool)
        keep[inside] = roi[ij[inside, 1], ij[inside, 0]]
        xy[np.flatnonzero(ok)[~keep]] = np.nan
        ok = ~np.isnan(xy[:, 0])
    cells = np.floor(xy[ok] / cell_px).astype(int)
    if len(cells):
        grid: dict[tuple[int, int], int] = {}
        for cx, cy in cells.tolist():
            grid[(cx, cy)] = grid.get((cx, cy), 0) + 1
        crowded = np.array(
            [
                sum(grid.get((cx + dx, cy + dy), 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                > max_static_frames
                for cx, cy in cells.tolist()
            ]
        )
        xy[np.flatnonzero(ok)[crowded]] = np.nan
    return xy


def segments(xy: np.ndarray, *, max_gap: int = 4, max_jump: float = 45.0) -> list[np.ndarray]:
    """Split the series into runs of frames that plausibly follow one ball."""
    frames = np.flatnonzero(~np.isnan(xy[:, 0]))
    runs: list[list[int]] = []
    for f in frames.tolist():
        if runs:
            last = runs[-1][-1]
            gap = f - last
            jump = float(np.linalg.norm(xy[f] - xy[last]))
            if gap <= max_gap and jump <= max_jump * gap:
                runs[-1].append(f)
                continue
        runs.append([f])
    return [np.array(r) for r in runs if len(r) >= 5]


def _fit_velocity(f: np.ndarray, v: np.ndarray) -> float:
    return float(np.polyfit(f, v, 1)[0])


def detect_events(
    xy: np.ndarray,
    *,
    window: int = 5,
    min_side_points: int = 3,
    min_kink: float = 1.5,
    hit_ratio: float = 1.0,
) -> list[BallEvent]:
    events: list[BallEvent] = []
    segs = segments(xy)
    for seg in segs:
        kinks: list[tuple[int, float, float]] = []
        for j, f in enumerate(seg):
            before = seg[(seg >= f - window) & (seg <= f)]
            after = seg[(seg >= f) & (seg <= f + window)]
            if len(before) < min_side_points or len(after) < min_side_points:
                continue
            v_b = np.array([_fit_velocity(before, xy[before, k]) for k in (0, 1)])
            v_a = np.array([_fit_velocity(after, xy[after, k]) for k in (0, 1)])
            ratio = float(np.linalg.norm(v_a) / max(np.linalg.norm(v_b), 1e-6))
            kinks.append((j, float(v_b[1] - v_a[1]), ratio))
        for j, k, ratio in kinks:
            if k < min_kink:
                continue
            f = int(seg[j])
            neighbors = [kk for jj, kk, _ in kinks if abs(int(seg[jj]) - f) <= window and jj != j]
            if any(kk > k for kk in neighbors):
                continue
            x, y = _vertex(xy, seg, f, window)
            kind: Literal["bounce", "hit"] = "hit" if ratio > hit_ratio else "bounce"
            events.append(BallEvent(kind, f, x, y, round(k, 3), round(ratio, 3)))
    events += _gap_events(
        xy,
        segs,
        window=window,
        min_side_points=min_side_points,
        min_kink=min_kink,
        hit_ratio=hit_ratio,
    )
    return _fix_double_hits(sorted(events, key=lambda e: e.frame))


def _line(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.polyfit(f, v, 1)


def _gap_events(
    xy: np.ndarray,
    segs: list[np.ndarray],
    *,
    window: int,
    min_side_points: int,
    min_kink: float,
    hit_ratio: float,
    max_gap: int = 15,
    max_mismatch_px: float = 40.0,
) -> list[BallEvent]:
    """Bounces hidden in a short detection gap.

    Detectors often lose the ball exactly at contact (blur, a racket or the net in
    front). When one run ends heading down and the next starts heading up a few frames
    later, extend both paths and put the contact where they meet.
    """
    out: list[BallEvent] = []
    for a, b in itertools.pairwise(segs):
        gap = int(b[0] - a[-1])
        if not 1 < gap <= max_gap:
            continue
        before = a[a >= a[-1] - window]
        after = b[b <= b[0] + window]
        if len(before) < min_side_points or len(after) < min_side_points:
            continue
        by, ay = _line(before, xy[before, 1]), _line(after, xy[after, 1])
        kink = float(by[0] - ay[0])
        if kink < min_kink:
            continue
        # Over a gap the path's curvature matters; extrapolate with parabolas when
        # there are enough points, falling back to straight lines.
        deg = 2 if min(len(before), len(after)) >= 4 else 1
        px_b, py_b = (np.polyfit(before, xy[before, k], deg) for k in (0, 1))
        px_a, py_a = (np.polyfit(after, xy[after, k], deg) for k in (0, 1))
        t = _meet(py_b, py_a, float(a[-1]), float(b[0]))
        if t is None or abs(np.polyval(px_b, t) - np.polyval(px_a, t)) > max_mismatch_px:
            continue
        v_b = np.hypot(np.polyval(np.polyder(px_b), t), np.polyval(np.polyder(py_b), t))
        v_a = np.hypot(np.polyval(np.polyder(px_a), t), np.polyval(np.polyder(py_a), t))
        ratio = float(v_a / max(v_b, 1e-6))
        x = float((np.polyval(px_b, t) + np.polyval(px_a, t)) / 2)
        y = float(np.polyval(py_b, t))
        kind: Literal["bounce", "hit"] = "hit" if ratio > hit_ratio else "bounce"
        out.append(BallEvent(kind, round(t), x, y, round(kink, 3), round(ratio, 3)))
    return out


def _meet(p: np.ndarray, q: np.ndarray, lo: float, hi: float) -> float | None:
    """Time in [lo, hi] where two fitted paths have the same height (closest to the middle)."""
    roots = np.roots(np.polysub(p, q)) if np.any(np.polysub(p, q)) else np.array([])
    real = [
        float(r.real) for r in np.atleast_1d(roots) if abs(r.imag) < 1e-9 and lo <= r.real <= hi
    ]
    if not real:
        return None
    mid = (lo + hi) / 2
    return min(real, key=lambda r: abs(r - mid))


def _fix_double_hits(
    events: list[BallEvent], *, max_gap_frames: int = 60, max_ratio: float = 2.0
) -> list[BallEvent]:
    """The ball cannot be hit twice in a row without bouncing (volleys aside), so a
    mild "hit" right after a hit is the bounce in between. Far-court bounces especially
    can look faster after contact because of perspective."""
    out: list[BallEvent] = []
    for e in events:
        prev = out[-1] if out else None
        if (
            prev is not None
            and e.kind == "hit"
            and prev.kind == "hit"
            and e.frame - prev.frame <= max_gap_frames
            and e.speed_ratio < max_ratio
        ):
            e = BallEvent("bounce", e.frame, e.x, e.y, e.kink, e.speed_ratio)
        out.append(e)
    return out


def _vertex(xy: np.ndarray, seg: np.ndarray, f: int, window: int) -> tuple[float, float]:
    """Sub-frame contact point: where the incoming and outgoing paths meet.

    Near the camera the ball moves 10-20 px per frame, so the contact usually falls
    between frames. Fit the frames strictly before and strictly after the kink (the
    kink frame itself straddles contact), as parabolas when there are enough points,
    and intersect them.
    """
    before = seg[(seg >= f - window) & (seg < f)]
    after = seg[(seg > f) & (seg <= f + window)]
    if len(before) < 2 or len(after) < 2:
        return float(xy[f, 0]), float(xy[f, 1])
    deg = 2 if min(len(before), len(after)) >= 4 else 1
    px_b, py_b = (np.polyfit(before, xy[before, k], deg) for k in (0, 1))
    px_a, py_a = (np.polyfit(after, xy[after, k], deg) for k in (0, 1))
    t = _meet(py_b, py_a, float(before[-1]), float(after[0]))
    if t is None:
        return float(xy[f, 0]), float(xy[f, 1])
    x = (np.polyval(px_b, t) + np.polyval(px_a, t)) / 2
    return float(x), float(np.polyval(py_b, t))


def _line(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.polyfit(f, v, 1)


def _gap_events(
    xy: np.ndarray,
    segs: list[np.ndarray],
    *,
    window: int,
    min_side_points: int,
    min_kink: float,
    hit_ratio: float,
    max_gap: int = 15,
    max_mismatch_px: float = 40.0,
) -> list[BallEvent]:
    """Bounces hidden in a short detection gap.

    Detectors often lose the ball exactly at contact (blur, a racket or the net in
    front). When one run ends heading down and the next starts heading up a few frames
    later, extend both paths and put the contact where they meet.
    """
    out: list[BallEvent] = []
    for a, b in itertools.pairwise(segs):
        gap = int(b[0] - a[-1])
        if not 1 < gap <= max_gap:
            continue
        before = a[a >= a[-1] - window]
        after = b[b <= b[0] + window]
        if len(before) < min_side_points or len(after) < min_side_points:
            continue
        by, ay = _line(before, xy[before, 1]), _line(after, xy[after, 1])
        kink = float(by[0] - ay[0])
        if kink < min_kink:
            continue
        # Over a gap the path's curvature matters; extrapolate with parabolas when
        # there are enough points, falling back to straight lines.
        deg = 2 if min(len(before), len(after)) >= 4 else 1
        px_b, py_b = (np.polyfit(before, xy[before, k], deg) for k in (0, 1))
        px_a, py_a = (np.polyfit(after, xy[after, k], deg) for k in (0, 1))
        t = _meet(py_b, py_a, float(a[-1]), float(b[0]))
        if t is None or abs(np.polyval(px_b, t) - np.polyval(px_a, t)) > max_mismatch_px:
            continue
        v_b = np.hypot(np.polyval(np.polyder(px_b), t), np.polyval(np.polyder(py_b), t))
        v_a = np.hypot(np.polyval(np.polyder(px_a), t), np.polyval(np.polyder(py_a), t))
        ratio = float(v_a / max(v_b, 1e-6))
        x = float((np.polyval(px_b, t) + np.polyval(px_a, t)) / 2)
        y = float(np.polyval(py_b, t))
        kind: Literal["bounce", "hit"] = "hit" if ratio > hit_ratio else "bounce"
        out.append(BallEvent(kind, round(t), x, y, round(kink, 3), round(ratio, 3)))
    return out


def _meet(p: np.ndarray, q: np.ndarray, lo: float, hi: float) -> float | None:
    """Time in [lo, hi] where two fitted paths have the same height (closest to the middle)."""
    roots = np.roots(np.polysub(p, q)) if np.any(np.polysub(p, q)) else np.array([])
    real = [
        float(r.real) for r in np.atleast_1d(roots) if abs(r.imag) < 1e-9 and lo <= r.real <= hi
    ]
    if not real:
        return None
    mid = (lo + hi) / 2
    return min(real, key=lambda r: abs(r - mid))


def _fix_double_hits(
    events: list[BallEvent], *, max_gap_frames: int = 60, max_ratio: float = 2.0
) -> list[BallEvent]:
    """The ball cannot be hit twice in a row without bouncing (volleys aside), so a
    mild "hit" right after a hit is the bounce in between. Far-court bounces especially
    can look faster after contact because of perspective."""
    out: list[BallEvent] = []
    for e in events:
        prev = out[-1] if out else None
        if (
            prev is not None
            and e.kind == "hit"
            and prev.kind == "hit"
            and e.frame - prev.frame <= max_gap_frames
            and e.speed_ratio < max_ratio
        ):
            e = BallEvent("bounce", e.frame, e.x, e.y, e.kink, e.speed_ratio)
        out.append(e)
    return out


def _vertex(xy: np.ndarray, seg: np.ndarray, f: int, window: int) -> tuple[float, float]:
    """Sub-frame contact point: where the incoming and outgoing straight paths meet.

    Near the camera the ball moves 10-20 px per frame, so snapping to the nearest frame
    can put a bounce a couple of meters off; intersecting the two line fits does not.
    """
    before = seg[(seg >= f - window) & (seg <= f)]
    after = seg[(seg >= f) & (seg <= f + window)]
    bx, ax_ = np.polyfit(before, xy[before, 0], 1), np.polyfit(after, xy[after, 0], 1)
    by, ay = np.polyfit(before, xy[before, 1], 1), np.polyfit(after, xy[after, 1], 1)
    denom = by[0] - ay[0]
    if abs(denom) < 1e-6:
        return float(xy[f, 0]), float(xy[f, 1])
    t = float(np.clip((ay[1] - by[1]) / denom, f - 1, f + 1))
    x = (np.polyval(bx, t) + np.polyval(ax_, t)) / 2
    y = np.polyval(by, t)
    return float(x), float(y)
