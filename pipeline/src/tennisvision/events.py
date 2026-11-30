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
    for seg in segments(xy):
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
    return sorted(events, key=lambda e: e.frame)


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
