"""Shot speed from hit time, hit position, and bounce.

Each shot pairs a racket hit with the first bounce after it. The bounce gives a court
position and time; the bounce's half tells who hit it. The hit position comes from the
ball's pixel at contact, traced as a 3D ray and intersected with the hitter's baseline
area (from a single camera the depth of a point in the air is otherwise unknown).

Speed: a ball slowed only by air drag covers D meters in T seconds when launched at
v0 = (exp(cD) - 1) / (cT), with c = rho*Cd*A / (2m). That is the speed off the racket,
the number radar guns and SwingVision report. Textbook c is ~0.020 /m; c = 0.010 /m with
the hitter on the baseline matches SwingVision best on the reference session (median
ratio 0.99, median error 4% over 29 shots).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from tennisvision.camera import Camera
from tennisvision.court import LENGTH

DRAG_PER_M = 0.010
CONTACT_HEIGHT_M = 1.0


@dataclass(frozen=True)
class ShotSpeed:
    hit_t: float
    bounce_t: float
    hitter: Literal["near", "far"]
    hit_x: float
    hit_y: float
    hit_z: float
    bounce_x: float
    bounce_y: float
    distance_m: float
    flight_s: float
    avg_kmh: float
    speed_kmh: float
    hit_from_ball: bool


def launch_speed(distance_m: float, flight_s: float, drag_per_m: float = DRAG_PER_M) -> float:
    """Initial speed (m/s) for a drag-only flight covering `distance_m` in `flight_s`."""
    if drag_per_m <= 0:
        return distance_m / flight_s
    return math.expm1(drag_per_m * distance_m) / (drag_per_m * flight_s)


def ball_pixel_at(
    xy: np.ndarray, frame: int, *, after: int = 4, before: int = 3
) -> tuple[float, float] | None:
    """Ball position at contact: the first detection just after the hit (the racket
    often hides the ball at contact), else the last one just before."""
    n = len(xy)
    for f in range(frame, min(n, frame + after + 1)):
        if not np.isnan(xy[f, 0]):
            return float(xy[f, 0]), float(xy[f, 1])
    for f in range(frame - 1, max(-1, frame - before - 1), -1):
        if not np.isnan(xy[f, 0]):
            return float(xy[f, 0]), float(xy[f, 1])
    return None


def shot_speeds(
    hits: Sequence[tuple[float, int]],
    bounces: Sequence[tuple[float, float, float]],
    xy: np.ndarray,
    camera: Camera,
    *,
    min_flight_s: float = 0.3,
    max_flight_s: float = 2.5,
    behind_baseline_m: float = 0.0,
) -> list[ShotSpeed]:
    """`hits`: (time, frame). `bounces`: (time, court_x, court_y)."""
    hits = sorted(hits)
    bounces = sorted(bounces)
    hit_times = [t for t, _ in hits]
    out: list[ShotSpeed] = []
    for i, (ht, hf) in enumerate(hits):
        next_hit = hit_times[i + 1] if i + 1 < len(hit_times) else math.inf
        landing = next(
            (b for b in bounces if ht + min_flight_s <= b[0] <= min(ht + max_flight_s, next_hit)),
            None,
        )
        if landing is None:
            continue
        bt, bx, by = landing
        hitter: Literal["near", "far"] = "near" if by > 0 else "far"
        plane_y = (LENGTH / 2 + behind_baseline_m) * (-1 if hitter == "near" else 1)

        hit_point = None
        px = ball_pixel_at(xy, hf)
        if px is not None:
            p = camera.point_on_plane_y(px[0], px[1], plane_y)
            if p is not None and 0.0 < p[2] < 4.0 and abs(p[0]) < 10:
                hit_point = p
        from_ball = hit_point is not None
        if hit_point is None:
            hit_point = np.array([bx, plane_y, CONTACT_HEIGHT_M])

        distance = float(np.linalg.norm(hit_point - np.array([bx, by, 0.0])))
        flight = bt - ht
        out.append(
            ShotSpeed(
                hit_t=round(ht, 3),
                bounce_t=round(bt, 3),
                hitter=hitter,
                hit_x=round(float(hit_point[0]), 2),
                hit_y=round(float(hit_point[1]), 2),
                hit_z=round(float(hit_point[2]), 2),
                bounce_x=round(bx, 2),
                bounce_y=round(by, 2),
                distance_m=round(distance, 2),
                flight_s=round(flight, 3),
                avg_kmh=round(distance / flight * 3.6, 1),
                speed_kmh=round(launch_speed(distance, flight) * 3.6, 1),
                hit_from_ball=from_ball,
            )
        )
    return out
