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
from tennisvision.court import LENGTH, in_singles_court

DRAG_PER_M = 0.010
CONTACT_HEIGHT_M = 1.0


Result = Literal["in", "out", "net"]
Hitter = Literal["near", "far"]

NET_HEIGHT_M = 1.07
# Faster than any rally ball at this level: a "bounce" that implies this is the ball
# hitting the net, which from a low camera shares its pixel with a deep far-court bounce.
IMPLAUSIBLE_KMH = 120.0
SHORT_OF_NET_M = 4.0
ALTERNATION_GAP_S = 3.0
RECEIVE_WINDOW_S = 1.5


@dataclass(frozen=True)
class ShotSpeed:
    hit_t: float
    bounce_t: float
    hitter: Hitter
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
    result: Result = "in"


@dataclass(frozen=True)
class Landing:
    t: float
    court_x: float
    court_y: float
    img_x: float
    img_y: float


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
    landings: Sequence[Landing],
    xy: np.ndarray,
    camera: Camera,
    *,
    min_flight_s: float = 0.3,
    max_flight_s: float = 2.5,
    behind_baseline_m: float = 0.0,
) -> list[ShotSpeed]:
    """`hits`: (time, frame). Each hit is paired with the first landing after it.

    The hitter usually follows from where the ball lands (a far-half landing was hit by
    the near player). Net balls break that, so two checks turn a landing into a net
    ball: it implies an impossible speed while its ray crosses the net plane below the
    tape, or it lands short on the hitter's own side. A ball that lands on the side it
    was hit from never crossed: it hit the net. The hitter is whoever the ball just
    bounced to (within RECEIVE_WINDOW_S), else the other player from the last shot.
    """
    hits = sorted(hits)
    landings = sorted(landings, key=lambda b: b.t)
    hit_times = [t for t, _ in hits]
    out: list[ShotSpeed] = []
    for i, (ht, hf) in enumerate(hits):
        next_hit = hit_times[i + 1] if i + 1 < len(hit_times) else math.inf
        landing = next(
            (b for b in landings if ht + min_flight_s <= b.t <= min(ht + max_flight_s, next_hit)),
            None,
        )
        if landing is None:
            continue
        prev = out[-1] if out else None
        # Whoever the ball just bounced to hits next (a return comes within ~1 s of the
        # bounce; an older landing means events were missed); else alternate.
        received = [
            b for b in landings if ht - RECEIVE_WINDOW_S <= b.t < ht and abs(b.court_y) > 0.5
        ]
        alternated: Hitter | None = None
        if received:
            alternated = "near" if received[-1].court_y < 0 else "far"
        elif prev is not None and ht - prev.hit_t <= ALTERNATION_GAP_S:
            alternated = "far" if prev.hitter == "near" else "near"

        hitter: Hitter = "near" if landing.court_y > 0 else "far"
        target = np.array([landing.court_x, landing.court_y, 0.0])
        result: Result = "in" if in_singles_court(landing.court_x, landing.court_y) else "out"

        short_on_own_side = (
            alternated is not None
            and _own_side(alternated, landing.court_y)
            and abs(landing.court_y) <= SHORT_OF_NET_M
        )
        if short_on_own_side:
            assert alternated is not None
            hitter, result = alternated, "net"
            target = np.array([landing.court_x, 0.0, NET_HEIGHT_M / 2])

        hit_point, from_ball = _hit_point(camera, xy, hf, hitter, landing, behind_baseline_m)
        flight = landing.t - ht
        if result != "net" and _kmh(hit_point, target, flight) > IMPLAUSIBLE_KMH:
            at_net = camera.point_on_plane_y(landing.img_x, landing.img_y, 0.0)
            if at_net is not None and 0.0 <= at_net[2] <= NET_HEIGHT_M and abs(at_net[0]) < 6.4:
                result, target = "net", at_net

        distance = float(np.linalg.norm(hit_point - target))
        out.append(
            ShotSpeed(
                hit_t=round(ht, 3),
                bounce_t=round(landing.t, 3),
                hitter=hitter,
                hit_x=round(float(hit_point[0]), 2),
                hit_y=round(float(hit_point[1]), 2),
                hit_z=round(float(hit_point[2]), 2),
                bounce_x=round(float(target[0]), 2),
                bounce_y=round(float(target[1]), 2),
                distance_m=round(distance, 2),
                flight_s=round(flight, 3),
                avg_kmh=round(distance / flight * 3.6, 1),
                speed_kmh=round(launch_speed(distance, flight) * 3.6, 1),
                hit_from_ball=from_ball,
                result=result,
            )
        )
    return out


def _own_side(hitter: Hitter, court_y: float) -> bool:
    return court_y < 0 if hitter == "near" else court_y > 0


def _kmh(a: np.ndarray, b: np.ndarray, flight_s: float) -> float:
    return launch_speed(float(np.linalg.norm(a - b)), flight_s) * 3.6


def _hit_point(
    camera: Camera, xy: np.ndarray, frame: int, hitter: Hitter, landing: Landing, behind_m: float
) -> tuple[np.ndarray, bool]:
    plane_y = (LENGTH / 2 + behind_m) * (-1 if hitter == "near" else 1)
    px = ball_pixel_at(xy, frame)
    if px is not None:
        p = camera.point_on_plane_y(px[0], px[1], plane_y)
        if p is not None and 0.0 < p[2] < 4.0 and abs(p[0]) < 10:
            return p, True
    return np.array([landing.court_x, plane_y, CONTACT_HEIGHT_M]), False
