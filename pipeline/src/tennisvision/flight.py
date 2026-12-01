"""Predict landings the camera cannot see (a player in front of the bounce, say).

Between two hits the ball lands once. When the tracker follows the ball after a hit and
then loses it before any bounce is seen, fit a 3D flight (gravity + air drag) to the
pixels it did see, through the calibrated camera, and fly it on to the ground.

Gravity fixes the scale, so a short arc seen from one camera still pins down depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from tennisvision.camera import Camera
from tennisvision.court import LENGTH
from tennisvision.speed import DRAG_PER_M

G = np.array([0.0, 0.0, -9.81])
BALL_RADIUS_M = 0.033
STEP_S = 1 / 120

MIN_POINTS = 6
MIN_SPAN_S = 0.18
MAX_RUN_GAP_S = 0.15  # longer gaps may hide the bounce
FIT_WINDOW_S = 0.7  # only the flight just before the ball vanished (earlier = maybe the hit)
MAX_EXTRAPOLATION_S = 0.45  # predictions further past the last sighting were metres off
MIN_SPEED_KMH = 30.0  # a feed; slower fits were the ball after its bounce
HIT_MARGIN_S = 0.04


@dataclass(frozen=True)
class PredictedLanding:
    t: float
    x: float
    y: float
    rms_px: float
    points: int
    speed_kmh: float


def fly(p0: np.ndarray, v0: np.ndarray, times: np.ndarray, drag: float = DRAG_PER_M) -> np.ndarray:
    """Positions at `times` (seconds after p0, ascending, >= 0) under gravity and
    quadratic drag (dv/dt = g - drag*|v|*v), midpoint steps of STEP_S."""
    out = np.empty((len(times), 3))
    p, v, t = p0.astype(float), v0.astype(float), 0.0
    i = 0
    while i < len(times):
        while i < len(times) and times[i] <= t + STEP_S:
            dt = times[i] - t
            a = G - drag * np.linalg.norm(v) * v
            out[i] = p + v * dt + 0.5 * a * dt * dt
            i += 1
        if i == len(times):
            break
        a = G - drag * np.linalg.norm(v) * v
        vm = v + 0.5 * STEP_S * a
        am = G - drag * np.linalg.norm(vm) * vm
        p = p + STEP_S * vm
        v = v + STEP_S * am
        t += STEP_S
    return out


def landing_time(
    p0: np.ndarray, v0: np.ndarray, horizon_s: float, drag: float = DRAG_PER_M
) -> float | None:
    """First time the ball's bottom reaches the court, within the horizon."""
    times = np.arange(0.0, horizon_s + STEP_S, STEP_S)
    z = fly(p0, v0, times, drag)[:, 2] - BALL_RADIUS_M
    below = np.flatnonzero(z <= 0)
    below = below[below > 0]
    if not len(below):
        return None
    k = int(below[0])
    # Linear interpolation between the last step above and the first below.
    return float(times[k - 1] + STEP_S * z[k - 1] / (z[k - 1] - z[k]))


def _runs(frames: np.ndarray, ts: np.ndarray) -> list[np.ndarray]:
    """Runs of observations split at long gaps, latest first."""
    if not len(frames):
        return []
    cuts = np.flatnonzero(np.diff(ts[frames]) > MAX_RUN_GAP_S) + 1
    return list(reversed(np.split(frames, cuts)))


def predict_landing(
    xy: np.ndarray,
    ts: np.ndarray,
    camera: Camera,
    after_t: float,
    next_hit_t: float,
    *,
    max_rms_px: float = 3.0,
    near_side_only: bool = True,
) -> PredictedLanding | None:
    """Landing of the shot that the next hit (at `next_hit_t`) returns, from the ball
    seen in flight before it disappeared; `after_t` is the previous event (hit or
    landing), so earlier points are never mixed in.

    Each run of sightings is tried, latest first: the bounce may be hidden between two
    runs (the incoming flight, then the ball rising toward the player), so a run's
    landing must fall in the gap that follows it.

    `near_side_only`: only predict landings on the camera's side. That is where players
    hide bounces, and where tests on seen landings put predictions within ~0.5 m; far
    landings predicted this way were ~3 m off.
    """
    f0, f1 = np.searchsorted(ts, [after_t + HIT_MARGIN_S, next_hit_t - HIT_MARGIN_S])
    seen = np.flatnonzero(~np.isnan(xy[f0:f1, 0])) + f0
    next_start = next_hit_t
    for run in _runs(seen, ts):
        found = _land_after_run(
            xy, ts, camera, run, next_start, next_hit_t, max_rms_px, near_side_only
        )
        if found is not None:
            return found
        next_start = float(ts[run[0]])
    return None


def _land_after_run(
    xy: np.ndarray,
    ts: np.ndarray,
    camera: Camera,
    run: np.ndarray,
    gap_end_t: float,
    next_hit_t: float,
    max_rms_px: float,
    near_side_only: bool,
) -> PredictedLanding | None:
    """Fly one run of sightings on to the ground; the landing must fall after the run
    and before the ball is seen again (`gap_end_t`)."""
    run = run[ts[run] >= ts[run[-1]] - FIT_WINDOW_S]
    if len(run) < MIN_POINTS or ts[run[-1]] - ts[run[0]] < MIN_SPAN_S:
        return None
    uv = xy[run, :2]
    t_obs = ts[run] - ts[run[0]]

    # Moving up the image = moving away from the camera = the near player hit it.
    near_hitter = uv[-1, 1] < uv[0, 1]
    if near_hitter and near_side_only:
        return None
    side = -1.0 if near_hitter else 1.0

    start = camera.point_on_plane_y(float(uv[0, 0]), float(uv[0, 1]), side * LENGTH / 2)
    if start is None:
        return None
    start[2] = float(np.clip(start[2], 0.3, 3.0))
    span = max(0.4, 0.7 * float(next_hit_t - ts[run[0]]))
    end = np.array([start[0] * 0.5, -side * 6.0, 0.0])
    v_guess = (end - start - 0.5 * G * span**2) / span

    def residual(params: np.ndarray) -> np.ndarray:
        return (camera.project(fly(params[:3], params[3:], t_obs)) - uv).ravel()

    res = least_squares(residual, np.r_[start, v_guess], loss="soft_l1", f_scale=2.0, max_nfev=200)
    p0, v0 = res.x[:3], res.x[3:]
    rms = float(np.sqrt(np.mean(residual(res.x) ** 2)))
    if rms > max_rms_px or (p0[2] < 0.8 and v0[2] > 0.5):  # low and rising: after a bounce
        return None
    t_land = landing_time(p0, v0, float(next_hit_t - ts[run[0]]))
    if t_land is None:
        return None
    t_abs = float(ts[run[0]] + t_land)
    if not ts[run[-1]] - 0.02 <= t_abs <= min(gap_end_t + 0.05, ts[run[-1]] + MAX_EXTRAPOLATION_S):
        return None
    land = fly(p0, v0, np.array([t_land]))[0]
    speed = float(np.linalg.norm(v0)) * 3.6
    # On the court area, at a real speed, and across the net from the hitter.
    if not (
        abs(land[0]) < 8.0
        and abs(land[1]) < LENGTH / 2 + 4.0
        and MIN_SPEED_KMH <= speed < 250
        and land[1] * side <= 0
    ):
        return None
    t_land_abs = t_abs
    return PredictedLanding(
        t=round(t_land_abs, 3),
        x=round(float(land[0]), 3),
        y=round(float(land[1]), 3),
        rms_px=round(rms, 2),
        points=len(run),
        speed_kmh=round(speed, 1),
    )
