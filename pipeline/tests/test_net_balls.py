from __future__ import annotations

import numpy as np
from test_speed import true_camera

from tennisvision.analyze import net_evidence

FPS = 30.0


def track(points: dict[float, tuple[float, float, float]], seconds: float = 4.0):
    """Pixel track (NaN where unseen) for court points (x, y, z) at given times."""
    cam = true_camera()
    ts = np.arange(0, seconds, 1 / FPS)
    xy = np.full((len(ts), 2), np.nan)
    for t, p in points.items():
        xy[round(t * FPS)] = cam.project(np.array([p]))[0]
    return xy, ts, cam


def rolling(t0: float, t1: float, start, end) -> dict[float, tuple[float, float, float]]:
    n = int((t1 - t0) * FPS)
    return {
        t0 + i / FPS: tuple((1 - i / n) * np.array(start, float) + i / n * np.array(end, float))
        for i in range(n + 1)
    }


def test_ball_by_the_net_after_the_hit_is_a_net_ball() -> None:
    # Hit at t=1.0; from 1.9 s the ball rolls along the near side of the net.
    xy, ts, cam = track(rolling(1.9, 2.8, (1.0, -1.2, 0.0), (1.6, -0.8, 0.0)))
    ev = net_evidence(xy, ts, cam, 1.0)
    assert ev is not None
    x, t = ev
    assert 1.0 <= x <= 1.6
    assert abs(t - 1.9) < 0.05


def test_ball_deep_in_the_other_court_is_not_a_net_ball() -> None:
    xy, ts, cam = track(rolling(1.9, 2.8, (1.0, 9.0, 0.0), (1.5, 11.0, 0.0)))
    assert net_evidence(xy, ts, cam, 1.0) is None


def test_ball_lying_by_the_baseline_is_not_a_net_ball() -> None:
    xy, ts, cam = track(rolling(1.9, 2.8, (2.0, -11.0, 0.0), (2.0, -11.0, 0.0)))
    assert net_evidence(xy, ts, cam, 1.0) is None


def test_no_track_after_the_hit_is_no_evidence() -> None:
    xy, ts, cam = track({})
    assert net_evidence(xy, ts, cam, 1.0) is None
