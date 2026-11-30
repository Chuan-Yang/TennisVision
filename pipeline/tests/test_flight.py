from __future__ import annotations

import numpy as np
from test_speed import true_camera

from tennisvision.flight import fly, landing_time, predict_landing

FPS = 30.0


def far_hit_flight(seconds: float = 3.0):  # type: ignore[no-untyped-def]
    """Far player hits at t=1.0 from (1, 11, 1) toward the near court."""
    cam = true_camera()
    ts = np.arange(0, seconds, 1 / FPS)
    p0, v0 = np.array([1.0, 11.0, 1.0]), np.array([-0.5, -19.0, 3.2])
    t_land = landing_time(p0, v0, 2.0)
    assert t_land is not None
    land = fly(p0, v0, np.array([t_land]))[0]
    xy = np.full((len(ts), 2), np.nan)
    flying = (ts > 1.0) & (ts < 1.0 + t_land)
    xy[flying] = cam.project(fly(p0, v0, ts[flying] - 1.0))
    return cam, ts, xy, 1.0 + t_land, land


def test_flight_lands_where_gravity_and_drag_say() -> None:
    _, _, _, t_land, land = far_hit_flight()
    assert 1.6 < t_land < 2.4
    assert -10 < land[1] < -3  # in the near court


def test_hidden_landing_is_predicted_from_the_flight_before_it() -> None:
    cam, ts, xy, t_land, land = far_hit_flight()
    xy[ts >= t_land - 0.2] = np.nan  # a player hides the last 0.2 s and the bounce
    rng = np.random.default_rng(0)
    xy += rng.normal(0, 0.7, xy.shape)  # tracker jitter
    p = predict_landing(xy, ts, cam, 1.0, t_land + 0.5)
    assert p is not None
    assert np.hypot(p.x - land[0], p.y - land[1]) < 0.3
    assert abs(p.t - t_land) < 0.03


def test_near_player_shots_are_not_predicted() -> None:
    cam = true_camera()
    ts = np.arange(0, 3, 1 / FPS)
    p0, v0 = np.array([0.0, -11.0, 1.0]), np.array([0.5, 19.0, 3.2])
    xy = np.full((len(ts), 2), np.nan)
    flying = (ts > 1.0) & (ts < 1.6)
    xy[flying] = cam.project(fly(p0, v0, ts[flying] - 1.0))
    assert predict_landing(xy, ts, cam, 1.0, 2.8) is None


def test_too_little_flight_is_no_prediction() -> None:
    cam, ts, xy, t_land, _ = far_hit_flight()
    xy[ts >= 1.15] = np.nan
    assert predict_landing(xy, ts, cam, 1.0, t_land + 0.5) is None
