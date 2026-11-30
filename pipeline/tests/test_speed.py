from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from tennisvision.calibration import CourtCalibration
from tennisvision.camera import Camera, camera_from_calibration
from tennisvision.speed import launch_speed, shot_speeds


def true_camera() -> Camera:
    """Camera 1.6 m high, 5.5 m behind the near baseline, looking down the court."""
    f, w, h = 1000.0, 1280, 720
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    center = np.array([-1.5, -17.4, 1.6])
    target = np.array([0.0, 0.0, 0.0])
    fwd = (target - center) / np.linalg.norm(target - center)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    rot = np.vstack([right, down, fwd])
    return Camera(k, rot, -rot @ center)


def calibration_of(cam: Camera) -> CourtCalibration:
    ground = np.array([[-5, -11], [5, -11], [5, 11], [-5, 11], [0, 0], [3, -6]], float)
    img = cam.project(np.c_[ground, np.zeros(len(ground))])
    h, _ = cv2.findHomography(ground, img)
    return CourtCalibration(np.linalg.inv(h), 1280, 720, 0.0, 0.0)


def test_camera_recovered_from_ground_homography() -> None:
    cam = true_camera()
    est = camera_from_calibration(calibration_of(cam))
    assert est.focal_px == pytest.approx(cam.focal_px, rel=0.03)
    assert est.center == pytest.approx(cam.center, abs=0.15)
    p = np.array([[1.0, 8.0, 1.2]])
    assert est.project(p) == pytest.approx(cam.project(p), abs=2.0)


def test_rays_hit_planes() -> None:
    cam = true_camera()
    point = np.array([2.0, 9.0, 0.15])
    px, py = cam.project(point[None])[0]
    assert cam.point_on_plane_z(px, py, 0.15) == pytest.approx(point, abs=1e-6)
    assert cam.point_on_plane_y(px, py, 9.0) == pytest.approx(point, abs=1e-6)


def test_launch_speed_drag_model() -> None:
    assert launch_speed(20.0, 1.0, 0.0) == pytest.approx(20.0)
    v0 = launch_speed(20.0, 1.0, 0.01)
    assert v0 > 20.0
    assert math.log1p(0.01 * v0 * 1.0) / 0.01 == pytest.approx(20.0)


def test_shot_speeds_pairs_hits_with_next_bounce() -> None:
    cam = true_camera()
    hit_point = np.array([0.0, -11.885, 1.0])
    px, py = cam.project(hit_point[None])[0]
    xy = np.full((200, 2), np.nan)
    xy[30] = (px, py)
    hits = [(1.0, 30), (2.6, 78), (5.0, 150)]
    bounces = [(2.0, 0.0, 8.0), (3.5, 1.0, -6.0)]
    shots = shot_speeds(hits, bounces, xy, cam)
    assert [(s.hit_t, s.bounce_t, s.hitter) for s in shots] == [
        (1.0, 2.0, "near"),
        (2.6, 3.5, "far"),
    ]
    first = shots[0]
    assert first.hit_from_ball
    assert (first.hit_x, first.hit_y, first.hit_z) == pytest.approx((0.0, -11.885, 1.0), abs=0.05)
    assert first.distance_m == pytest.approx(math.dist((0, -11.885, 1.0), (0, 8.0, 0)), abs=0.1)
    assert first.speed_kmh > first.avg_kmh
