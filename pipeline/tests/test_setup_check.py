from __future__ import annotations

import numpy as np
from test_speed import calibration_of, true_camera

from tennisvision.camera import Camera
from tennisvision.setup_check import measured_fps, setup_report, video_issues


def codes(issues) -> set[str]:  # type: ignore[no-untyped-def]
    return {i.code for i in issues}


def test_measured_fps_uses_median_frame_gap() -> None:
    ts = [*np.arange(0, 2, 1 / 30), 2.5]  # one dropped stretch
    assert abs(measured_fps(ts) - 30) < 0.5


def test_video_only_checks() -> None:
    assert codes(video_issues(30, 1920, 1080)) == {"low_fps"}
    assert codes(video_issues(60, 1080, 1920)) == {"portrait"}
    assert codes(video_issues(60, 854, 480)) == {"low_resolution"}
    assert video_issues(59.94, 1920, 1080) == []


def high_centered_camera() -> Camera:
    f, w, h = 750.0, 1280, 720  # phone main camera: wide enough for the whole court
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    center = np.array([0.0, -20.0, 3.2])
    fwd = (np.array([0.0, 0.0, 0.0]) - center) / np.linalg.norm(center)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    rot = np.vstack([right, np.cross(fwd, right), fwd])
    return Camera(k, rot, -rot @ center)


def test_low_off_center_camera_gets_placement_issues() -> None:
    cam = true_camera()  # 1.6 m high, 1.5 m to the side, 5.5 m behind the baseline
    report = setup_report(list(np.arange(0, 1, 1 / 60)), 1280, 720, calibration_of(cam), cam)
    assert report.camera_height_m is not None and abs(report.camera_height_m - 1.6) < 0.05
    assert "low_camera" in codes(report.issues)
    assert "low_fps" not in codes(report.issues)


def test_reference_setup_has_no_issues() -> None:
    cam = high_centered_camera()
    report = setup_report(list(np.arange(0, 1, 1 / 60)), 1280, 720, calibration_of(cam), cam)
    assert report.issues == []
    assert report.court_corners_in_frame == 4
