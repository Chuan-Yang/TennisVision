from __future__ import annotations

import cv2
import numpy as np
import pytest

from tennisvision.calibration import (
    MODEL_LINES,
    CourtCalibration,
    _plausible,
    calibrate,
    detect_lines,
    line_mask,
    region_of_interest,
)
from tennisvision.court import COURT_KEYPOINTS

# Behind-the-baseline view similar to the reference clip.
TRUE_POINTS = {
    "near_singles_left": (160.0, 590.0),
    "near_singles_right": (1160.0, 540.0),
    "far_singles_left": (448.0, 399.0),
    "far_singles_right": (651.0, 396.0),
}


def true_homography() -> np.ndarray:
    src = np.float32([COURT_KEYPOINTS[k] for k in TRUE_POINTS])
    dst = np.float32(list(TRUE_POINTS.values()))
    return cv2.getPerspectiveTransform(src, dst)


def render_court(h_c2i: np.ndarray, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.empty((720, 1280, 3), np.uint8)
    img[:] = (90, 75, 70)
    img[:380] = (200, 120, 40)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    for x1, y1, x2, y2 in MODEL_LINES.values():
        t = np.linspace(0, 1, 200)
        pts = np.c_[x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, np.ones_like(t)] @ h_c2i.T
        xy = (pts[:, :2] / pts[:, 2:3]).astype(np.int32)
        cv2.polylines(img, [xy], False, (235, 235, 235), 2, cv2.LINE_AA)
    return img


def test_detect_lines_finds_long_lines() -> None:
    lines = detect_lines(line_mask(render_court(true_homography())))
    assert len(lines) >= 4
    assert any(min(ln.angle_deg, 180 - ln.angle_deg) < 6 for ln in lines)


def test_calibrate_recovers_known_homography() -> None:
    h_true = true_homography()
    calib = calibrate(render_court(h_true))
    expected = calib.to_image(np.array([COURT_KEYPOINTS[k] for k in TRUE_POINTS]))
    assert expected == pytest.approx(np.array(list(TRUE_POINTS.values())), abs=4.0)
    near_t = calib.keypoints_image()["near_service_center"]
    p = h_true @ np.array([*COURT_KEYPOINTS["near_service_center"], 1.0])
    assert near_t == pytest.approx(p[:2] / p[2], abs=6.0)
    assert calib.residual_px < 1.5


def test_calibrate_consensus_over_several_backgrounds() -> None:
    h_true = true_homography()
    calib = calibrate([render_court(h_true, seed=s) for s in range(3)])
    court = calib.to_court(np.array([TRUE_POINTS["near_singles_left"]]))[0]
    assert court == pytest.approx(COURT_KEYPOINTS["near_singles_left"], abs=0.15)


def test_mirrored_court_fit_is_implausible() -> None:
    h_true = true_homography()
    mirror = np.diag([-1.0, 1.0, 1.0])
    assert _plausible(h_true, 1280, 720)
    assert not _plausible(h_true @ mirror, 1280, 720)


def test_calibrate_is_repeatable() -> None:
    images = [render_court(true_homography(), seed=s) for s in range(2)]
    cv2.setRNGSeed(123)
    first = calibrate(images).image_to_court
    cv2.setRNGSeed(456)
    assert calibrate(images).image_to_court == pytest.approx(first)


def test_calibrate_rejects_blank_image() -> None:
    with pytest.raises(ValueError):
        calibrate(np.full((720, 1280, 3), 90, np.uint8))


def test_calibration_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    calib = CourtCalibration(np.linalg.inv(true_homography()), 1280, 720, 1.0, 0.5)
    calib.save(tmp_path / "c.json")
    loaded = CourtCalibration.load(tmp_path / "c.json")
    assert loaded.image_to_court == pytest.approx(calib.image_to_court)
    pts = np.array([[0.0, 0.0], [3.0, -5.0]])
    assert loaded.to_court(loaded.to_image(pts)) == pytest.approx(pts, abs=1e-6)


def test_region_of_interest_covers_court_and_air_not_far_sides() -> None:
    calib = CourtCalibration(np.linalg.inv(true_homography()), 1280, 720, 1.0, 0.5)
    roi = region_of_interest(calib)
    center = calib.to_image(np.array([[0.0, -3.0]]))[0].astype(int)
    assert roi[center[1], center[0]]
    assert roi[719].all()
    above_net = calib.to_image(np.array([[0.0, 0.0]]))[0].astype(int) - (0, 150)
    assert roi[above_net[1], above_net[0]]
    assert not roi[5, 5]
