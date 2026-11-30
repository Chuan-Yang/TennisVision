"""Full pinhole camera from the court homography.

The court calibration only maps the ground plane. Assuming square pixels and a centered
principal point (true for phone video), the homography also fixes the focal length and
the camera pose (Zhang's method with one unknown intrinsic). That gives 3D: rays through
any pixel, and points above the ground such as the ball at contact.

World frame: court meters, x across, y along (far = +y), z up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tennisvision.calibration import CourtCalibration


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @property
    def focal_px(self) -> float:
        return float(self.K[0, 0])

    @property
    def center(self) -> np.ndarray:
        """Camera position in court coordinates (meters)."""
        return -self.R.T @ self.t

    def project(self, pts: np.ndarray) -> np.ndarray:
        """(N, 3) court points -> (N, 2) pixels."""
        cam = (self.R @ np.asarray(pts, float).T).T + self.t
        uv = (self.K @ cam.T).T
        return uv[:, :2] / uv[:, 2:3]

    def ray(self, px: float, py: float) -> np.ndarray:
        """Unit direction (court frame) of the ray through a pixel."""
        d = self.R.T @ np.linalg.solve(self.K, np.array([px, py, 1.0]))
        return d / np.linalg.norm(d)

    def point_on_plane_z(self, px: float, py: float, z: float) -> np.ndarray | None:
        """Where the pixel's ray crosses the horizontal plane at height `z`."""
        c, d = self.center, self.ray(px, py)
        if abs(d[2]) < 1e-9:
            return None
        s = (z - c[2]) / d[2]
        return None if s <= 0 else c + s * d

    def point_on_plane_y(self, px: float, py: float, y: float) -> np.ndarray | None:
        """Where the pixel's ray crosses the vertical plane at court depth `y`."""
        c, d = self.center, self.ray(px, py)
        if abs(d[1]) < 1e-9:
            return None
        s = (y - c[1]) / d[1]
        return None if s <= 0 else c + s * d


def camera_from_calibration(calib: CourtCalibration) -> Camera:
    """Closed-form estimate, then refined: search the focal length and solve the pose
    against court points (as the homography sees them) with PnP, keeping the best fit."""
    initial = _closed_form(calib)
    obj, img = _court_correspondences(calib)
    best: tuple[float, Camera] | None = None
    for f in np.geomspace(initial.focal_px * 0.5, initial.focal_px * 2.0, 61):
        cam = _pnp(obj, img, f, calib.width, calib.height)
        if cam is None:
            continue
        err = float(np.sqrt(np.mean(np.sum((cam.project(obj) - img) ** 2, axis=1))))
        if best is None or err < best[0]:
            best = (err, cam)
    if best is None:
        return initial
    lo, hi = best[1].focal_px / 1.03, best[1].focal_px * 1.03
    for f in np.linspace(lo, hi, 25):
        cam = _pnp(obj, img, f, calib.width, calib.height)
        if cam is None:
            continue
        err = float(np.sqrt(np.mean(np.sum((cam.project(obj) - img) ** 2, axis=1))))
        if err < best[0]:
            best = (err, cam)
    return _z_up(best[1])


def reprojection_error_px(cam: Camera, calib: CourtCalibration) -> float:
    obj, img = _court_correspondences(calib)
    return float(np.sqrt(np.mean(np.sum((cam.project(obj) - img) ** 2, axis=1))))


def _court_correspondences(
    calib: CourtCalibration, step_m: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(-5.5, 5.51, step_m)
    ys = np.arange(-11.9, 11.91, step_m)
    grid = np.array([(x, y) for x in xs for y in ys])
    img = calib.to_image(grid)
    inside = (
        (img[:, 0] >= 0) & (img[:, 0] < calib.width) & (img[:, 1] >= 0) & (img[:, 1] < calib.height)
    )
    obj = np.c_[grid[inside], np.zeros(inside.sum())]
    return obj, img[inside]


def _pnp(obj: np.ndarray, img: np.ndarray, f: float, width: int, height: int) -> Camera | None:
    import cv2

    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    ok, rvec, tvec = cv2.solvePnP(
        obj.astype(np.float64), img.astype(np.float64), k, None, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    return Camera(k, rot, tvec.ravel())


def _z_up(cam: Camera) -> Camera:
    """z must point up: a point 1 m above the court center appears higher in the image."""
    ground, above = cam.project(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    if above[1] > ground[1]:
        flip = np.diag([1.0, 1.0, -1.0])
        return Camera(cam.K, cam.R @ flip, cam.t)
    return cam


def _closed_form(calib: CourtCalibration) -> Camera:
    h = calib.court_to_image / calib.court_to_image[2, 2]
    cx, cy = calib.width / 2, calib.height / 2
    shift = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    hc = shift @ h
    h1, h2 = hc[:, 0], hc[:, 1]

    # Orthogonal, equal-length rotation columns with K = diag(f, f, 1).
    estimates = []
    den1 = h1[2] * h2[2]
    if abs(den1) > 1e-12:
        estimates.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / den1)
    den2 = h1[2] ** 2 - h2[2] ** 2
    if abs(den2) > 1e-12:
        estimates.append(-(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den2)
    f2 = [e for e in estimates if e > 0]
    if not f2:
        raise ValueError("cannot recover focal length from this calibration")
    f = float(np.sqrt(np.median(f2)))
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

    kinv = np.linalg.inv(k)
    r1, r2, tt = kinv @ h[:, 0], kinv @ h[:, 1], kinv @ h[:, 2]
    lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
    r1, r2, tt = r1 * lam, r2 * lam, tt * lam
    if tt[2] < 0:
        r1, r2, tt = -r1, -r2, -tt
    rot = np.column_stack([r1, r2, np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(rot)
    rot = u @ vt
    return _z_up(Camera(k, rot, tt))
