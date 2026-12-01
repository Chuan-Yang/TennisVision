"""Automatic court calibration: image <-> court-plane homography from painted lines.

Static camera, so we calibrate once on a median frame (players vanish). Classic approach:
extract thin white lines, fit infinite lines with Hough, then try assignments of two
roughly-horizontal and two roughly-vertical image lines to court-model lines. Each
assignment defines a homography; the one whose projected court model lands on the most
line pixels wins, then gets refined against all model lines.
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennisvision.court import (
    COURT_KEYPOINTS,
    DOUBLES_WIDTH,
    LENGTH,
    SERVICE_LINE_FROM_NET,
    SINGLES_WIDTH,
)
from tennisvision.frames import FrameCache

logger = logging.getLogger(__name__)

_BX, _SX, _BY, _SY = DOUBLES_WIDTH / 2, SINGLES_WIDTH / 2, LENGTH / 2, SERVICE_LINE_FROM_NET

# Painted court lines as (x1, y1, x2, y2) in meters.
MODEL_LINES: dict[str, tuple[float, float, float, float]] = {
    "far_baseline": (-_BX, _BY, _BX, _BY),
    "far_service": (-_SX, _SY, _SX, _SY),
    "near_service": (-_SX, -_SY, _SX, -_SY),
    "near_baseline": (-_BX, -_BY, _BX, -_BY),
    "left_doubles": (-_BX, -_BY, -_BX, _BY),
    "left_singles": (-_SX, -_BY, -_SX, _BY),
    "center_service": (0.0, -_SY, 0.0, _SY),
    "right_singles": (_SX, -_BY, _SX, _BY),
    "right_doubles": (_BX, -_BY, _BX, _BY),
}
# Candidate model lines for the 2+2 search, ordered far->near and left->right.
MODEL_HORIZONTAL = [
    ("far_baseline", _BY),
    ("far_service", _SY),
    ("near_service", -_SY),
    ("near_baseline", -_BY),
]
MODEL_VERTICAL = [
    ("left_doubles", -_BX),
    ("left_singles", -_SX),
    ("right_singles", _SX),
    ("right_doubles", _BX),
]


@dataclass(frozen=True)
class CourtCalibration:
    image_to_court: np.ndarray
    width: int
    height: int
    score: float
    residual_px: float

    @property
    def court_to_image(self) -> np.ndarray:
        return np.linalg.inv(self.image_to_court)

    def to_court(self, pts: np.ndarray) -> np.ndarray:
        return _apply(self.image_to_court, np.asarray(pts, np.float64))

    def to_image(self, pts: np.ndarray) -> np.ndarray:
        return _apply(self.court_to_image, np.asarray(pts, np.float64))

    def keypoints_image(self) -> dict[str, tuple[float, float]]:
        names = list(COURT_KEYPOINTS)
        pts = self.to_image(np.array([COURT_KEYPOINTS[n] for n in names]))
        return {n: (float(x), float(y)) for n, (x, y) in zip(names, pts, strict=True)}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "image_to_court": self.image_to_court.tolist(),
                    "width": self.width,
                    "height": self.height,
                    "score": self.score,
                    "residual_px": self.residual_px,
                    "keypoints_image": self.keypoints_image(),
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: Path) -> CourtCalibration:
        d = json.loads(path.read_text())
        return cls(
            np.array(d["image_to_court"]), d["width"], d["height"], d["score"], d["residual_px"]
        )


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def median_frame(cache: FrameCache, samples: int = 60) -> np.ndarray:
    n = cache.index.frame_count
    idx = np.linspace(0, n - 1, min(samples, n)).astype(int)
    frames = []
    for i in idx:
        img = cv2.imread(str(cache.frame_path(int(i))))
        if img is not None:
            frames.append(img)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def line_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Thin bright low-saturation structures (painted lines), as 0/1."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    return ((tophat > 25) & (hsv[..., 1] < 80) & (hsv[..., 2] > 140)).astype(np.uint8)


@dataclass(frozen=True)
class ImageLine:
    """Infinite line a*x + b*y = c with unit normal (a, b); `length` = supporting segment length."""

    a: float
    b: float
    c: float
    length: float

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.arctan2(-self.a, self.b)) % 180)

    def y_at(self, x: float) -> float:
        return (self.c - self.a * x) / self.b

    def x_at(self, y: float) -> float:
        return (self.c - self.b * y) / self.a


def _segment_to_line(x1: float, y1: float, x2: float, y2: float) -> ImageLine:
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    a, b = -dy / length, dx / length
    if b < 0 or (b == 0 and a < 0):
        a, b = -a, -b
    return ImageLine(a, b, a * x1 + b * y1, length)


def detect_lines(mask: np.ndarray, *, max_gap: int = 10) -> list[ImageLine]:
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 360, 40, minLineLength=40, maxLineGap=max_gap)
    if segs is None:
        return []
    raw = sorted(
        (_segment_to_line(*map(float, s)) for s in segs.reshape(-1, 4)),
        key=lambda ln: -ln.length,
    )
    merged: list[ImageLine] = []
    for ln in raw:
        for i, m in enumerate(merged):
            if abs(ln.a * m.a + ln.b * m.b) > np.cos(np.radians(2.0)) and abs(ln.c - m.c) < 6:
                merged[i] = ImageLine(m.a, m.b, m.c, m.length + ln.length)
                break
        else:
            merged.append(ln)
    return sorted(merged, key=lambda ln: -ln.length)


def _intersect(l1: ImageLine, l2: ImageLine) -> tuple[float, float] | None:
    det = l1.a * l2.b - l1.b * l2.a
    if abs(det) < 1e-6:
        return None
    x = (l1.c * l2.b - l1.b * l2.c) / det
    y = (l1.a * l2.c - l1.c * l2.a) / det
    return x, y


def _model_samples(step: float = 0.25) -> np.ndarray:
    pts = []
    for x1, y1, x2, y2 in MODEL_LINES.values():
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        t = np.linspace(0, 1, n)
        pts.append(np.c_[x1 + (x2 - x1) * t, y1 + (y2 - y1) * t])
    return np.vstack(pts)


def flat_mask(img_bgr: np.ndarray, *, threshold: float = 6.0) -> np.ndarray:
    """Untextured pixels (plain court surface). A model line projected onto one of these
    and finding no paint is real evidence against a fit; one projected onto the net mesh,
    a player, or clutter is not."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return cv2.blur(grad, (9, 9)) < threshold


def _score(
    h_court_to_image: np.ndarray,
    samples: np.ndarray,
    dist: np.ndarray,
    flat: np.ndarray,
    miss_weight: float = 3.0,
) -> float:
    p = np.c_[samples, np.ones(len(samples))] @ h_court_to_image.T
    if np.any(p[:, 2] <= 0):
        return -np.inf
    xy = p[:, :2] / p[:, 2:3]
    hgt, wid = dist.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < wid - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < hgt - 1)
    if inside.sum() < 40:
        return -np.inf
    ij = xy[inside].astype(int)
    d = dist[ij[:, 1], ij[:, 0]]
    # Unique pixels, so a degenerate fit that piles the whole model onto one line
    # cannot score by hitting the same pixels many times.
    hits = len({(x, y) for x, y in ij[d <= 2].tolist()})
    # A model line with no paint under it is evidence against the fit: on bare court
    # anywhere, and anywhere in the near half, which nothing hides from a camera behind
    # the baseline (lighting reflections there defeat the bare-court test). Far-half
    # lines sit behind the net, whose tape and mesh look like paint.
    near_half = samples[inside][:, 1] < -0.5
    misses = ((d > 4) & (flat[ij[:, 1], ij[:, 0]] | near_half)).sum()
    return float(hits - miss_weight * misses)


def _plausible(
    h_court_to_image: np.ndarray, width: int, height: int, min_area_frac: float = 0.08
) -> bool:
    """Singles court must project front-facing, convex, unmirrored, and big: a camera
    behind the baseline sees the court fill a good share of the frame. Rejects fits onto
    clutter such as a neighboring court's net mesh, and mirror-image fits, which only a
    camera under the court could see (they can score as well as the true fit)."""
    corners = np.array([(-_SX, _BY), (_SX, _BY), (_SX, -_BY), (-_SX, -_BY)])
    p = np.c_[corners, np.ones(4)] @ h_court_to_image.T
    if np.any(p[:, 2] <= 0):
        return False
    quad = p[:, :2] / p[:, 2:3]
    if _signed_area(quad) <= 0:
        return False
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return False
    return _signed_area(quad) > min_area_frac * width * height


def _signed_area(quad: np.ndarray) -> float:
    """Shoelace area in image coordinates (y down): positive when the court's far-left,
    far-right, near-right, near-left corners run clockwise on screen, as seen from above."""
    x, y = quad[:, 0], quad[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _refine(
    h_court_to_image: np.ndarray, mask: np.ndarray, radii: tuple[float, ...] = (8.0, 5.0, 3.0, 2.0)
) -> tuple[np.ndarray, float]:
    """Snap sampled model points to the nearest line pixel and re-fit, shrinking the radius."""
    ys, xs = np.nonzero(mask)
    pix = np.c_[xs, ys].astype(np.float32)
    samples = _model_samples(0.1)
    h = h_court_to_image
    residual = np.inf
    for radius in radii:
        proj = _apply(h, samples)
        hgt, wid = mask.shape
        inside = (proj[:, 0] >= 0) & (proj[:, 0] < wid) & (proj[:, 1] >= 0) & (proj[:, 1] < hgt)
        src, dst = samples[inside], proj[inside]
        knn = cv2.flann_Index(pix, {"algorithm": 1, "trees": 4})
        idx, d2 = knn.knnSearch(dst.astype(np.float32), 1, params={})
        near = d2[:, 0] <= radius**2
        if near.sum() < 20:
            break
        matched = pix[idx[near, 0]]
        new_h, inliers = cv2.findHomography(src[near], matched, cv2.RANSAC, 1.5)
        if new_h is None:
            break
        h = new_h
        ok = inliers.ravel().astype(bool)
        err = np.linalg.norm(_apply(h, src[near][ok]) - matched[ok], axis=1)
        residual = float(np.sqrt(np.mean(err**2)))
    return h, residual


@dataclass(frozen=True)
class _Evidence:
    """Per-image data needed to score a court fit."""

    mask: np.ndarray
    dist: np.ndarray
    flat: np.ndarray

    @classmethod
    def of(cls, img_bgr: np.ndarray) -> _Evidence:
        mask = line_mask(img_bgr)
        dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3)
        return cls(mask, dist, flat_mask(img_bgr))


def _candidates(
    img_bgr: np.ndarray,
    ev: _Evidence,
    *,
    horizontal_tol_deg: float,
    max_horizontal: int,
    max_vertical: int,
    keep: int,
) -> list[tuple[float, np.ndarray]]:
    """Top-scoring court->image homographies from 2+2 line assignments."""
    hgt, wid = img_bgr.shape[:2]
    lines = detect_lines(ev.mask)

    # Behind-the-baseline cameras see baselines/service lines nearly flat, while sidelines
    # can be as shallow as ~13 degrees, so "horizontal" must be tight.
    def tilt(ln: ImageLine) -> float:
        return min(ln.angle_deg, 180 - ln.angle_deg)

    # Separate shortlists, so clutter in one orientation (a neighboring court's
    # sidelines, dome seams) cannot crowd out the other.
    horizontal = [ln for ln in lines if tilt(ln) < horizontal_tol_deg][:max_horizontal]
    vertical = [ln for ln in lines if tilt(ln) >= horizontal_tol_deg][:max_vertical]
    if len(horizontal) < 2 or len(vertical) < 2:
        return []
    horizontal.sort(key=lambda ln: ln.y_at(wid / 2))
    vertical.sort(key=lambda ln: ln.x_at(hgt * 0.75))

    samples = _model_samples()
    scored: list[tuple[float, np.ndarray]] = []
    for h_img in itertools.combinations(horizontal, 2):
        for v_img in itertools.combinations(vertical, 2):
            corners_img = [_intersect(h, v) for h in h_img for v in v_img]
            if any(c is None for c in corners_img):
                continue
            for h_mod in itertools.combinations(MODEL_HORIZONTAL, 2):
                for v_mod in itertools.combinations(MODEL_VERTICAL, 2):
                    corners_mod = [(vx, hy) for _, hy in h_mod for _, vx in v_mod]
                    h_c2i = cv2.getPerspectiveTransform(
                        np.float32(corners_mod), np.float32(corners_img)
                    )
                    if _plausible(h_c2i, wid, hgt):
                        s = _score(h_c2i, samples, ev.dist, ev.flat)
                        if np.isfinite(s):
                            scored.append((s, h_c2i))
    scored.sort(key=lambda t: -t[0])
    return scored[:keep]


def calibrate(
    img_bgr: np.ndarray | list[np.ndarray],
    *,
    horizontal_tol_deg: float = 6.0,
    max_horizontal: int = 8,
    max_vertical: int = 10,
    keep_per_image: int = 3,
) -> CourtCalibration:
    """Fit the court model to one or more background images of the same static camera.

    Each image proposes its best fits; every proposal is then scored on all images and
    the most consistent one wins. A wrong fit usually exploits clutter specific to one
    background (a parked player, a faint line), while the true court fits them all.
    """
    images = img_bgr if isinstance(img_bgr, list) else [img_bgr]
    hgt, wid = images[0].shape[:2]
    evidence = [_Evidence.of(img) for img in images]
    proposals: list[np.ndarray] = []
    for img, ev in zip(images, evidence, strict=True):
        proposals += [
            h
            for _, h in _candidates(
                img,
                ev,
                horizontal_tol_deg=horizontal_tol_deg,
                max_horizontal=max_horizontal,
                max_vertical=max_vertical,
                keep=keep_per_image,
            )
        ]
    if not proposals:
        raise ValueError("no court model fit found")

    # Refinement uses RANSAC; a fixed seed makes the same video give the same fit.
    cv2.setRNGSeed(0)
    samples = _model_samples()
    refined = [_refine(h, evidence[0].mask)[0] for h in proposals]
    totals = [
        sum(_score(h, samples, ev.dist, ev.flat) for ev in evidence)
        if _plausible(h, wid, hgt)
        else -np.inf
        for h in refined
    ]
    if not np.isfinite(max(totals)):
        raise ValueError("no court model fit found")
    best = int(np.argmax(totals))
    h_c2i, residual = _refine(refined[best], evidence[0].mask)
    calib = CourtCalibration(
        image_to_court=np.linalg.inv(h_c2i),
        width=wid,
        height=hgt,
        score=round(totals[best] / len(images), 1),
        residual_px=round(residual, 3),
    )
    logger.info("court calibrated", extra={"score": calib.score, "residual_px": calib.residual_px})
    return calib


def video_backgrounds(cache: FrameCache, *, parts: int = 4, samples: int = 40) -> list[np.ndarray]:
    """Median over the whole video first, then one median per time slice."""
    n = cache.index.frame_count
    out = [median_frame(cache, samples=samples * 2)]
    for k in range(parts):
        lo, hi = n * k // parts, n * (k + 1) // parts
        idx = np.linspace(lo, hi - 1, min(samples, hi - lo)).astype(int)
        frames = [
            img for i in idx if (img := cv2.imread(str(cache.frame_path(int(i))))) is not None
        ]
        out.append(np.median(np.stack(frames), axis=0).astype(np.uint8))
    return out


def draw_calibration(img_bgr: np.ndarray, calib: CourtCalibration) -> np.ndarray:
    out = img_bgr.copy()
    for x1, y1, x2, y2 in MODEL_LINES.values():
        pts = calib.to_image(np.c_[np.linspace(x1, x2, 50), np.linspace(y1, y2, 50)])
        cv2.polylines(out, [pts.astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
    for x, y in calib.keypoints_image().values():
        if 0 <= x < calib.width and 0 <= y < calib.height:
            cv2.circle(out, (int(x), int(y)), 3, (0, 255, 255), -1)
    return out


def region_of_interest(
    calib: CourtCalibration, *, margin_m: float = 3.0, near_margin_m: float = 0.5, air_px: int = 400
) -> np.ndarray:
    """Pixels where our ball can appear: the court plus margin, the air above it, and
    everything below the near baseline. Used to drop balls on neighboring courts.

    The near margin stays small: a few meters behind the baseline is often where the
    camera stands, and points behind the camera do not project.
    """
    w, h = calib.width, calib.height
    bx, by = DOUBLES_WIDTH / 2 + margin_m, LENGTH / 2
    far_l, far_r, near_r, near_l = calib.to_image(
        np.array(
            [
                (-bx, by + margin_m),
                (bx, by + margin_m),
                (bx, -by - near_margin_m),
                (-bx, -by - near_margin_m),
            ]
        )
    )
    up = np.array([0.0, air_px])
    mask = np.zeros((h, w), np.uint8)
    for poly in (
        [far_l, far_r, near_r, near_l],
        [far_l - up, far_r - up, far_r, far_l],
        [near_l, far_l, far_l - up, near_l - up],
        [near_r, far_r, far_r - up, near_r - up],
    ):
        pts = np.clip(np.array(poly), -10 * max(w, h), 10 * max(w, h)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    below = int(np.clip(min(near_l[1], near_r[1]), 0, h))
    mask[below:] = 1
    return mask.astype(bool)
