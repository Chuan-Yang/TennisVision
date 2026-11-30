"""How well a recording matches the setup the pipeline (and SwingVision) is built for.

Reference setup: 60 fps, landscape, phone high on the back fence (2.5-3.5 m), centered
behind the baseline, with the whole court in view. Each shortfall becomes an issue with
a plain-language fix; nothing here changes the analysis itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from tennisvision.calibration import CourtCalibration
from tennisvision.camera import Camera
from tennisvision.court import DOUBLES_WIDTH, LENGTH

Severity = Literal["warning", "tip"]

MIN_FPS = 50.0
LOW_CAMERA_M = 2.0
VERY_LOW_CAMERA_M = 1.2
OFF_CENTER_M = 2.5
MIN_HEIGHT_PX = 720


@dataclass(frozen=True)
class SetupIssue:
    code: str
    severity: Severity
    message: str


@dataclass
class SetupReport:
    fps: float
    width: int
    height: int
    camera_height_m: float | None = None
    camera_behind_baseline_m: float | None = None
    camera_offset_m: float | None = None
    court_corners_in_frame: int | None = None
    issues: list[SetupIssue] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def measured_fps(timestamps: list[float]) -> float:
    """Median frame rate from presentation times (phones record variable frame rate)."""
    dt = np.diff(np.asarray(timestamps, float))
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else 0.0


def video_issues(fps: float, width: int, height: int) -> list[SetupIssue]:
    """Checks that need only the video itself (usable even when no court is found)."""
    issues = []
    if height > width:
        issues.append(
            SetupIssue(
                "portrait",
                "warning",
                "The video is portrait. Record in landscape so the whole court fits "
                "across the frame.",
            )
        )
    if 0 < fps < MIN_FPS:
        issues.append(
            SetupIssue(
                "low_fps",
                "warning",
                f"Recorded at {round(fps)} fps. Record at 60 fps: at 30 fps a fast ball moves "
                "about a meter between frames, so bounces fall between frames and landing "
                "spots and rally counts get less accurate.",
            )
        )
    if min(width, height) < MIN_HEIGHT_PX:
        issues.append(
            SetupIssue(
                "low_resolution",
                "warning",
                f"The video is {width}x{height}. Record at 1080p (or at least 720p): "
                "the far-court ball is only a few pixels wide.",
            )
        )
    return issues


def setup_report(
    timestamps: list[float],
    width: int,
    height: int,
    calib: CourtCalibration | None,
    camera: Camera | None,
) -> SetupReport:
    fps = measured_fps(timestamps)
    report = SetupReport(fps=round(fps, 2), width=width, height=height)
    report.issues += video_issues(fps, width, height)
    if calib is None or camera is None:
        return report

    x, y, z = (float(v) for v in camera.center)
    report.camera_height_m = round(z, 2)
    report.camera_behind_baseline_m = round(abs(y) - LENGTH / 2, 2)
    report.camera_offset_m = round(x, 2)
    hx, hy = DOUBLES_WIDTH / 2, LENGTH / 2
    corners = calib.to_image(np.array([(-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy)]))
    inside = int(sum(0 <= px < calib.width and 0 <= py < calib.height for px, py in corners))
    report.court_corners_in_frame = inside

    if z < LOW_CAMERA_M:
        report.issues.append(
            SetupIssue(
                "low_camera",
                "warning" if z < VERY_LOW_CAMERA_M else "tip",
                f"The camera is about {z:.1f} m high. Mount it higher, ideally at the top of "
                "the back fence (2.5-3.5 m): from low down the far court hides behind the net, "
                "which makes far landing spots less accurate.",
            )
        )
    if abs(x) > OFF_CENTER_M:
        report.issues.append(
            SetupIssue(
                "off_center",
                "tip",
                f"The camera is about {abs(x):.1f} m to the side of the center line. "
                "Center it behind the middle of the baseline.",
            )
        )
    if inside < 4:
        report.issues.append(
            SetupIssue(
                "court_cut_off",
                "tip",
                f"{4 - inside} of the 4 court corners are out of frame. Mount the camera higher "
                "or further back (or zoom out) so the whole court, both baselines and "
                "sidelines, is in view.",
            )
        )
    return report
