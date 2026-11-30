"""ITF singles/doubles court geometry in meters.

Origin at court center. x runs across the court, y along its length.
Camera sits behind the near baseline: near = -y, far = +y, left = -x as seen from the camera.
"""

from __future__ import annotations

LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
SERVICE_LINE_FROM_NET = 6.40

_BX = DOUBLES_WIDTH / 2
_SX = SINGLES_WIDTH / 2
_BY = LENGTH / 2
_SY = SERVICE_LINE_FROM_NET

COURT_KEYPOINTS: dict[str, tuple[float, float]] = {
    "far_doubles_left": (-_BX, _BY),
    "far_singles_left": (-_SX, _BY),
    "far_singles_right": (_SX, _BY),
    "far_doubles_right": (_BX, _BY),
    "far_service_left": (-_SX, _SY),
    "far_service_center": (0.0, _SY),
    "far_service_right": (_SX, _SY),
    "near_service_left": (-_SX, -_SY),
    "near_service_center": (0.0, -_SY),
    "near_service_right": (_SX, -_SY),
    "near_doubles_left": (-_BX, -_BY),
    "near_singles_left": (-_SX, -_BY),
    "near_singles_right": (_SX, -_BY),
    "near_doubles_right": (_BX, -_BY),
}


def in_singles_court(x: float, y: float) -> bool:
    return abs(x) <= _SX and abs(y) <= _BY
