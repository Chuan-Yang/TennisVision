"""Text recognition via the macOS Vision framework (install the `swingvision` extra)."""

from __future__ import annotations

import cv2
import numpy as np


class OcrUnavailableError(RuntimeError):
    pass


def vision_ocr(image_bgr: np.ndarray) -> list[str]:
    """Recognized text lines, top-to-bottom then left-to-right."""
    try:
        import Vision
        from Foundation import NSData
    except ImportError as exc:
        raise OcrUnavailableError(
            "macOS Vision OCR needs pyobjc: run `uv sync --extra swingvision` on macOS"
        ) from exc

    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("could not encode image for OCR")
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    success, error = handler.performRequests_error_([request], None)
    if not success:
        raise RuntimeError(f"Vision OCR failed: {error}")

    lines = []
    for result in request.results() or []:
        box = result.boundingBox()
        text = result.topCandidates_(1)[0].string()
        lines.append((-round(box.origin.y + box.size.height / 2, 2), box.origin.x, str(text)))
    return [text for *_, text in sorted(lines)]
