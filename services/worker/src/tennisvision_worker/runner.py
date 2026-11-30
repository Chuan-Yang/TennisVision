"""Runs the TennisVision pipeline for one uploaded video."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from tennisvision_worker.worker import Progress

# Share of the progress bar for each step (frame decode, detection, the rest, exports).
_STEPS = {
    "frames": (0.0, 0.10),
    "detect": (0.10, 0.75),
    "events": (0.75, 0.80),
    "export": (0.80, 0.90),
}
EXPORT_HEIGHT = 720
EXPORT_BIT_RATE = 2_000_000


class PipelineRunner:
    """Loads the ball detector once and reuses it across jobs."""

    def __init__(self, weights: Path, *, export_videos: bool = True):
        self.weights = weights
        self.export_videos = export_videos
        self._net = None
        self._lock = threading.Lock()

    def _detector(self):  # type: ignore[no-untyped-def]
        from tennisvision import wasb

        with self._lock:
            if self._net is None:
                if not self.weights.exists():
                    raise FileNotFoundError(f"ball detector weights missing: {self.weights}")
                self._net = wasb.load_wasb(self.weights)
            return self._net

    def __call__(self, video: Path, out_dir: Path, progress: Progress) -> None:
        from tennisvision import wasb
        from tennisvision.analyze import run
        from tennisvision.frames import extract_frames
        from tennisvision.rallies import Rally, export_segments, highlight_rallies

        def step(name: str, frac: float, label: str) -> None:
            lo, hi = _STEPS[name]
            progress(label, lo + (hi - lo) * frac)

        step("frames", 0.0, "reading video")
        # Frames live next to the job's output so finishing the job frees the disk space.
        cache = extract_frames(video, out_dir.parent / "frames")
        net = self._detector()

        def detect(c, _bg, calib):  # type: ignore[no-untyped-def]
            return wasb.detect_ball(
                c,
                net,
                options=wasb.default_options(calib, c.index.width, c.index.height),
                progress=lambda done, total: step("detect", done / max(total, 1), "tracking ball"),
            )

        def on_stage(label: str) -> None:
            if label.startswith("finding") or label.startswith("listening"):
                step("events", 0.5, label)
            elif label.startswith("calibrating"):
                step("detect", 0.0, label)

        analysis = run(cache, detect, out_dir, video_path=video, progress=on_stage)

        if self.export_videos and analysis.rallies:
            rallies: list[Rally] = analysis.rallies
            targets = [("rallies.mp4", rallies), ("highlights.mp4", highlight_rallies(rallies))]
            for i, (name, chosen) in enumerate(targets):
                export_segments(
                    video,
                    [(r.start_t, r.end_t) for r in chosen],
                    out_dir / name,
                    max_height=EXPORT_HEIGHT,
                    bit_rate=EXPORT_BIT_RATE,
                    progress=lambda f, i=i: step(
                        "export", (i + f) / len(targets), "cutting videos"
                    ),
                )
        (out_dir / "meta.json").write_text(
            json.dumps(
                {"width": cache.index.width, "height": cache.index.height, "fps": cache.index.fps}
            )
        )
