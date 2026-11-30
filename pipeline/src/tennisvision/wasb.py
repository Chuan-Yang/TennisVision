"""WASB ball detector (inference only), with tennis-trained weights.

Model config, pre/post-processing and the online tracker follow WASB-SBDT
(https://github.com/nttcom/WASB-SBDT), Copyright (c) 2023 NTT Communications
Corporation, MIT License. Pretrained weights come from that project's MODEL_ZOO.
Checkpoints load with `weights_only=True`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from tennisvision._wasb_hrnet import HRNet
from tennisvision.frames import FrameCache

IN_W, IN_H = 512, 288
FRAMES = 3
SCORE_THRESHOLD = 0.5
MAX_DISP_PX = 300.0
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

WASB_CONFIG: dict = {
    "frames_in": FRAMES,
    "frames_out": FRAMES,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 1,
                "BLOCK": "BOTTLENECK",
                "NUM_BLOCKS": [1],
                "NUM_CHANNELS": [32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE2": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2],
                "NUM_CHANNELS": [16, 32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE3": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64],
                "FUSE_METHOD": "SUM",
            },
            "STAGE4": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64, 128],
                "FUSE_METHOD": "SUM",
            },
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        },
        "INIT_WEIGHTS": True,
    },
}


class _AttrDict(dict):
    """The vendored HRNet reads its config both as cfg["X"] and cfg.X."""

    def __getattr__(self, key: str) -> object:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _attrdict(obj: object) -> object:
    if isinstance(obj, dict):
        return _AttrDict({k: _attrdict(v) for k, v in obj.items()})
    return obj


@dataclass(frozen=True)
class LoadedWASB:
    model: HRNet
    device: torch.device


def load_wasb(path: Path, device: torch.device | None = None) -> LoadedWASB:
    from tennisvision.tracknet import pick_device

    device = device or pick_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = HRNet(_attrdict(WASB_CONFIG))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return LoadedWASB(model, device)


def _prep(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)[..., ::-1]
    return np.moveaxis((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD, -1, 0)


def heatmap_blobs(
    heatmap: np.ndarray, threshold: float = SCORE_THRESHOLD
) -> list[tuple[float, float, float]]:
    """Every above-threshold blob as (x, y, score): heatmap-weighted center and mass."""
    if heatmap.max() <= threshold:
        return []
    n, labels = cv2.connectedComponents((heatmap > threshold).astype(np.uint8))
    blobs = []
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        w = heatmap[ys, xs]
        blobs.append(
            (float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.sum()))
        )
    return blobs


class OnlineTracker:
    """WASB's tracker: keep detections near the last position; prefer high score and
    closeness to a constant-acceleration prediction."""

    def __init__(self, max_disp: float = MAX_DISP_PX):
        self.max_disp = max_disp
        self.history: list[np.ndarray | None] = []

    def _predict(self) -> np.ndarray | None:
        if len(self.history) < 3 or any(p is None for p in self.history[-3:]):
            return None
        p1, p2, p3 = self.history[-1], self.history[-2], self.history[-3]
        assert p1 is not None and p2 is not None and p3 is not None
        acc = (p1 - p2) - (p2 - p3)
        vel = (p1 - p2) + acc
        return p1 + vel + acc / 2

    def update(self, dets: list[tuple[float, float, float]]) -> tuple[float, float, float] | None:
        last = self.history[-1] if self.history else None
        if last is not None:
            dets = [d for d in dets if np.hypot(d[0] - last[0], d[1] - last[1]) < self.max_disp]
        pred = self._predict()
        best, best_score = None, -np.inf
        for d in dets:
            score = d[2] - (float(np.hypot(*(pred - d[:2]))) if pred is not None else 0.0)
            if score > best_score:
                best, best_score = d, score
        self.history.append(None if best is None else np.array(best[:2]))
        return best


@torch.no_grad()
def detect_ball(
    cache: FrameCache,
    net: LoadedWASB,
    *,
    batch_size: int = 8,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> np.ndarray:
    """Per-frame ball (x, y, score) in original pixels; NaN rows where none."""
    n = cache.index.frame_count
    sx, sy = cache.index.width / IN_W, cache.index.height / IN_H
    out = np.full((n, 3), np.nan)
    tracker = OnlineTracker()

    def frame(i: int) -> np.ndarray:
        img = cv2.imread(str(cache.frame_path(min(i, n - 1))))
        if img is None:
            raise FileNotFoundError(cache.frame_path(i))
        return _prep(img)

    starts = list(range(0, n, FRAMES))
    for b in range(0, len(starts), batch_size):
        chunk = starts[b : b + batch_size]
        batch = np.stack([np.concatenate([frame(s + k) for k in range(FRAMES)]) for s in chunk])
        logits = net.model(torch.from_numpy(batch).to(net.device))[0]
        heat = torch.sigmoid(logits).float().cpu().numpy()
        for s, maps in zip(chunk, heat, strict=True):
            for k in range(FRAMES):
                f = s + k
                if f >= n:
                    break
                dets = [(x * sx, y * sy, score) for x, y, score in heatmap_blobs(maps[k])]
                best = tracker.update(dets)
                if best is not None:
                    out[f] = best
        progress(min(chunk[-1] + FRAMES, n), n)
    return out
