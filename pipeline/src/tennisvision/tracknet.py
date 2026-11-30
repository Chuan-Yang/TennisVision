"""TrackNetV3 ball detector (inference only).

Network definition and pre/post-processing follow TrackNetV3
(https://github.com/qaz812345/TrackNetV3), Copyright (c) 2024 qaz812345, MIT License.
Pretrained checkpoints from that project are MIT licensed too; they were trained on
badminton shuttlecocks, so tennis performance must be measured (and may need fine-tuning).

Checkpoints are pickles: always loaded with `weights_only=True`, which refuses
arbitrary objects, so a tampered file cannot execute code on load.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from tennisvision.frames import FrameCache

IN_W, IN_H = 512, 288


class _Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _ConvStack(nn.Module):
    """2 or 3 Conv2DBlocks; attribute names match the checkpoint's state dict."""

    def __init__(self, in_dim: int, out_dim: int, n: int):
        super().__init__()
        self.conv_1 = _Conv2DBlock(in_dim, out_dim)
        self.conv_2 = _Conv2DBlock(out_dim, out_dim)
        if n == 3:
            self.conv_3 = _Conv2DBlock(out_dim, out_dim)
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_2(self.conv_1(x))
        return self.conv_3(x) if self.n == 3 else x


class TrackNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.down_block_1 = _ConvStack(in_dim, 64, 2)
        self.down_block_2 = _ConvStack(64, 128, 2)
        self.down_block_3 = _ConvStack(128, 256, 3)
        self.bottleneck = _ConvStack(256, 512, 3)
        self.up_block_1 = _ConvStack(768, 256, 3)
        self.up_block_2 = _ConvStack(384, 128, 2)
        self.up_block_3 = _ConvStack(192, 64, 2)
        self.predictor = nn.Conv2d(64, out_dim, (1, 1))
        self.pool = nn.MaxPool2d((2, 2), stride=(2, 2))
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(self.pool(x1))
        x3 = self.down_block_3(self.pool(x2))
        x = self.bottleneck(self.pool(x3))
        x = self.up_block_1(torch.cat([self.up(x), x3], dim=1))
        x = self.up_block_2(torch.cat([self.up(x), x2], dim=1))
        x = self.up_block_3(torch.cat([self.up(x), x1], dim=1))
        return torch.sigmoid(self.predictor(x))


@dataclass(frozen=True)
class LoadedTrackNet:
    model: TrackNet
    seq_len: int
    device: torch.device


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tracknet(path: Path, device: torch.device | None = None) -> LoadedTrackNet:
    device = device or pick_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    params = ckpt["param_dict"]
    if params.get("bg_mode") != "concat":
        raise ValueError(f"unsupported TrackNet bg_mode {params.get('bg_mode')!r} (need 'concat')")
    seq_len = int(params["seq_len"])
    model = TrackNet(in_dim=(seq_len + 1) * 3, out_dim=seq_len)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return LoadedTrackNet(model, seq_len, device)


def _prep(bgr: np.ndarray) -> np.ndarray:
    """BGR frame -> (3, H, W) float RGB in [0, 1] at network resolution."""
    rgb = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
    return np.moveaxis(np.asarray(rgb.resize((IN_W, IN_H)), np.float32) / 255.0, -1, 0)


def heatmap_location(
    heatmap: np.ndarray, threshold: float = 0.5
) -> tuple[float, float, float] | None:
    """Center of the largest above-threshold blob, plus the heatmap peak as confidence."""
    binary = (heatmap > threshold).astype(np.uint8)
    if not binary.any():
        return None
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda r: r[2] * r[3])
    return x + w / 2, y + h / 2, float(heatmap[y : y + h, x : x + w].max())


@torch.no_grad()
def detect_ball(
    cache: FrameCache,
    net: LoadedTrackNet,
    background_bgr: np.ndarray,
    *,
    batch_size: int = 4,
    threshold: float = 0.5,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> np.ndarray:
    """Per-frame ball (x, y, confidence) in original pixels; NaN rows where none found.

    Frames go through in non-overlapping windows of `seq_len`; the last window is padded
    with its final frame.
    """
    n = cache.index.frame_count
    sx, sy = cache.index.width / IN_W, cache.index.height / IN_H
    background = _prep(background_bgr)
    out = np.full((n, 3), np.nan)

    def frame(i: int) -> np.ndarray:
        img = cv2.imread(str(cache.frame_path(min(i, n - 1))))
        if img is None:
            raise FileNotFoundError(cache.frame_path(i))
        return _prep(img)

    starts = list(range(0, n, net.seq_len))
    for b in range(0, len(starts), batch_size):
        chunk = starts[b : b + batch_size]
        batch = np.stack(
            [
                np.concatenate([background, *(frame(s + k) for k in range(net.seq_len))], axis=0)
                for s in chunk
            ]
        )
        heat = net.model(torch.from_numpy(batch).to(net.device)).float().cpu().numpy()
        for s, maps in zip(chunk, heat, strict=True):
            for k in range(net.seq_len):
                f = s + k
                if f >= n:
                    break
                loc = heatmap_location(maps[k], threshold)
                if loc is not None:
                    out[f] = (loc[0] * sx, loc[1] * sy, loc[2])
        progress(min(chunk[-1] + net.seq_len, n), n)
    return out
