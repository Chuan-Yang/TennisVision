from __future__ import annotations

import numpy as np
import pytest
import torch

from tennisvision import wasb
from tennisvision._wasb_hrnet import HRNet
from tennisvision.analyze import Bounce, Hit, first_bounces_only, plausible_bounce


def test_hrnet_output_shape() -> None:
    model = HRNet(wasb._attrdict(wasb.WASB_CONFIG)).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 9, 64, 128))
    assert out[0].shape == (1, 3, 64, 128)


def test_load_wasb_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = HRNet(wasb._attrdict(wasb.WASB_CONFIG))
    path = tmp_path / "w.pth.tar"
    torch.save({"model_state_dict": model.state_dict()}, path)
    net = wasb.load_wasb(path, torch.device("cpu"))
    assert not net.model.training


def test_heatmap_blobs_weighted_centers() -> None:
    heat = np.zeros((50, 80), np.float32)
    assert wasb.heatmap_blobs(heat) == []
    heat[10, 20:23] = [0.6, 0.9, 0.6]
    heat[40, 70] = 0.7
    blobs = sorted(wasb.heatmap_blobs(heat), key=lambda b: b[0])
    assert len(blobs) == 2
    (x1, y1, s1), (x2, y2, s2) = blobs
    assert (x1, y1, s1) == pytest.approx((21.0, 10.0, 2.1))
    assert (x2, y2, s2) == pytest.approx((70.0, 40.0, 0.7))


def test_online_tracker_prefers_predicted_path_and_rejects_jumps() -> None:
    t = wasb.OnlineTracker(max_disp=100)
    for i in range(3):
        assert t.update([(10.0 * i, 0.0, 1.0)]) == (10.0 * i, 0.0, 1.0)
    on_path, off_path = (30.0, 0.0, 0.8), (30.0, 60.0, 1.0)
    assert t.update([off_path, on_path]) == on_path
    assert t.update([(500.0, 0.0, 5.0)]) is None


@pytest.mark.parametrize(
    ("x", "y", "ok"),
    [
        (0, 0, True),
        (7.5, 0, True),
        (9, 0, False),
        (0, -14, True),
        (0, -15, False),
        (0, 19, True),
        (0, 21, False),
    ],
)
def test_plausible_bounce(x: float, y: float, ok: bool) -> None:
    assert plausible_bounce(x, y) is ok


def _b(t: float, y: float) -> Bounce:
    return Bounce(int(t * 30), t, 0, 0, 0.0, y, "far" if y > 0 else "near", True)


def test_first_bounces_only() -> None:
    bounces = [_b(1.0, 8), _b(1.6, 10), _b(2.4, -6), _b(2.9, -9), _b(4.0, 7), _b(4.5, 9)]
    hits = [Hit(130, 4.3, 0, 0)]
    kept = first_bounces_only(bounces, hits)
    assert [b.t for b in kept] == [1.0, 2.4, 4.0, 4.5]
