from __future__ import annotations

import numpy as np
import pytest
import torch

from tennisvision.analyze import Analysis, Bounce, Hit, compare_with_swingvision, draw_bounce_map
from tennisvision.events import clean_track, detect_events, segments
from tennisvision.tracknet import TrackNet, heatmap_location, load_tracknet


def trajectory(n: int = 80) -> np.ndarray:
    """Ball falls, bounces at frame 30 (loses speed), then is hit at frame 55 (gains speed)."""
    xy = np.full((n, 2), np.nan)
    for f in range(n):
        if f <= 30:
            xy[f] = (300 + 4 * f, 200 + 0.25 * f**2 + 2 * f)
        elif f <= 55:
            t = f - 30
            xy[f] = (420 + 3 * t, 485 - 9 * t + 0.25 * t**2)
        else:
            t = f - 55
            xy[f] = (495 - 8 * t, 418.75 - 16 * t + 0.25 * t**2)
    return xy


def test_detect_events_bounce_then_hit() -> None:
    events = detect_events(trajectory())
    kinds = [(e.kind, e.frame) for e in events]
    assert [k for k, _ in kinds] == ["bounce", "hit"]
    bounce, hit = events
    assert abs(bounce.frame - 30) <= 1
    assert (bounce.x, bounce.y) == pytest.approx((420, 485), abs=6)
    assert abs(hit.frame - 55) <= 1
    assert bounce.speed_ratio < 1 < hit.speed_ratio


def test_detect_events_ignores_smooth_flight() -> None:
    f = np.arange(40)
    xy = np.c_[100 + 5 * f, 300 - 10 * f + 0.3 * f**2]
    assert detect_events(xy) == []


def test_segments_split_on_gaps_and_jumps() -> None:
    xy = np.full((40, 2), np.nan)
    xy[0:10] = np.c_[np.arange(10) * 5.0, np.zeros(10)]
    xy[20:30] = np.c_[np.arange(10) * 5.0, np.zeros(10)]
    xy[30:40] = np.c_[np.arange(10) * 5.0 + 500, np.zeros(10)]
    assert [(s[0], s[-1]) for s in segments(xy)] == [(0, 9), (20, 29), (30, 39)]


def test_clean_track_drops_static_and_outside_roi() -> None:
    xy = np.full((100, 2), np.nan)
    xy[:60] = (50.0, 50.0)
    xy[60:] = np.c_[200 + np.arange(40) * 6.0, np.full(40, 100.0)]
    roi = np.ones((300, 600), bool)
    roi[:, 400:] = False
    cleaned = clean_track(xy, roi)
    assert np.isnan(cleaned[:60]).all()
    kept = ~np.isnan(cleaned[60:, 0])
    assert kept.sum() == sum(200 + i * 6 < 400 for i in range(40))


def bounce(frame: int, x: float, y: float) -> Bounce:
    return Bounce(frame, frame / 30, 0, 0, x, y, "far" if y > 0 else "near", True)


def test_compare_with_swingvision() -> None:
    analysis = Analysis(
        video_id="v",
        calibration_residual_px=0.5,
        ball_frames=10,
        frame_count=100,
        bounces=[bounce(10, 0, -5), bounce(50, 1, 8), bounce(90, 0, 0)],
        hits=[Hit(5, 0.1, 0, 0)],
    )
    sv = {
        "shots": [
            {
                "hit_orig_frame": 4,
                "hit_t": 0.13,
                "bounce": {"orig_frame": 12, "t": 0.4, "court_x": 0, "court_y": -6},
            },
            {
                "hit_orig_frame": 40,
                "hit_t": 1.33,
                "bounce": {"orig_frame": 52, "t": 1.73, "court_x": 1, "court_y": 9},
            },
            {
                "hit_orig_frame": 60,
                "hit_t": 2.0,
                "bounce": {"orig_frame": 70, "t": 2.33, "court_x": 2, "court_y": 7},
            },
        ]
    }
    cmp = compare_with_swingvision(analysis, sv)
    assert cmp["bounces_matched"] == 2
    assert cmp["bounce_distance_m_median"] == 1.0
    assert cmp["near_half"] == {"swingvision": 1, "matched": 1}
    assert cmp["far_half"] == {"swingvision": 2, "matched": 1}
    assert cmp["hits_matched"] == 1
    assert cmp["rallies_swingvision"] == 1
    assert cmp["rally_shots_swingvision"] == [3]


def test_draw_bounce_map() -> None:
    img = draw_bounce_map([bounce(1, 0, 5), bounce(2, 6, -3)])
    assert img.ndim == 3 and img.shape[2] == 3


def test_heatmap_location() -> None:
    heat = np.zeros((288, 512), np.float32)
    assert heatmap_location(heat) is None
    heat[100:105, 200:205] = 0.9
    heat[10:12, 10:12] = 0.8
    x, y, conf = heatmap_location(heat)  # type: ignore[misc]
    assert (x, y) == pytest.approx((202.5, 102.5))
    assert conf == pytest.approx(0.9)


def test_tracknet_shapes_and_safe_loading(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = TrackNet(in_dim=27, out_dim=8)
    out = model(torch.zeros(1, 27, 32, 64))
    assert out.shape == (1, 8, 32, 64)
    path = tmp_path / "ck.pt"
    torch.save(
        {"model": model.state_dict(), "param_dict": {"seq_len": 8, "bg_mode": "concat"}}, path
    )
    net = load_tracknet(path, torch.device("cpu"))
    assert net.seq_len == 8
    torch.save(
        {"model": model.state_dict(), "param_dict": {"seq_len": 8, "bg_mode": "subtract"}}, path
    )
    with pytest.raises(ValueError, match="bg_mode"):
        load_tracknet(path, torch.device("cpu"))


def test_detect_events_bridges_gap_at_bounce() -> None:
    xy = trajectory()
    xy[27:35] = np.nan
    bounces = [e for e in detect_events(xy) if e.kind == "bounce"]
    assert len(bounces) == 1
    assert abs(bounces[0].frame - 30) <= 1
    assert (bounces[0].x, bounces[0].y) == pytest.approx((420, 485), abs=8)


def test_detect_events_does_not_bridge_long_gaps() -> None:
    xy = trajectory()
    xy[20:45] = np.nan
    assert all(e.kind != "bounce" or e.frame > 45 for e in detect_events(xy))


def test_second_hit_in_a_row_becomes_bounce() -> None:
    from tennisvision.events import BallEvent, _fix_double_hits

    evs = [
        BallEvent("hit", 10, 0, 0, 3.0, 2.5),
        BallEvent("hit", 40, 0, 0, 3.0, 1.3),
        BallEvent("hit", 70, 0, 0, 3.0, 2.6),
        BallEvent("hit", 200, 0, 0, 3.0, 1.2),
    ]
    assert [e.kind for e in _fix_double_hits(evs)] == ["hit", "bounce", "hit", "hit"]


def test_segment_rallies_and_tempo_length() -> None:
    from tennisvision.rallies import highlight_rallies, segment_rallies

    hits = [2.0, 3.9, 5.8, 7.7, 20.0, 21.9]
    bounces = [2.9, 4.8, 6.7, 8.6, 30.0, 40.5, 41.0]
    rallies = segment_rallies(hits, bounces, video_end_t=60.0)
    assert [(r.first_event_t, r.last_event_t) for r in rallies] == [
        (2.0, 8.6),
        (20.0, 21.9),
        (40.5, 41.0),
    ]
    first = rallies[0]
    assert (first.hits, first.bounces, first.shots) == (4, 4, 4)
    assert first.start_t == pytest.approx(0.5) and first.end_t == pytest.approx(10.1)
    assert rallies[2].shots == 2
    assert [r.index for r in highlight_rallies(rallies, 2)] == [0, 1]


def test_rally_gap_rule_splits_on_silence() -> None:
    from tennisvision.rallies import segment_rallies

    rallies = segment_rallies([1.0, 2.9, 7.0, 8.9], [], video_end_t=20.0)
    assert len(rallies) == 2
    assert rallies[0].end_t <= rallies[1].start_t
