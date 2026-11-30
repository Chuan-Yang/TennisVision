from __future__ import annotations

from tennisvision.analyze import Bounce, dead_balls, out_by_m
from tennisvision.rallies import segment_rallies

HITS = [0.0, 1.9, 3.8, 5.7]
BOUNCES = [1.0, 2.9, 4.8, 6.6]


def bounce(t: float, x: float, y: float, result: str) -> Bounce:
    return Bounce(0, t, 0, 0, x, y, "far" if y > 0 else "near", result == "in", result)


def test_quick_restart_after_a_net_ball_is_a_new_rally() -> None:
    merged = segment_rallies(HITS, BOUNCES, video_end_t=10)
    split = segment_rallies(HITS, BOUNCES, video_end_t=10, dead_ball_t=[2.9])
    assert len(merged) == 1
    assert [(r.first_event_t, r.last_event_t) for r in split] == [(0.0, 2.9), (3.8, 6.6)]


def test_dead_ball_hits_do_not_split() -> None:
    # Only a landing ends a point; a hit at a "dead" time is ignored.
    assert len(segment_rallies(HITS, BOUNCES, video_end_t=10, dead_ball_t=[1.9])) == 1


def test_only_clear_outs_and_nets_end_a_point() -> None:
    bounces = [
        bounce(1.0, 1.0, 8.0, "in"),
        bounce(2.0, 4.2, 8.0, "out"),  # 9 cm wide: within our error, play on
        bounce(3.0, 1.0, 12.6, "out"),  # 70 cm long: point over
        bounce(4.0, 0.5, 0.0, "net"),
    ]
    assert abs(out_by_m(bounces[1]) - 0.085) < 0.01
    assert dead_balls(bounces) == [3.0, 4.0]
