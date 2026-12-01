from __future__ import annotations

from tennisvision.analyze import Bounce, dead_balls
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


def test_only_net_balls_end_a_point() -> None:
    bounces = [
        bounce(1.0, 1.0, 8.0, "in"),
        bounce(3.0, 1.0, 13.5, "out"),  # players often still play an out ball
        bounce(4.0, 0.5, 0.0, "net"),
    ]
    assert dead_balls(bounces) == [4.0]


def test_silence_with_the_ball_in_play_stays_one_rally() -> None:
    hits, bounces = [0.0, 1.9, 6.5, 8.4], [1.0, 2.9, 7.5]  # nothing seen 2.9-6.5 s
    assert len(segment_rallies(hits, bounces, video_end_t=10)) == 2
    in_play = segment_rallies(hits, bounces, video_end_t=10, ball_in_play=lambda a, b: True)
    assert len(in_play) == 1
    too_long = segment_rallies(
        [0.0, 1.9, 8.5, 10.4], [1.0, 2.9, 9.5], video_end_t=12, ball_in_play=lambda a, b: True
    )
    assert len(too_long) == 2  # past max_bridged_gap_s it is a break regardless


def test_point_over_after_a_vanishing_hit() -> None:
    split = segment_rallies(HITS, BOUNCES, video_end_t=10, ended_after_t=[1.9])
    assert [(r.first_event_t, r.last_event_t) for r in split] == [(0.0, 1.9), (2.9, 6.6)]
