from __future__ import annotations

import pytest

from tennisvision.evaluate import evaluate_ball, evaluate_events, evaluate_rallies
from tennisvision.frames import FrameCache
from tennisvision.labels import BallPoint, Event, LabelSet, Rally


def labels(cache: FrameCache, **kwargs: object) -> LabelSet:
    return LabelSet.empty(cache.index).model_copy(update=kwargs)


def ev(id_: str, kind: str, frame: int, x: float = 0, y: float = 0) -> Event:
    return Event(id=id_, kind=kind, frame=frame, x=x, y=y)  # type: ignore[arg-type]


def by_name(metrics: list) -> dict:
    return {m.name: m for m in metrics}


def test_events_perfect(cache: FrameCache) -> None:
    truth = labels(cache, events=[ev("a", "hit", 5), ev("b", "bounce", 10)])
    m = by_name(evaluate_events(truth, truth))
    assert (m["hit"].tp, m["hit"].fp, m["hit"].fn) == (1, 0, 0)
    assert m["bounce"].f1 == 1.0
    assert m["net"].f1 == 0.0


def test_events_tolerance_and_one_to_one(cache: FrameCache) -> None:
    truth = labels(cache, events=[ev("a", "bounce", 10, 0, 0)])
    pred = labels(cache, events=[ev("p", "bounce", 12, 3, 4), ev("q", "bounce", 11, 0, 0)])
    m = by_name(evaluate_events(truth, pred, frame_tolerance=2))["bounce"]
    assert (m.tp, m.fp, m.fn) == (1, 1, 0)
    assert m.mean_frame_error == 1
    assert m.mean_px_error == 0
    assert m.precision == pytest.approx(0.5)


def test_events_outside_tolerance(cache: FrameCache) -> None:
    truth = labels(cache, events=[ev("a", "hit", 5)])
    pred = labels(cache, events=[ev("p", "hit", 9)])
    m = by_name(evaluate_events(truth, pred, frame_tolerance=2))["hit"]
    assert (m.tp, m.fp, m.fn) == (0, 1, 1)


def test_events_kinds_do_not_cross_match(cache: FrameCache) -> None:
    truth = labels(cache, events=[ev("a", "hit", 5)])
    pred = labels(cache, events=[ev("p", "bounce", 5)])
    m = by_name(evaluate_events(truth, pred))
    assert m["hit"].fn == 1
    assert m["bounce"].fp == 1


def test_ball(cache: FrameCache) -> None:
    truth = labels(
        cache,
        ball=[
            BallPoint(frame=1, x=10, y=10),
            BallPoint(frame=2, x=10, y=10),
            BallPoint(frame=3, x=10, y=10),
            BallPoint(frame=4, visible=False),
            BallPoint(frame=5, visible=False),
        ],
    )
    pred = labels(
        cache,
        ball=[
            BallPoint(frame=1, x=13, y=14),
            BallPoint(frame=2, x=40, y=40),
            BallPoint(frame=4, x=1, y=1),
            BallPoint(frame=20, x=1, y=1),
        ],
    )
    m = evaluate_ball(truth, pred, px_tolerance=5)
    assert (m.tp, m.fp, m.fn) == (1, 2, 2)
    assert m.mean_px_error == 5.0


def test_rallies_ignore_open(cache: FrameCache) -> None:
    truth = labels(
        cache,
        rallies=[
            Rally(id="a", start_frame=0, end_frame=10),
            Rally(id="b", start_frame=20, end_frame=20, open=True),
        ],
    )
    pred = labels(cache, rallies=[Rally(id="p", start_frame=3, end_frame=25)])
    m = by_name(evaluate_rallies(truth, pred, frame_tolerance=5))
    assert (m["rally_start"].tp, m["rally_start"].fn) == (1, 0)
    assert (m["rally_end"].tp, m["rally_end"].fp, m["rally_end"].fn) == (0, 1, 1)
