from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tennisvision.court import COURT_KEYPOINTS, LENGTH, SINGLES_WIDTH, in_singles_court
from tennisvision.frames import FrameCache
from tennisvision.labels import (
    BallPoint,
    CourtPoint,
    Event,
    LabelError,
    LabelSet,
    Rally,
    load_labels,
    save_labels,
)


def make_labels(cache: FrameCache, **kwargs: object) -> LabelSet:
    return LabelSet.empty(cache.index).model_copy(update=kwargs)


def test_roundtrip(cache: FrameCache, tmp_path: Path) -> None:
    labels = LabelSet.model_validate(
        {
            **LabelSet.empty(cache.index).model_dump(),
            "events": [{"id": "a", "kind": "hit", "frame": 3, "x": 1, "y": 2, "player": "near"}],
            "ball": [{"frame": 3, "x": 1, "y": 2}, {"frame": 4, "visible": False}],
            "rallies": [{"id": "r", "start_frame": 1, "end_frame": 9}],
            "court": {"near_doubles_left": {"x": 5, "y": 6, "frame": 0}},
        }
    )
    path = tmp_path / "l.json"
    save_labels(labels, path)
    assert load_labels(path) == labels


def test_normalized_sorts_and_sets_times(cache: FrameCache) -> None:
    labels = make_labels(
        cache,
        events=[
            Event(id="b", kind="bounce", frame=10, x=0, y=0),
            Event(id="a", kind="hit", frame=2, x=0, y=0),
        ],
        ball=[BallPoint(frame=5, x=1, y=1), BallPoint(frame=1, x=1, y=1)],
    ).normalized(cache.index)
    assert [e.id for e in labels.events] == ["a", "b"]
    assert labels.events[1].t == cache.index.timestamps[10]
    assert [b.frame for b in labels.ball] == [1, 5]


def test_normalized_rejects_other_video(cache: FrameCache) -> None:
    labels = LabelSet.empty(cache.index)
    labels.video.video_id = "other"
    with pytest.raises(LabelError, match="other"):
        labels.normalized(cache.index)


@pytest.mark.parametrize(
    "patch",
    [
        {"events": [{"id": "a", "kind": "smash", "frame": 1, "x": 0, "y": 0}]},
        {"events": [{"id": "a", "kind": "hit", "frame": 999, "x": 0, "y": 0}]},
        {
            "events": [
                {"id": "a", "kind": "hit", "frame": 1, "x": 0, "y": 0},
                {"id": "a", "kind": "bounce", "frame": 2, "x": 0, "y": 0},
            ]
        },
        {"rallies": [{"id": "r", "start_frame": 5, "end_frame": 2}]},
        {"ball": [{"frame": 1, "visible": True}]},
        {"ball": [{"frame": 1, "x": 1, "y": 1}, {"frame": 1, "visible": False}]},
        {"court": {"center_of_the_universe": {"x": 0, "y": 0, "frame": 0}}},
        {"version": 99},
    ],
)
def test_validation_errors(cache: FrameCache, patch: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        LabelSet.model_validate({**LabelSet.empty(cache.index).model_dump(), **patch})


def test_load_labels_wraps_errors(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(LabelError):
        load_labels(path)


def test_court_geometry() -> None:
    assert len(COURT_KEYPOINTS) == 14
    near_l = COURT_KEYPOINTS["near_singles_left"]
    far_r = COURT_KEYPOINTS["far_singles_right"]
    assert far_r[0] - near_l[0] == pytest.approx(SINGLES_WIDTH)
    assert far_r[1] - near_l[1] == pytest.approx(LENGTH)
    assert in_singles_court(0, 0)
    assert not in_singles_court(SINGLES_WIDTH, 0)


def test_court_point_and_rally_models() -> None:
    assert CourtPoint(x=1, y=2, frame=0).frame == 0
    assert Rally(id="r", start_frame=3, end_frame=3).open is False
