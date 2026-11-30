from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from tennisvision.court import COURT_KEYPOINTS
from tennisvision.frames import FrameIndex

SCHEMA_VERSION = 1

EventKind = Literal["hit", "bounce", "net"]
Player = Literal["near", "far"]
Stroke = Literal["forehand", "backhand", "volley", "serve", "overhead", "feed"]


class LabelError(ValueError):
    pass


class Event(BaseModel):
    id: str
    kind: EventKind
    frame: int = Field(ge=0)
    t: float = 0.0
    x: float
    y: float
    player: Player | None = None
    stroke: Stroke | None = None


class BallPoint(BaseModel):
    """Ball position on one frame. `visible=False` marks a frame where the ball is out of view."""

    frame: int = Field(ge=0)
    visible: bool = True
    x: float | None = None
    y: float | None = None

    @model_validator(mode="after")
    def _xy_iff_visible(self) -> BallPoint:
        has_xy = self.x is not None and self.y is not None
        if self.visible != has_xy:
            raise ValueError("visible ball points need x and y; invisible ones must omit them")
        return self


class Rally(BaseModel):
    id: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    open: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> Rally:
        if self.end_frame < self.start_frame:
            raise ValueError("rally end_frame before start_frame")
        return self


class CourtPoint(BaseModel):
    x: float
    y: float
    frame: int = Field(ge=0)


class VideoRef(BaseModel):
    video_id: str
    source: str
    width: int
    height: int
    frame_count: int


class LabelSet(BaseModel):
    version: int = SCHEMA_VERSION
    video: VideoRef
    court: dict[str, CourtPoint] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    ball: list[BallPoint] = Field(default_factory=list)
    rallies: list[Rally] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def _supported_version(cls, v: int) -> int:
        if v != SCHEMA_VERSION:
            raise ValueError(f"unsupported label schema version {v}")
        return v

    @field_validator("court")
    @classmethod
    def _known_keypoints(cls, v: dict[str, CourtPoint]) -> dict[str, CourtPoint]:
        unknown = set(v) - set(COURT_KEYPOINTS)
        if unknown:
            raise ValueError(f"unknown court keypoints: {sorted(unknown)}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> LabelSet:
        n = self.video.frame_count
        frames = (
            [e.frame for e in self.events]
            + [b.frame for b in self.ball]
            + [f for r in self.rallies for f in (r.start_frame, r.end_frame)]
            + [c.frame for c in self.court.values()]
        )
        if any(f >= n for f in frames):
            raise ValueError(f"frame index out of range (video has {n} frames)")
        ids = [e.id for e in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate event ids")
        ball_frames = [b.frame for b in self.ball]
        if len(ball_frames) != len(set(ball_frames)):
            raise ValueError("more than one ball point on a frame")
        return self

    @classmethod
    def empty(cls, index: FrameIndex) -> LabelSet:
        return cls(
            video=VideoRef(
                video_id=index.video_id,
                source=index.source,
                width=index.width,
                height=index.height,
                frame_count=index.frame_count,
            )
        )

    def normalized(self, index: FrameIndex) -> LabelSet:
        """Sort everything by frame and derive event times from the frame index."""
        if self.video.video_id != index.video_id:
            raise LabelError(f"labels are for video {self.video.video_id}, not {index.video_id}")
        if self.video.frame_count != index.frame_count:
            raise LabelError(
                f"labels expect {self.video.frame_count} frames, video has {index.frame_count}"
            )
        events = [
            e.model_copy(update={"t": index.timestamps[e.frame]})
            for e in sorted(self.events, key=lambda e: (e.frame, e.kind))
        ]
        return self.model_copy(
            update={
                "events": events,
                "ball": sorted(self.ball, key=lambda b: b.frame),
                "rallies": sorted(self.rallies, key=lambda r: r.start_frame),
            }
        )


def load_labels(path: Path) -> LabelSet:
    try:
        return LabelSet.model_validate_json(path.read_text())
    except ValueError as exc:
        raise LabelError(f"{path}: {exc}") from exc


def save_labels(labels: LabelSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(labels.model_dump_json(indent=2, exclude_none=True))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
