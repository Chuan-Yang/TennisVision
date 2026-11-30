"""Score predicted labels against hand-labeled ground truth."""

from __future__ import annotations

import math
from dataclasses import dataclass

from tennisvision.labels import Event, LabelSet


@dataclass(frozen=True)
class DetectionMetrics:
    name: str
    tp: int
    fp: int
    fn: int
    mean_frame_error: float | None = None
    mean_px_error: float | None = None

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_frame_error": self.mean_frame_error,
            "mean_px_error": self.mean_px_error,
        }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _greedy_match(truth: list[int], pred: list[int], tolerance: int) -> list[tuple[int, int]]:
    """One-to-one match of frame numbers, closest pairs first, within tolerance."""
    pairs = sorted(
        (abs(t - p), ti, pi)
        for ti, t in enumerate(truth)
        for pi, p in enumerate(pred)
        if abs(t - p) <= tolerance
    )
    used_t: set[int] = set()
    used_p: set[int] = set()
    matches = []
    for _, ti, pi in pairs:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matches.append((ti, pi))
    return matches


def evaluate_events(
    truth: LabelSet, pred: LabelSet, frame_tolerance: int = 2
) -> list[DetectionMetrics]:
    results = []
    for kind in ("hit", "bounce", "net"):
        t_events: list[Event] = [e for e in truth.events if e.kind == kind]
        p_events: list[Event] = [e for e in pred.events if e.kind == kind]
        matches = _greedy_match(
            [e.frame for e in t_events], [e.frame for e in p_events], frame_tolerance
        )
        frame_errs = [abs(t_events[ti].frame - p_events[pi].frame) for ti, pi in matches]
        px_errs = [
            math.dist((t_events[ti].x, t_events[ti].y), (p_events[pi].x, p_events[pi].y))
            for ti, pi in matches
        ]
        results.append(
            DetectionMetrics(
                name=kind,
                tp=len(matches),
                fp=len(p_events) - len(matches),
                fn=len(t_events) - len(matches),
                mean_frame_error=_mean(frame_errs),
                mean_px_error=_mean(px_errs),
            )
        )
    return results


def evaluate_ball(truth: LabelSet, pred: LabelSet, px_tolerance: float = 5.0) -> DetectionMetrics:
    """Per-frame ball detection, scored only on frames labeled in the ground truth."""
    pred_by_frame = {b.frame: b for b in pred.ball if b.visible}
    tp = fp = fn = 0
    errors = []
    for t in truth.ball:
        p = pred_by_frame.get(t.frame)
        if t.visible:
            assert t.x is not None and t.y is not None
            if p is None:
                fn += 1
                continue
            assert p.x is not None and p.y is not None
            err = math.dist((t.x, t.y), (p.x, p.y))
            if err <= px_tolerance:
                tp += 1
                errors.append(err)
            else:
                fp += 1
                fn += 1
        elif p is not None:
            fp += 1
    return DetectionMetrics(name="ball", tp=tp, fp=fp, fn=fn, mean_px_error=_mean(errors))


def evaluate_rallies(
    truth: LabelSet, pred: LabelSet, frame_tolerance: int = 15
) -> list[DetectionMetrics]:
    results = []
    for name, attr in (("rally_start", "start_frame"), ("rally_end", "end_frame")):
        t_frames = [getattr(r, attr) for r in truth.rallies if not r.open]
        p_frames = [getattr(r, attr) for r in pred.rallies if not r.open]
        matches = _greedy_match(t_frames, p_frames, frame_tolerance)
        results.append(
            DetectionMetrics(
                name=name,
                tp=len(matches),
                fp=len(p_frames) - len(matches),
                fn=len(t_frames) - len(matches),
                mean_frame_error=_mean([abs(t_frames[ti] - p_frames[pi]) for ti, pi in matches]),
            )
        )
    return results
