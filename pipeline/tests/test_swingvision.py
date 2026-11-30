from __future__ import annotations

import cv2
import numpy as np
import pytest

from tennisvision.court import COURT_KEYPOINTS
from tennisvision.swingvision import (
    CardHit,
    CardText,
    Dot,
    align_frames,
    bounce_result,
    detect_minimap_court,
    find_new_dots,
    hitter_from_bounce,
    pair_shots,
    parse_card_text,
    segment_cards,
)

BG = (35, 35, 35)
LINE = (190, 190, 190)
GREEN = (90, 180, 60)
ORANGE = (40, 130, 240)


# OCR returns Cyrillic look-alikes for "KM/H"; escapes keep them explicit.
@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["Topspin", "Forehand", "70", "KM/H"], CardText("topspin", "forehand", "forehand", 70)),
        (["Flat", "Feed", "27", "\u041a\u041c/\u041d"], CardText("flat", "feed", None, 27)),
        (["Forehand", "Volley", "32", "K\u041c/H"], CardText(None, "volley", "forehand", 32)),
        (["Topspin", "Backhand", "51", "KM/H"], CardText("topspin", "backhand", "backhand", 51)),
    ],
)
def test_parse_card_text(tokens: list[str], expected: CardText) -> None:
    assert parse_card_text(tokens) == expected


@pytest.mark.parametrize(
    "tokens",
    [
        ["Forehand", "Volleyand", "27", "KM/H"],
        ["Flatchand", "Forehand", "69", "KM/H"],
        ["Forehand", "Volley", "n0", "27"],
        ["Topspin", "Forehand", "KM/H"],
        ["Topspin", "70", "KM/H"],
    ],
)
def test_parse_card_text_strict_rejects_crossfade_junk(tokens: list[str]) -> None:
    assert parse_card_text(tokens) is None


def test_parse_card_text_lenient_recovers_glued_words() -> None:
    text = parse_card_text(["Forehand", "Volleyand", "27", "KM/H"], lenient=True)
    assert text == CardText(None, "volley", "forehand", 27)


def test_segment_cards_splits_on_crossfade_and_merges_blips() -> None:
    n = 80
    present = np.ones(n, bool)
    present[:5] = False
    change = np.full(n, 0.1)
    change[5:10] = 3.0
    change[30:41] = 3.0
    change[55] = 16.0
    segs = segment_cards(present, change)
    assert [s.change_frame for s in segs] == [5, 30]
    assert segs[0].stable_frames == [(10, 29)]
    assert segs[1].stable_frames == [(41, 54), (56, 79)]


def draw_minimap() -> tuple[np.ndarray, float, float, float, float]:
    """Minimap with known pixel<->meter mapping and a half-bright left doubles line."""
    img = np.full((224, 179, 3), BG, np.uint8)
    ax, bx = 1 / 11.05, -89.0 / 11.05
    ay, by = -1 / 6.79, 112.0 / 6.79

    def px(x: float, y: float) -> tuple[int, int]:
        return round((x - bx) / ax), round((y - by) / ay)

    k = COURT_KEYPOINTS
    dim = (110, 110, 110)
    cv2.line(img, px(*k["far_doubles_left"]), px(*k["near_doubles_left"]), dim, 1)
    for a, b in [
        ("far_singles_left", "near_singles_left"),
        ("far_singles_right", "near_singles_right"),
        ("far_doubles_right", "near_doubles_right"),
        ("far_doubles_left", "far_doubles_right"),
        ("near_doubles_left", "near_doubles_right"),
        ("far_service_left", "far_service_right"),
        ("near_service_left", "near_service_right"),
        ("far_service_center", "near_service_center"),
    ]:
        cv2.line(img, px(*k[a]), px(*k[b]), LINE, 1)
    cv2.line(img, px(-6.0, 0), px(6.0, 0), LINE, 1)
    return img, ax, bx, ay, by


def test_detect_minimap_court() -> None:
    img, ax, bx, ay, by = draw_minimap()
    court = detect_minimap_court(img)
    assert court.residual_px < 0.6
    for x, y in [(0.0, 0.0), (4.115, 11.885), (-5.485, -6.4)]:
        px, py = (x - bx) / ax, (y - by) / ay
        cx, cy = court.to_court(px, py)
        assert cx == pytest.approx(x, abs=0.1)
        assert cy == pytest.approx(y, abs=0.2)


def test_detect_minimap_court_rejects_blank() -> None:
    with pytest.raises(ValueError):
        detect_minimap_court(np.full((224, 179, 3), BG, np.uint8))


def test_find_new_dots_filled_and_ring_split_by_line() -> None:
    before = np.full((160, 160, 3), BG, np.uint8)
    cv2.line(before, (0, 100), (159, 100), LINE, 1)
    after = before.copy()
    cv2.circle(after, (50, 60), 9, ORANGE, -1)
    cv2.circle(after, (100, 100), 9, GREEN, 2)
    cv2.line(after, (0, 100), (159, 100), LINE, 2)

    dots = sorted(find_new_dots(before, after, frame=7), key=lambda d: d.px)
    assert len(dots) == 2
    filled, ring = dots
    assert (filled.color, filled.hollow) == ("orange", False)
    assert (filled.px, filled.py) == pytest.approx((50, 60), abs=1.0)
    assert (ring.color, ring.hollow) == ("green", True)
    assert (ring.px, ring.py) == pytest.approx((100, 100), abs=1.5)
    assert ring.frame == 7


def test_find_new_dots_ignores_shrink_animation() -> None:
    before = np.full((80, 80, 3), BG, np.uint8)
    cv2.circle(before, (40, 40), 9, GREEN, -1)
    after = np.full((80, 80, 3), BG, np.uint8)
    cv2.circle(after, (40, 40), 4, GREEN, -1)
    assert find_new_dots(before, after, frame=1) == []


def test_find_new_dots_drawn_over_older_dot_is_filled() -> None:
    before = np.full((80, 80, 3), BG, np.uint8)
    cv2.circle(before, (40, 40), 4, ORANGE, -1)
    after = before.copy()
    cv2.circle(after, (42, 41), 9, ORANGE, -1)
    (dot,) = find_new_dots(before, after, frame=3)
    assert dot.hollow is False
    assert (dot.px, dot.py) == pytest.approx((42, 41), abs=1.0)


def card(frame: int, stroke: str) -> CardHit:
    return CardHit(frame, CardText(None, stroke, None, 50), [stroke])


def bounce(frame: int, color: str) -> tuple[int, Dot, float, float]:
    return (frame, Dot(frame, 0, 0, color, False), 0.0, 5.0)  # type: ignore[arg-type]


def test_pair_shots_prefers_color_match_then_falls_back() -> None:
    cards = [card(10, "backhand"), card(30, "volley"), card(200, "forehand")]
    bounces = [bounce(40, "orange"), bounce(42, "yellow"), bounce(500, "green")]
    pairs = pair_shots(cards, bounces)
    got = [(c.frame if c else None, b[0] if b else None) for c, b in pairs]
    assert got == [(10, 40), (30, 42), (200, None), (None, 500)]


def test_pair_shots_uses_nonmatching_card_when_no_match() -> None:
    pairs = pair_shots([card(10, "forehand")], [bounce(40, "orange")])
    assert [(c.frame if c else None, b[0] if b else None) for c, b in pairs] == [(10, 40)]


@pytest.mark.parametrize(
    ("x", "y", "hollow", "expected"),
    [
        (0.5, 6.0, False, "in"),
        (0.5, 0.2, True, "net"),
        (0.5, -12.7, True, "out"),
        (6.0, 0.1, True, "out"),
    ],
)
def test_bounce_result(x: float, y: float, hollow: bool, expected: str) -> None:
    assert bounce_result(x, y, hollow) == expected


def test_hitter_from_bounce() -> None:
    assert hitter_from_bounce(8.0) == "near"
    assert hitter_from_bounce(-8.0) == "far"
    assert hitter_from_bounce(0.1) is None


def test_align_frames_recovers_trim_offset() -> None:
    rng = np.random.default_rng(0)
    n, h, w = 200, 18, 32
    background = rng.uniform(80, 120, (h, w)).astype(np.float32)
    orig = np.repeat(background[None], n, axis=0)
    for i in range(n):
        y, x = rng.integers(0, h - 3), rng.integers(0, w - 3)
        orig[i, y : y + 3, x : x + 3] = 250
    sv = orig[35:165] + rng.normal(0, 1, (130, h, w)).astype(np.float32)
    mapping, score = align_frames(sv, orig, np.ones((h, w), bool))
    assert (mapping == np.arange(130) + 35).mean() > 0.95
    assert score.min() > 0.8
