"""Extract pseudo-labels from a SwingVision-rendered video.

SwingVision burns two overlays into its exported video: a shot card (spin, stroke, speed)
that changes at each hit, and a court minimap where a dot appears at each bounce.
Reading them back gives per-shot speed, stroke, and bounce location in court meters,
which we use as a reference for our own pipeline. They are SwingVision's estimates, not truth.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import cv2
import numpy as np

from tennisvision.court import COURT_KEYPOINTS, SERVICE_LINE_FROM_NET, in_singles_court
from tennisvision.frames import FrameCache

logger = logging.getLogger(__name__)

REF_W, REF_H = 1280, 720
MINIMAP_BOX = (1090, 11, 1269, 235)
CARD_BOX = (1090, 247, 1269, 310)
ALIGN_EXCLUDE = ((1080, 0, 1280, 320), (940, 380, 1280, 720))

DotColor = Literal["green", "orange", "yellow", "white"]
DOT_STROKE: dict[str, str] = {
    "green": "forehand",
    "orange": "backhand",
    "yellow": "volley",
    "white": "feed",
}
SPINS = {"topspin", "flat", "slice"}
STROKES = {"forehand", "backhand", "volley", "serve", "overhead", "smash", "feed"}

OcrFn = Callable[[np.ndarray], list[str]]


def _scaled_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    sx, sy = w / REF_W, h / REF_H
    x0, y0, x1, y1 = box
    return round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)


def _imread(path: object, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(path)
    return np.asarray(img)


def _crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = _scaled_box(box, img.shape[1], img.shape[0])
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------- minimap court


@dataclass(frozen=True)
class MinimapCourt:
    """Linear pixel -> court-meter mapping for the minimap (axes scale independently)."""

    ax: float
    bx: float
    ay: float
    by: float
    residual_px: float

    def to_court(self, px: float, py: float) -> tuple[float, float]:
        return self.ax * px + self.bx, self.ay * py + self.by


def _line_peaks(profile: np.ndarray, rel_threshold: float) -> list[float]:
    """Centroids of runs where a projection profile exceeds a fraction of its max."""
    if profile.max() <= 0:
        return []
    above = profile >= rel_threshold * profile.max()
    peaks = []
    i = 0
    while i < len(profile):
        if above[i]:
            j = i
            while j + 1 < len(profile) and above[j + 1]:
                j += 1
            idx = np.arange(i, j + 1)
            peaks.append(float((idx * profile[idx]).sum() / profile[idx].sum()))
            i = j + 1
        else:
            i += 1
    return peaks


def detect_minimap_court(minimap_bgr: np.ndarray) -> MinimapCourt:
    """Fit the court-line grid of an empty (dot-free) minimap."""
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    value = hsv[..., 2].astype(np.float32)
    # 1-px lines can straddle two pixel columns at half brightness, so weight by
    # brightness above background and smooth the projections over 3 pixels.
    lines = np.clip(value - np.median(value), 0, None) * (hsv[..., 1] < 60)
    box = np.ones(3, np.float32)
    col_profile = np.convolve(lines.sum(0), box, mode="same")
    row_profile = np.convolve(lines.sum(1), box, mode="same")
    # Vertical: 4 sidelines + center service line (rendered at uneven brightness).
    # Horizontal: 2 baselines, 2 service lines, net.
    cols = _line_peaks(col_profile, 0.3)
    if len(cols) == 5:
        cols.pop(2)
    rows = _line_peaks(row_profile, 0.3)
    if len(cols) != 4 or len(rows) != 5:
        raise ValueError(f"minimap lines not found (cols={len(cols)}, rows={len(rows)})")

    xs_m = [COURT_KEYPOINTS[k][0] for k in ("near_doubles_left", "near_singles_left")]
    xs_m += [COURT_KEYPOINTS[k][0] for k in ("near_singles_right", "near_doubles_right")]
    half = COURT_KEYPOINTS["far_doubles_left"][1]
    ys_m = [half, SERVICE_LINE_FROM_NET, 0.0, -SERVICE_LINE_FROM_NET, -half]

    ax, bx = np.polyfit(cols, xs_m, 1)
    ay, by = np.polyfit(rows, ys_m, 1)
    res_x = np.abs((np.array(xs_m) - bx) / ax - cols).max()
    res_y = np.abs((np.array(ys_m) - by) / ay - rows).max()
    return MinimapCourt(float(ax), float(bx), float(ay), float(by), float(max(res_x, res_y)))


# ---------------------------------------------------------------- shot cards


@dataclass(frozen=True)
class CardText:
    spin: str | None
    stroke: str
    side: str | None
    speed_kmh: int


def _normalize_word(w: str, lenient: bool) -> str | None:
    if re.fullmatch(r"\d{1,3}", w) or w in SPINS or w in STROKES:
        return w
    if re.fullmatch(r"[kк][mм]/[hн]", w):
        return "km/h"
    if lenient:
        # Crossfade leftovers glue two words, e.g. "volleyand"; keep the leading known word.
        for vocab in sorted(SPINS | STROKES, key=len, reverse=True):
            if w.startswith(vocab):
                return vocab
        return ""
    return None


def parse_card_text(tokens: Sequence[str], *, lenient: bool = False) -> CardText | None:
    """Parse OCR lines like ["Topspin", "Forehand", "70", "KM/H"] or ["Forehand", "Volley", "32"].

    Strict mode rejects any unknown word (likely a mid-crossfade frame). Lenient mode
    drops unknown words and keeps known prefixes.
    """
    words: list[str] = []
    for token in tokens:
        for raw in token.lower().split():
            norm = _normalize_word(raw, lenient)
            if norm is None:
                return None
            if norm:
                words.append(norm)
    speeds = [int(w) for w in words if w.isdigit()]
    strokes = [w for w in words if w in STROKES]
    if len(speeds) != 1 or not strokes:
        return None
    spin = next((w for w in words if w in SPINS), None)
    if "volley" in strokes:
        side = next((w for w in strokes if w in ("forehand", "backhand")), None)
        return CardText(spin=spin, stroke="volley", side=side, speed_kmh=speeds[0])
    stroke = strokes[-1]
    side = stroke if stroke in ("forehand", "backhand") else None
    return CardText(spin=spin, stroke=stroke, side=side, speed_kmh=speeds[0])


@dataclass(frozen=True)
class CardSegment:
    change_frame: int
    stable_frames: list[tuple[int, int]]


def segment_cards(
    present: np.ndarray,
    change: np.ndarray,
    *,
    change_threshold: float = 1.0,
    min_run: int = 3,
    merge_gap: int = 3,
) -> list[CardSegment]:
    """Group stable card frames into one segment per displayed card.

    A new card crossfades in over ~10 frames; 1-2 frame blips while a card is
    displayed belong to the same card and get merged. `change_frame` is the first
    frame of the crossfade, which is when SwingVision registered the hit.
    """
    stable = present & (change < change_threshold)
    runs: list[tuple[int, int]] = []
    i, n = 0, len(stable)
    while i < n:
        if not stable[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and stable[j + 1]:
            j += 1
        if j - i + 1 >= min_run:
            runs.append((i, j))
        i = j + 1

    segments: list[CardSegment] = []
    for a, b in runs:
        if segments and a - segments[-1].stable_frames[-1][1] - 1 <= merge_gap:
            segments[-1].stable_frames.append((a, b))
            continue
        k = a - 1
        while k >= 0 and present[k] and not stable[k]:
            k -= 1
        segments.append(CardSegment(change_frame=k + 1, stable_frames=[(a, b)]))
    return segments


# ---------------------------------------------------------------- minimap dots


@dataclass(frozen=True)
class Dot:
    frame: int
    px: float
    py: float
    color: DotColor
    hollow: bool


def classify_color(bgr: np.ndarray) -> DotColor:
    b, g, r = (float(c) for c in bgr)
    pixel = np.asarray(bgr, dtype=np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    if hsv[1] < 70 and hsv[2] > 150:
        return "white"
    hue = float(hsv[0])
    if 35 <= hue <= 90:
        return "green"
    if 22 <= hue < 35:
        return "yellow"
    if r > g and r > b:
        return "orange"
    return "green"


def _dot_colored(img: np.ndarray) -> np.ndarray:
    """Pixels that look like a dot (saturated, or bright white), not panel or court lines."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Hollow rings are drawn dimmer (V ~ 90-130) than filled dots.
    saturated = (hsv[..., 1] > 60) & (hsv[..., 2] > 70)
    white = (hsv[..., 1] < 50) & (hsv[..., 2] > 200)
    return saturated | white


def find_new_dots(
    before: np.ndarray, after: np.ndarray, frame: int, *, merge_distance_px: float = 20.0
) -> list[Dot]:
    """Dots painted between two minimap frames.

    SwingVision pops a new dot in at ~2x size and shrinks it a few frames later; the
    shrink only un-paints pixels, so only newly dot-colored pixels count. The enlarged
    disc keeps the final center. Court lines crossing a ring split it into arcs, so
    nearby same-colored pieces are merged; a ring is hollow when its center is unpainted.
    """
    diff = np.abs(after.astype(np.int16) - before.astype(np.int16)).max(2)
    painted = ((diff > 50) & _dot_colored(after) & ~_dot_colored(before)).astype(np.uint8)
    n, labels, _, centroids = cv2.connectedComponentsWithStats(painted, connectivity=8)

    groups: list[tuple[DotColor, np.ndarray, np.ndarray]] = []
    for k in range(1, n):
        comp = labels == k
        color = classify_color(np.median(after[comp], axis=0))
        for gi, (g_color, g_mask, g_center) in enumerate(groups):
            if g_color == color and np.hypot(*(centroids[k] - g_center)) < merge_distance_px:
                merged = g_mask | comp
                ys, xs = np.nonzero(merged)
                groups[gi] = (color, merged, np.array([xs.mean(), ys.mean()]))
                break
        else:
            groups.append((color, comp, centroids[k]))

    dots = []
    for color, mask, _ in groups:
        if mask.sum() < 6:
            continue
        ys, xs = np.nonzero(mask)
        (cx, cy), radius = cv2.minEnclosingCircle(np.column_stack([xs, ys]).astype(np.float32))
        # Judge the center on the rendered image, not the mask: a new dot drawn over an
        # older one has an unchanged (so unmasked) center that is still filled.
        dot_bgr = np.median(after[mask], axis=0)
        yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
        core = np.hypot(xx - cx, yy - cy) <= max(1.0, 0.4 * radius)
        core_filled = np.abs(after[core].astype(np.float32) - dot_bgr).max(axis=1) < 60
        hollow = bool(core_filled.mean() < 0.5)
        dots.append(Dot(frame=frame, px=float(cx), py=float(cy), color=color, hollow=hollow))
    return dots


def detect_dot_events(minimaps: np.ndarray, *, min_pixels: int = 4) -> list[int]:
    diff = np.abs(np.diff(minimaps.astype(np.int16), axis=0)).max(3)
    counts = (diff > 60).sum((1, 2))
    frames = np.where(counts >= min_pixels)[0] + 1
    events: list[int] = []
    for f in frames.tolist():
        if not events or f - events[-1] > 3:
            events.append(f)
    return events


# ---------------------------------------------------------------- alignment


def _thumb(img_gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img_gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def _foreground(thumbs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bg = np.median(thumbs[:: max(1, len(thumbs) // 300)], axis=0)
    r = (thumbs - bg)[:, mask]
    r -= r.mean(axis=1, keepdims=True)
    return r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-6)


def align_frames(
    sv_thumbs: np.ndarray, orig_thumbs: np.ndarray, mask: np.ndarray, *, smooth: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    """Map each SwingVision frame to its source frame in the original video.

    Matches moving foreground (players) against a per-video median background, so the
    static court does not dominate. Returns (orig_index per sv frame, match score).
    """
    a = _foreground(sv_thumbs, mask)
    b = _foreground(orig_thumbs, mask)
    sim = a @ b.T
    best = sim.argmax(axis=1)
    score = sim.max(axis=1)
    offset = best - np.arange(len(best))
    half = smooth // 2
    padded = np.pad(offset, half, mode="edge")
    smoothed = np.array([np.median(padded[i : i + smooth]) for i in range(len(offset))])
    mapped = np.clip(np.arange(len(best)) + smoothed.astype(int), 0, len(orig_thumbs) - 1)
    return np.maximum.accumulate(mapped), score


# ---------------------------------------------------------------- full extraction


@dataclass
class Bounce:
    sv_frame: int
    orig_frame: int
    t: float
    court_x: float
    court_y: float
    color: str
    result: Literal["in", "out", "net"]


@dataclass
class SVShot:
    stroke: str
    player: Literal["near", "far"] | None = None
    side: str | None = None
    spin: str | None = None
    speed_kmh: int | None = None
    hit_sv_frame: int | None = None
    hit_orig_frame: int | None = None
    hit_t: float | None = None
    bounce: Bounce | None = None
    card_text: list[str] = field(default_factory=list)
    ocr_uncertain: bool = False


@dataclass
class SVExtraction:
    swingvision_video_id: str
    original_video_id: str
    offset_s_median: float
    alignment_score_min: float
    minimap_residual_px: float
    shots: list[SVShot]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def hitter_from_bounce(court_y: float) -> Literal["near", "far"] | None:
    """Camera-side (near) player's shots land on the far half (+y), and vice versa."""
    if court_y > 0.5:
        return "near"
    if court_y < -0.5:
        return "far"
    return None


def bounce_result(court_x: float, court_y: float, hollow: bool) -> Literal["in", "out", "net"]:
    if not hollow:
        return "in"
    if abs(court_y) < 1.0 and in_singles_court(court_x, 0.0):
        return "net"
    return "out"


@dataclass(frozen=True)
class CardHit:
    frame: int
    text: CardText
    tokens: list[str]
    uncertain: bool = False


DotHit = tuple[int, Dot, float, float]


def pair_shots(
    cards: list[CardHit], bounces: list[DotHit], *, max_gap: int = 90
) -> list[tuple[CardHit | None, DotHit | None]]:
    """Pair each bounce with the most recent unpaired card shown before it.

    Prefers a card whose stroke matches the dot color. Leftover cards (no bounce seen)
    and leftover dots (no card) are kept as half-filled shots.
    """
    card_for: dict[int, int] = {}

    def assign(require_color_match: bool) -> None:
        for bi, (bframe, dot, _, _) in enumerate(bounces):
            if bi in card_for:
                continue
            candidates = [
                ci
                for ci, card in enumerate(cards)
                if ci not in card_for.values()
                and 0 <= bframe - card.frame <= max_gap
                and (not require_color_match or card.text.stroke == DOT_STROKE[dot.color])
            ]
            if candidates:
                card_for[bi] = candidates[-1]

    assign(require_color_match=True)
    assign(require_color_match=False)
    pairs: list[tuple[CardHit | None, DotHit | None]] = [
        (cards[card_for[bi]] if bi in card_for else None, bounce)
        for bi, bounce in enumerate(bounces)
    ]
    used = set(card_for.values())
    pairs += [(card, None) for ci, card in enumerate(cards) if ci not in used]

    def start(pair: tuple[CardHit | None, DotHit | None]) -> int:
        card, bounce = pair
        return card.frame if card is not None else bounce[0]  # type: ignore[index]

    return sorted(pairs, key=start)


def _read_card(frame: int, readings: list[list[str]]) -> CardHit | None:
    """Pick the first cleanly parsed OCR reading; fall back to a lenient parse."""
    for tokens in readings:
        if (text := parse_card_text(tokens)) is not None:
            return CardHit(frame, text, tokens)
    for tokens in readings:
        if (text := parse_card_text(tokens, lenient=True)) is not None:
            return CardHit(frame, text, tokens, uncertain=True)
    return None


def extract(
    sv: FrameCache,
    orig: FrameCache,
    ocr: OcrFn,
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> SVExtraction:
    sv_n, orig_n = sv.index.frame_count, orig.index.frame_count
    w, h = sv.index.width, sv.index.height
    thumb_size = (96, 54)
    mask = np.ones((h, w), bool)
    for box in ALIGN_EXCLUDE:
        x0, y0, x1, y1 = _scaled_box(box, w, h)
        mask[y0:y1, x0:x1] = False
    thumb_mask = cv2.resize(mask.astype(np.uint8), thumb_size, interpolation=cv2.INTER_AREA) > 0

    progress("reading SwingVision frames")
    sv_thumbs = np.empty((sv_n, thumb_size[1], thumb_size[0]), np.float32)
    card_dark = np.zeros(sv_n)
    card_sig = np.empty((sv_n, 21, 60), np.float32)
    minimaps = []
    for i in range(sv_n):
        img = _imread(sv.frame_path(i))
        sv_thumbs[i] = _thumb(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), thumb_size)
        card_v = cv2.cvtColor(_crop(img, CARD_BOX), cv2.COLOR_BGR2HSV)[..., 2]
        card_dark[i] = (card_v < 70).mean()
        card_sig[i] = cv2.resize(card_v, (60, 21), interpolation=cv2.INTER_AREA)
        minimaps.append(_crop(img, MINIMAP_BOX))
    minimaps_arr = np.stack(minimaps)

    progress("reading original frames")
    orig_thumbs = np.empty((orig_n, thumb_size[1], thumb_size[0]), np.float32)
    for i in range(orig_n):
        gray = _imread(orig.frame_path(i), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        orig_thumbs[i] = _thumb(gray, thumb_size)

    progress("aligning timelines")
    mapping, score = align_frames(sv_thumbs, orig_thumbs, thumb_mask)
    sv_ts = np.array(sv.index.timestamps)
    orig_ts = np.array(orig.index.timestamps)
    offsets = orig_ts[mapping] - sv_ts

    progress("reading minimap court")
    court = detect_minimap_court(minimaps_arr[0])

    progress("reading shot cards")
    change = np.r_[0.0, np.abs(np.diff(card_sig, axis=0)).mean((1, 2))]
    cards: list[CardHit] = []
    for seg in segment_cards(card_dark > 0.8, change):
        readings = []
        for a, b in reversed(seg.stable_frames):
            img = _imread(sv.frame_path((a + b) // 2))
            crop = cv2.resize(_crop(img, CARD_BOX), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            readings.append(ocr(crop))
        card = _read_card(seg.change_frame, readings)
        if card is None:
            logger.warning("unreadable shot card", extra={"sv_frame": seg.change_frame})
            continue
        cards.append(card)

    progress("reading minimap dots")
    events = detect_dot_events(minimaps_arr)
    bounces: list[DotHit] = []
    for k, f in enumerate(events):
        nxt = events[k + 1] if k + 1 < len(events) else sv_n
        after_f = min(f + 1, nxt - 1, sv_n - 1)
        for dot in find_new_dots(minimaps_arr[f - 1], minimaps_arr[after_f], f):
            cx, cy = court.to_court(dot.px, dot.py)
            bounces.append((f, dot, cx, cy))

    shots: list[SVShot] = []
    for card, bounce in pair_shots(cards, bounces):
        if card is not None:
            shot = SVShot(
                stroke=card.text.stroke,
                side=card.text.side,
                spin=card.text.spin,
                speed_kmh=card.text.speed_kmh,
                hit_sv_frame=card.frame,
                hit_orig_frame=int(mapping[card.frame]),
                hit_t=round(float(orig_ts[mapping[card.frame]]), 3),
                card_text=list(card.tokens),
                ocr_uncertain=card.uncertain,
            )
        else:
            assert bounce is not None
            shot = SVShot(stroke=DOT_STROKE[bounce[1].color])
        if bounce is not None:
            bframe, dot, cx, cy = bounce
            of = int(mapping[bframe])
            shot.bounce = Bounce(
                sv_frame=bframe,
                orig_frame=of,
                t=round(float(orig_ts[of]), 3),
                court_x=round(cx, 3),
                court_y=round(cy, 3),
                color=dot.color,
                result=bounce_result(cx, cy, dot.hollow),
            )
            shot.player = hitter_from_bounce(cy)
        shots.append(shot)

    return SVExtraction(
        swingvision_video_id=sv.index.video_id,
        original_video_id=orig.index.video_id,
        offset_s_median=round(float(np.median(offsets)), 3),
        alignment_score_min=round(float(score.min()), 3),
        minimap_residual_px=round(court.residual_px, 2),
        shots=shots,
    )
