# Labeling guide

Ground-truth labels are how we measure every pipeline stage. Labels live in `data/labels/` (gitignored, never committed).

## Start with SwingVision reference labels (no clicking)

If you have SwingVision's exported video of the same session, extract its shot data first:

```bash
cd pipeline && mise exec -- uv sync --extra swingvision   # macOS Vision OCR, once
cd .. && mise exec -- uv run --project pipeline tv swingvision data/reference/SwingVision.mp4 data/reference/Original.mp4
```

Writes `data/labels/Original.swingvision.json`: per shot, the hitter (near/far, from which half the ball lands in), stroke, spin, speed (km/h), hit time, and bounce time + court position in meters + in/out/net. Times are on the **original** video's timeline (SwingVision's export is trimmed; the extractor aligns them).

How it works: OCR reads the shot card when it changes (≈ hit time, within a few frames); the minimap dot that pops in marks the bounce (≈ bounce time); dot pixel → meters via the minimap's court lines. `ocr_uncertain: true` marks a card read from a crossfade frame.

These are SwingVision's estimates, not ground truth. Use them as a comparison baseline, and hand-label (below) only to spot-check or where they disagree with our pipeline.

## Run

```bash
cd ~/dev/TennisVision
mise exec -- uv run --project pipeline tv label data/reference/Original.mp4
```

First run decodes the whole video into `data/cache/` (~3 s, ~430 MB for 107 s of 720p). Opens http://127.0.0.1:8765. Every change autosaves to `data/labels/<video>.labels.json`.

## What to label

| Mode (key) | Click on | Notes |
|---|---|---|
| Court `C` | 14 court line intersections | Once per video (camera static). `Tab` skips points hidden off-frame. |
| Bounce `B` | ball where it touches the ground | Use the frame of contact, or the lowest point if between frames. |
| Hit `H` | ball at racket contact | Set player `1` near / `2` far and stroke `F D V S O E` first, or press after placing to edit the selected hit. |
| Net `N` | ball where it hits the net | |
| Ball track `T` | ball center, every frame | Auto-advances. `X` = ball not visible on this frame. Label a few full rallies, not the whole video. |
| Rally `[` `]` | — | Start: frame of first hit/feed. End: ball dead (out, net, second bounce, or player stops). |

Other keys: `←` `→` step (`Shift` = 10), `Space` play, `,` `.` jump between events, `Del` delete selected, `Z` undo, `?` help. The loupe (top-left) magnifies 4× around the cursor for precise clicks on the far side.

## Priorities for the reference clip

1. Court keypoints (needed for M1 homography).
2. All bounces and hits (M1/M2 event detection).
3. Rally boundaries (M3).
4. Ball track for ~5 rallies (M1 ball detector evaluation / fine-tuning).

## Evaluate predictions

```bash
mise exec -- uv run --project pipeline tv eval data/labels/Original.labels.json predictions.json
```

Reports precision / recall / F1 per event type, ball detection within N px, and rally boundary accuracy.
