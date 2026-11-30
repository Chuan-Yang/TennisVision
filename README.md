# TennisVision

Single-camera tennis video analysis web app: shot speed, bounce map, rally length, highlights, and session analysis.

- Plan: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Labeling: [docs/LABELING.md](docs/LABELING.md)

## Setup

Requires [mise](https://mise.jdx.dev) (pins Python 3.12 and uv).

```bash
mise install
cd pipeline && mise exec -- uv sync
```

## Web app

Invite-only site on Vercel, with Supabase for sign-in and the database, Cloudflare R2 for videos, and analysis on a Mac worker that pulls jobs. Setup, environment variables and local development: [docs/DEPLOY.md](docs/DEPLOY.md).

```bash
mise exec -- npm run dev --prefix apps/web                                                  # web on :3000
mise exec -- uv run --project services/worker tv-worker --env-file services/worker/.env.local-dev   # Mac worker
```

The session page plays the video with live overlays (bounce map, shot speed, rally counter). It also shows per-player stats, a bounce map, a rally list to jump around, and downloads for the highlight reel and the dead-time-cut video. The worker needs the ball detector weights (see below).

`services/api` is the earlier single-machine version (FastAPI + SQLite + Cloudflare quick tunnel). The hosted setup above replaces it.

## Pipeline CLI

```bash
mise exec -- uv run --project pipeline tv probe <video>     # metadata
mise exec -- uv run --project pipeline tv extract <video>   # decode frames to data/cache
mise exec -- uv run --project pipeline tv label <video>     # browser labeling tool
mise exec -- uv run --project pipeline tv eval <truth> <pred>
mise exec -- uv run --project pipeline tv swingvision <swingvision.mp4> <original.mp4>  # macOS, needs --extra swingvision
```

Videos, frame caches, and labels live in `data/` (gitignored). Override with `TV_DATA_DIR`.

## Analysis (court, ball, bounces, hits, rallies, speed)

```bash
mise exec -- uv run --project pipeline tv analyze <video> [--swingvision data/labels/<stem>.swingvision.json]
```

Writes `data/analysis/<stem>/`: `court.json` + `court_overlay.jpg` (automatic court calibration), `ball_xy.npy`, `analysis.json` (bounces in court meters, hits), `bounces.png` (bounce map), and `predictions.labels.json` (open with `tv label <video> --labels ...` to correct).

Ball speed (`camera.py`, `speed.py`): the court calibration also yields the full camera (focal length, height, position), so pixels become 3D rays. Each hit is paired with its first bounce; the hit point is where the ball's ray meets the hitter's baseline; speed off the racket = drag-corrected distance over flight time (drag 0.010 /m). On the reference session: median 4% from SwingVision's speeds (29 shots, both hitters), for shots with a detected hit and bounce. Feeds hit from near the net read high (the hitter is assumed at the baseline).

Bounce positions come from the camera ray at the ball's effective center height (0.15 m) rather than the ground plane: from a low camera this matters by meters on the far half. Median distance to SwingVision's bounce spots: ~1.0 m.

Rallies (`rallies.py`): hits and bounces grouped into rallies, split by silences longer than 3.3 s. Rally length (`shots`) uses the session's shot tempo so missed detections do not shorten it. On the reference session: 6 rallies, matching SwingVision's 6.

```bash
mise exec -- uv run --project pipeline tv export <video>   # after tv analyze
```

Writes `rallies.mp4` (dead time cut: rallies only, with sound) and `highlights.mp4` (the 3 longest rallies) next to the analysis. The reference session goes from 107.5 s to 76.4 s.

Ball detection defaults to [WASB](https://github.com/nttcom/WASB-SBDT) (MIT, NTT), tennis-trained weights: download the "WASB (Ours) / Tennis" checkpoint from their [MODEL_ZOO](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md) to `data/models/wasb/wasb_tennis_best.pth.tar`. `--detector tracknetv3` uses [TrackNetV3](https://github.com/qaz812345/TrackNetV3) (MIT, badminton-trained; checkpoint at `data/models/tracknetv3/ckpts/TrackNet_best.pt`). Checkpoints load with `weights_only=True`.

Only the first bounce of each shot is reported (the landing spot, as SwingVision plots it). Net balls are recorded on the net line: a landing that implies an impossible speed while its ray crosses the net below the tape, a short ball on the hitter's own side, or a rally-ending hit with no landing. In the web viewer, ball marks are colored by shot speed: white under 30 km/h, green 30–70, orange over 70, gray when no speed is known.

Hits come from the audio track when the video has one (`audio.py`): sharp, loud, low-pitched onsets ("pock"), with the audio/video delay estimated automatically. Audio hits also relabel ambiguous video kinks and trigger a second, more sensitive bounce search between consecutive hits. On the reference session: 30/42 hits found at 86% precision (video alone: 13/42).

Reference clip vs SwingVision (WASB): 22 of their 36 ground bounces found and every bounce we report matches one of theirs (near half 13/19, far half 9/17; net balls excluded). Bounces hidden in short detection gaps are recovered by extrapolating both sides of the gap.
