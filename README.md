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

## Pipeline CLI

```bash
mise exec -- uv run --project pipeline tv probe <video>     # metadata
mise exec -- uv run --project pipeline tv extract <video>   # decode frames to data/cache
mise exec -- uv run --project pipeline tv label <video>     # browser labeling tool
mise exec -- uv run --project pipeline tv eval <truth> <pred>
mise exec -- uv run --project pipeline tv swingvision <swingvision.mp4> <original.mp4>  # macOS, needs --extra swingvision
```

Videos, frame caches, and labels live in `data/` (gitignored). Override with `TV_DATA_DIR`.

## Analysis (court, ball, bounces, hits, rallies)

```bash
mise exec -- uv run --project pipeline tv analyze <video> [--swingvision data/labels/<stem>.swingvision.json]
```

Writes `data/analysis/<stem>/`: `court.json` + `court_overlay.jpg` (automatic court calibration), `ball_xy.npy`, `analysis.json` (bounces in court meters, hits), `bounces.png` (bounce map), and `predictions.labels.json` (open with `tv label <video> --labels ...` to correct).

Rallies (`rallies.py`): hits and bounces grouped into rallies, split by silences longer than 3.3 s. Rally length (`shots`) uses the session's shot tempo so missed detections do not shorten it. On the reference session: 6 rallies, matching SwingVision's 6.

```bash
mise exec -- uv run --project pipeline tv export <video>   # after tv analyze
```

Writes `rallies.mp4` (dead time cut: rallies only, with sound) and `highlights.mp4` (the 3 longest rallies) next to the analysis. The reference session goes from 107.5 s to 76.4 s.

Ball detection defaults to [WASB](https://github.com/nttcom/WASB-SBDT) (MIT, NTT), tennis-trained weights: download the "WASB (Ours) / Tennis" checkpoint from their [MODEL_ZOO](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md) to `data/models/wasb/wasb_tennis_best.pth.tar`. `--detector tracknetv3` uses [TrackNetV3](https://github.com/qaz812345/TrackNetV3) (MIT, badminton-trained; checkpoint at `data/models/tracknetv3/ckpts/TrackNet_best.pt`). Checkpoints load with `weights_only=True`.

Only the first bounce of each shot is reported (the landing spot, as SwingVision plots it).

Hits come from the audio track when the video has one (`audio.py`): sharp, loud, low-pitched onsets ("pock"), with the audio/video delay estimated automatically. Audio hits also relabel ambiguous video kinks and trigger a second, more sensitive bounce search between consecutive hits. On the reference session: 30/42 hits found at 86% precision (video alone: 13/42).

Reference clip vs SwingVision (WASB): all 22 of our bounces match one of theirs; we find 22 of their 36 ground bounces (near half 13/19, far half 9/17; their 6 net balls excluded). Bounces hidden in short detection gaps are recovered by extrapolating both sides of the gap. Median distance to SwingVision's spot is 1.2 m on the near half and 3.2 m on the far half (low camera: the far half spans ~25 px). Frame checks suggest part of the near-half offset is SwingVision's: our point sits on the ball at contact.
