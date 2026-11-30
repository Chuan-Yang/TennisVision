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

## Analysis (M1: court + ball + bounces)

```bash
mise exec -- uv run --project pipeline tv analyze <video> [--swingvision data/labels/<stem>.swingvision.json]
```

Writes `data/analysis/<stem>/`: `court.json` + `court_overlay.jpg` (automatic court calibration), `ball_xy.npy`, `analysis.json` (bounces in court meters, hits), `bounces.png` (bounce map), and `predictions.labels.json` (open with `tv label <video> --labels ...` to correct).

Ball detection defaults to [WASB](https://github.com/nttcom/WASB-SBDT) (MIT, NTT), tennis-trained weights: download the "WASB (Ours) / Tennis" checkpoint from their [MODEL_ZOO](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md) to `data/models/wasb/wasb_tennis_best.pth.tar`. `--detector tracknetv3` uses [TrackNetV3](https://github.com/qaz812345/TrackNetV3) (MIT, badminton-trained; checkpoint at `data/models/tracknetv3/ckpts/TrackNet_best.pt`). Checkpoints load with `weights_only=True`.

Only the first bounce of each shot is reported (the landing spot, as SwingVision plots it).

Reference clip vs SwingVision (WASB): 17/17 of our bounces match theirs; we find 17 of their 42 (near half 11/20, far half 6/22). Most misses are frames where the ball is lost; the low camera squeezes the far half into ~25 px.
