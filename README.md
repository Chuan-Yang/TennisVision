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

## Tests

```bash
cd pipeline
mise exec -- uv run pytest
mise exec -- uv run ruff check . && mise exec -- uv run ruff format --check .
```
