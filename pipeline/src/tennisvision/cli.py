from __future__ import annotations

import json
import logging
import os
import webbrowser
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from tennisvision.evaluate import evaluate_ball, evaluate_events, evaluate_rallies
from tennisvision.frames import FrameCache, extract_frames
from tennisvision.labels import LabelError, load_labels
from tennisvision.video import probe

app = typer.Typer(no_args_is_help=True, add_completion=False, help="TennisVision pipeline tools")

VideoArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Video file")]


def data_dir() -> Path:
    return Path(os.environ.get("TV_DATA_DIR", "data"))


def default_labels_path(video: Path) -> Path:
    return data_dir() / "labels" / f"{video.stem}.labels.json"


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


@app.command("probe")
def probe_cmd(video: VideoArg) -> None:
    """Print basic video metadata."""
    info = probe(video)
    typer.echo(
        json.dumps(
            {
                "path": str(info.path),
                "width": info.width,
                "height": info.height,
                "codec": info.codec,
                "duration_s": round(info.duration_s, 3),
                "avg_fps": round(info.avg_fps, 3),
                "frame_count_estimate": info.frame_count_estimate,
            },
            indent=2,
        )
    )


@app.command()
def extract(
    video: VideoArg,
    force: Annotated[bool, typer.Option(help="Re-extract even if cached")] = False,
) -> None:
    """Decode all frames to the JPEG cache under $TV_DATA_DIR/cache."""
    cache = extract_frames(video, data_dir() / "cache", force=force)
    typer.echo(f"{cache.index.frame_count} frames, {cache.index.fps:.2f} fps -> {cache.directory}")


@app.command()
def label(
    video: VideoArg,
    labels: Annotated[Path | None, typer.Option(help="Labels JSON path")] = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Open the browser labeling tool for a video."""
    import uvicorn

    from tennisvision.labeler.app import create_app

    labels_path = labels or default_labels_path(video)
    typer.echo("Preparing frames (first run decodes the whole video)...")
    cache = extract_frames(video, data_dir() / "cache")
    try:
        api = create_app(cache, labels_path)
    except LabelError as exc:
        raise typer.BadParameter(str(exc), param_hint="--labels") from None
    url = f"http://{host}:{port}/"
    typer.echo(f"Labeling {video.name} -> {labels_path}\nOpen {url}")
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(api, host=host, port=port, log_level="warning")


DEFAULT_WEIGHTS = {
    "wasb": Path("data/models/wasb/wasb_tennis_best.pth.tar"),
    "tracknetv3": Path("data/models/tracknetv3/ckpts/TrackNet_best.pt"),
}


class Detector(StrEnum):
    wasb = "wasb"
    tracknetv3 = "tracknetv3"


@app.command()
def analyze(
    video: VideoArg,
    detector: Annotated[Detector, typer.Option(help="Ball detector")] = Detector.wasb,
    weights: Annotated[Path | None, typer.Option(help="Detector checkpoint")] = None,
    swingvision: Annotated[
        Path | None, typer.Option(help="SwingVision extraction JSON to compare against")
    ] = None,
) -> None:
    """Court calibration, ball tracking, and bounce map for a video."""
    from tennisvision.analyze import compare_with_swingvision, run

    weights = weights or DEFAULT_WEIGHTS[detector.value]
    if not weights.exists():
        typer.echo(f"error: {detector.value} weights not found at {weights}", err=True)
        raise typer.Exit(1)
    if detector is Detector.wasb:
        from tennisvision import wasb

        wnet = wasb.load_wasb(weights)

        def detect(c: FrameCache, _bg: np.ndarray, calib: object) -> np.ndarray:
            options = wasb.default_options(calib, c.index.width, c.index.height)
            return wasb.detect_ball(c, wnet, options=options)
    else:
        from tennisvision import tracknet

        tnet = tracknet.load_tracknet(weights)

        def detect(c: FrameCache, bg: np.ndarray, _calib: object) -> np.ndarray:
            return tracknet.detect_ball(c, tnet, bg)

    cache = extract_frames(video, data_dir() / "cache")
    out_dir = data_dir() / "analysis" / video.stem / detector.value
    result = run(
        cache, detect, out_dir, video_path=video, progress=lambda s: typer.echo(f"  {s}...")
    )
    near = sum(b.half == "near" for b in result.bounces)
    typer.echo(
        f"ball in {result.ball_frames}/{result.frame_count} frames; "
        f"{len(result.bounces)} bounces ({near} near half, {len(result.bounces) - near} far half), "
        f"{len(result.hits)} hits; court fit {result.calibration_residual_px:.2f}px\n-> {out_dir}"
    )
    if swingvision is not None:
        cmp = compare_with_swingvision(result, json.loads(swingvision.read_text()))
        typer.echo("vs SwingVision: " + json.dumps(cmp))


@app.command()
def export(
    video: VideoArg,
    detector: Annotated[Detector, typer.Option(help="Which analysis to use")] = Detector.wasb,
    highlights: Annotated[int, typer.Option(help="Rallies in the highlight reel")] = 3,
) -> None:
    """Write the dead-time-cut video (rallies only) and a highlight reel."""
    from tennisvision.rallies import Rally, export_segments, highlight_rallies

    out_dir = data_dir() / "analysis" / video.stem / detector.value
    analysis_path = out_dir / "analysis.json"
    if not analysis_path.exists():
        typer.echo(f"error: run `tv analyze {video}` first ({analysis_path} missing)", err=True)
        raise typer.Exit(1)
    rallies = [Rally(**r) for r in json.loads(analysis_path.read_text())["rallies"]]
    if not rallies:
        typer.echo("error: no rallies found", err=True)
        raise typer.Exit(1)
    kept = sum(r.duration_s for r in rallies)
    typer.echo(f"{len(rallies)} rallies, {kept:.1f}s of play")
    targets = [("rallies.mp4", rallies), ("highlights.mp4", highlight_rallies(rallies, highlights))]
    for name, chosen in targets:
        path = out_dir / name
        typer.echo(f"  writing {path} ({len(chosen)} rallies)...")
        export_segments(video, [(r.start_t, r.end_t) for r in chosen], path)
    typer.echo(f"-> {out_dir}")


@app.command("swingvision")
def swingvision_cmd(
    swingvision_video: VideoArg,
    original_video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out: Annotated[Path | None, typer.Option(help="Output JSON path")] = None,
) -> None:
    """Extract shot speeds, strokes, and bounces from a SwingVision-rendered video."""
    from tennisvision.ocr import OcrUnavailableError, vision_ocr
    from tennisvision.swingvision import extract as sv_extract

    cache_root = data_dir() / "cache"
    sv = extract_frames(swingvision_video, cache_root)
    orig = extract_frames(original_video, cache_root)
    try:
        result = sv_extract(sv, orig, vision_ocr, progress=lambda s: typer.echo(f"  {s}..."))
    except OcrUnavailableError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None

    out = out or data_dir() / "labels" / f"{original_video.stem}.swingvision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=2))

    shots = result.shots
    with_speed = [s for s in shots if s.speed_kmh is not None]
    with_bounce = [s for s in shots if s.bounce is not None]
    typer.echo(
        f"{len(shots)} shots ({len(with_speed)} with speed, {len(with_bounce)} with bounce); "
        f"SwingVision starts {result.offset_s_median:+.2f}s into original; "
        f"alignment min score {result.alignment_score_min:.2f}; "
        f"minimap fit residual {result.minimap_residual_px:.2f}px\n-> {out}"
    )


@app.command("eval")
def eval_cmd(
    truth: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    pred: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    frame_tol: Annotated[int, typer.Option(help="Event match tolerance in frames")] = 2,
    rally_tol: Annotated[int, typer.Option(help="Rally boundary tolerance in frames")] = 15,
    ball_px: Annotated[float, typer.Option(help="Ball match tolerance in pixels")] = 5.0,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compare predicted labels to ground truth."""
    try:
        t, p = load_labels(truth), load_labels(pred)
    except LabelError as exc:
        raise typer.BadParameter(str(exc)) from None
    if t.video.video_id != p.video.video_id:
        raise typer.BadParameter("truth and prediction are for different videos")

    metrics = [
        *evaluate_events(t, p, frame_tol),
        evaluate_ball(t, p, ball_px),
        *evaluate_rallies(t, p, rally_tol),
    ]
    if as_json:
        typer.echo(json.dumps([m.as_dict() for m in metrics], indent=2))
        return
    typer.echo(
        f"{'metric':<12}{'tp':>5}{'fp':>5}{'fn':>5}"
        f"{'prec':>8}{'recall':>8}{'f1':>8}{'d_frame':>9}{'d_px':>8}"
    )
    for m in metrics:
        df = "-" if m.mean_frame_error is None else f"{m.mean_frame_error:.2f}"
        dp = "-" if m.mean_px_error is None else f"{m.mean_px_error:.1f}"
        typer.echo(
            f"{m.name:<12}{m.tp:>5}{m.fp:>5}{m.fn:>5}{m.precision:>8.3f}{m.recall:>8.3f}{m.f1:>8.3f}{df:>9}{dp:>8}"
        )
