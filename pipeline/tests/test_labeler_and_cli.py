from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tennisvision.cli import app as cli
from tennisvision.frames import FrameCache
from tennisvision.labeler.app import create_app
from tennisvision.labels import LabelSet, load_labels, save_labels


@pytest.fixture
def client(cache: FrameCache, tmp_path: Path) -> TestClient:
    return TestClient(create_app(cache, tmp_path / "labels.json"))


def test_meta_and_frames(client: TestClient, cache: FrameCache) -> None:
    meta = client.get("/api/meta").json()
    assert meta["video_id"] == cache.index.video_id
    assert len(meta["timestamps"]) == cache.index.frame_count
    assert len(meta["court_keypoints"]) == 14

    r = client.get("/api/frames/0.jpg")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/frames/{cache.index.frame_count}.jpg").status_code == 404


def test_index_page(client: TestClient) -> None:
    assert "TennisVision Labeler" in client.get("/").text
    assert client.get("/static/labeler.js").status_code == 200


def test_labels_put_get(client: TestClient, cache: FrameCache, tmp_path: Path) -> None:
    labels = client.get("/api/labels").json()
    assert labels["events"] == []
    labels["events"] = [
        {"id": "b", "kind": "bounce", "frame": 9, "x": 5, "y": 6},
        {"id": "a", "kind": "hit", "frame": 4, "x": 1, "y": 2, "player": "far", "t": 123},
    ]
    labels["rallies"] = [{"id": "r", "start_frame": 2, "end_frame": 2, "open": True}]
    saved = client.put("/api/labels", json=labels).json()
    assert [e["id"] for e in saved["events"]] == ["a", "b"]
    assert saved["events"][0]["t"] == cache.index.timestamps[4]

    on_disk = load_labels(tmp_path / "labels.json")
    assert on_disk.rallies[0].open is True
    assert client.get("/api/labels").json()["events"][1]["id"] == "b"


def test_labels_put_rejects_invalid(client: TestClient) -> None:
    labels = client.get("/api/labels").json()
    labels["events"] = [{"id": "a", "kind": "hit", "frame": 10_000, "x": 0, "y": 0}]
    assert client.put("/api/labels", json=labels).status_code == 422


def test_labels_put_rejects_other_video(client: TestClient) -> None:
    labels = client.get("/api/labels").json()
    labels["video"]["video_id"] = "someone-else"
    assert client.put("/api/labels", json=labels).status_code == 409


def test_cli_probe(cfr_video: Path) -> None:
    result = CliRunner().invoke(cli, ["probe", str(cfr_video)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["width"] == 96


def test_cli_extract(cfr_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TV_DATA_DIR", str(tmp_path / "data"))
    result = CliRunner().invoke(cli, ["extract", str(cfr_video)])
    assert result.exit_code == 0, result.output
    assert "30 frames" in result.output


def test_cli_eval(cache: FrameCache, tmp_path: Path) -> None:
    truth = LabelSet.model_validate(
        {
            **LabelSet.empty(cache.index).model_dump(),
            "events": [{"id": "a", "kind": "bounce", "frame": 5, "x": 0, "y": 0}],
        }
    )
    save_labels(truth, tmp_path / "t.json")
    save_labels(truth, tmp_path / "p.json")
    result = CliRunner().invoke(
        cli, ["eval", str(tmp_path / "t.json"), str(tmp_path / "p.json"), "--json"]
    )
    assert result.exit_code == 0, result.output
    bounce = next(m for m in json.loads(result.output) if m["name"] == "bounce")
    assert bounce["f1"] == 1.0
