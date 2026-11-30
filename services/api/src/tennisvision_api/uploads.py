"""Chunked uploads: large videos arrive in pieces, so proxies and tunnels with request
size limits (Cloudflare's free tunnel caps a request at 100 MB) do not matter."""

from __future__ import annotations

import json
import math
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel, Field


class UploadStart(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    size: int
    title: str = ""


@dataclass
class Upload:
    id: str
    filename: str
    size: int
    title: str
    chunks: int


class ChunkedUploads:
    def __init__(self, root: Path, chunk_bytes: int):
        self.root = root
        self.chunk_bytes = chunk_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, upload_id: str) -> Path:
        if not upload_id.isalnum():
            raise KeyError(upload_id)
        return self.root / upload_id

    def start(self, filename: str, size: int, title: str) -> Upload:
        up = Upload(
            uuid.uuid4().hex, Path(filename).name, size, title, math.ceil(size / self.chunk_bytes)
        )
        d = self._dir(up.id)
        d.mkdir()
        (d / "meta.json").write_text(json.dumps(asdict(up)))
        with (d / "data").open("wb") as f:
            f.truncate(size)
        return up

    def get(self, upload_id: str) -> Upload:
        meta = self._dir(upload_id) / "meta.json"
        if not meta.exists():
            raise KeyError(upload_id)
        return Upload(**json.loads(meta.read_text()))

    def write_chunk(self, upload_id: str, index: int, data: bytes) -> None:
        up = self.get(upload_id)
        if not 0 <= index < up.chunks:
            raise ValueError(f"chunk index out of range (0..{up.chunks - 1})")
        expected = min(self.chunk_bytes, up.size - index * self.chunk_bytes)
        if len(data) != expected:
            raise ValueError(f"chunk {index} must be {expected} bytes, got {len(data)}")
        d = self._dir(upload_id)
        with self._lock, (d / "data").open("r+b") as f:
            f.seek(index * self.chunk_bytes)
            f.write(data)
        (d / f"{index}.done").touch()

    def check_complete(self, upload_id: str) -> None:
        up = self.get(upload_id)
        d = self._dir(upload_id)
        missing = [i for i in range(up.chunks) if not (d / f"{i}.done").exists()]
        if missing:
            raise ValueError(f"missing chunks: {missing[:10]}")

    def finish(self, upload_id: str, dest: Path) -> None:
        d = self._dir(upload_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d / "data"), dest)
        shutil.rmtree(d, ignore_errors=True)
