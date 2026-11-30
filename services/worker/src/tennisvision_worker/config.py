from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from pathlib import Path


def load_env_file(path: Path) -> None:
    """Minimal KEY=VALUE loader; real environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_key: str
    s3_endpoint: str
    s3_region: str
    s3_bucket: str
    s3_key_id: str
    s3_secret: str
    weights: Path
    work_dir: Path
    worker_name: str
    poll_seconds: float = 5.0

    @classmethod
    def from_env(cls) -> Settings:
        missing = [
            k
            for k in (
                "SUPABASE_URL",
                "SUPABASE_SECRET_KEY",
                "S3_ENDPOINT",
                "S3_BUCKET",
                "S3_ACCESS_KEY_ID",
                "S3_SECRET_ACCESS_KEY",
            )
            if not os.environ.get(k)
        ]
        if missing:
            raise SystemExit(
                f"missing settings: {', '.join(missing)} (see services/worker/.env.example)"
            )
        env = os.environ
        return cls(
            supabase_url=env["SUPABASE_URL"].rstrip("/"),
            supabase_key=env["SUPABASE_SECRET_KEY"],
            s3_endpoint=env["S3_ENDPOINT"],
            s3_region=env.get("S3_REGION", "auto"),
            s3_bucket=env["S3_BUCKET"],
            s3_key_id=env["S3_ACCESS_KEY_ID"],
            s3_secret=env["S3_SECRET_ACCESS_KEY"],
            weights=Path(
                env.get("TV_WASB_WEIGHTS", "data/models/wasb/wasb_tennis_best.pth.tar")
            ).resolve(),
            work_dir=Path(env.get("TV_WORKER_DIR", "data/worker")).resolve(),
            worker_name=env.get("TV_WORKER_NAME") or socket.gethostname(),
        )
