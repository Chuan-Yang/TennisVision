from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from tennisvision_worker.cloud import Db, Storage, setup_bucket
from tennisvision_worker.config import Settings, load_env_file
from tennisvision_worker.runner import PipelineRunner
from tennisvision_worker.worker import Worker


def storage(settings: Settings) -> Storage:
    return Storage(
        settings.s3_endpoint,
        settings.s3_region,
        settings.s3_bucket,
        settings.s3_key_id,
        settings.s3_secret,
    )


def build(settings: Settings) -> Worker:
    if not settings.weights.exists():
        raise SystemExit(f"ball detector weights missing: {settings.weights}")
    return Worker(
        Db(settings.supabase_url, settings.supabase_key),
        storage(settings),
        PipelineRunner(settings.weights),
        settings.work_dir,
        settings.worker_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="tv-worker", description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(os.environ.get("TV_WORKER_ENV", "services/worker/.env")),
        help="KEY=VALUE settings file (default: services/worker/.env)",
    )
    parser.add_argument("--once", action="store_true", help="process one session, then exit")
    parser.add_argument(
        "--setup-storage",
        metavar="ORIGIN",
        nargs="+",
        help="create the bucket and allow these web origins (CORS), then exit",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env_file(args.env_file)
    settings = Settings.from_env()
    if args.setup_storage:
        setup_bucket(storage(settings), args.setup_storage)
        print(f"bucket {settings.s3_bucket} ready for {', '.join(args.setup_storage)}")
        return
    worker = build(settings)
    if args.once:
        worker.start()
        worker.run_once()
    else:
        worker.run_forever(settings.poll_seconds)
