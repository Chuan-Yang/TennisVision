"""Supabase (PostgREST) and S3-compatible storage clients used by the worker."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import boto3
import httpx
from botocore.config import Config

Row = dict[str, Any]


class Db:
    def __init__(self, url: str, key: str, *, client: httpx.Client | None = None):
        headers = {"apikey": key}
        # Legacy JWT keys also go in Authorization; new sb_secret_ keys must not.
        if not key.startswith("sb_"):
            headers["Authorization"] = f"Bearer {key}"
        self._http = client or httpx.Client(base_url=f"{url}/rest/v1", headers=headers, timeout=30)

    def claim(self, worker: str) -> Row | None:
        r = self._http.post("/rpc/claim_next_session", json={"worker_name": worker})
        r.raise_for_status()
        rows = r.json()
        return rows[0] if rows else None

    def update(self, session_id: str, **fields: Any) -> None:
        r = self._http.patch(
            "/sessions",
            params={"id": f"eq.{session_id}"},
            json=fields,
            headers={"Prefer": "return=minimal"},
        )
        r.raise_for_status()

    def requeue_unfinished(self, worker: str) -> int:
        """Sessions this worker was processing when it stopped go back to the queue."""
        r = self._http.patch(
            "/sessions",
            params={"status": "eq.processing", "worker": f"eq.{worker}", "select": "id"},
            json={"status": "queued", "stage": "", "progress": 0},
            headers={"Prefer": "return=representation"},
        )
        r.raise_for_status()
        return len(r.json())

    def stale_uploads(self, older_than: dt.timedelta) -> list[Row]:
        cutoff = (dt.datetime.now(dt.UTC) - older_than).isoformat()
        r = self._http.get(
            "/sessions",
            params={
                "status": "eq.uploading",
                "created_at": f"lt.{cutoff}",
                "select": "id,video_key,upload_id",
            },
        )
        r.raise_for_status()
        return r.json()

    def delete(self, session_id: str) -> None:
        self._http.delete("/sessions", params={"id": f"eq.{session_id}"}).raise_for_status()


class Storage:
    def __init__(self, endpoint: str, region: str, bucket: str, key_id: str, secret: str):
        self.bucket = bucket
        self._s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=key_id,
            aws_secret_access_key=secret,
            config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}),
        )

    def download(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self.bucket, key, str(dest))

    def upload(self, src: Path, key: str, content_type: str) -> None:
        self._s3.upload_file(str(src), self.bucket, key, ExtraArgs={"ContentType": content_type})

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=key)

    def abort_upload(self, key: str, upload_id: str) -> None:
        self._s3.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=upload_id)


def setup_bucket(storage: Storage, origins: list[str]) -> None:
    """Create the bucket if needed and allow browser uploads/playback from the web app."""
    s3 = storage._s3
    try:
        s3.head_bucket(Bucket=storage.bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=storage.bucket)
    s3.put_bucket_cors(
        Bucket=storage.bucket,
        CORSConfiguration={
            "CORSRules": [
                {
                    "AllowedOrigins": origins,
                    "AllowedMethods": ["GET", "PUT", "HEAD"],
                    "AllowedHeaders": ["*"],
                    "ExposeHeaders": ["ETag"],
                    "MaxAgeSeconds": 3600,
                }
            ]
        },
    )
