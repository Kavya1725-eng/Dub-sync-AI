"""
DubSync AI - Private Storage Service Abstraction
Module: services/storage_service.py

Supports two storage backends:
  1. local (development default) — stores artifacts under configured local folders.
  2. s3    (production)          — private S3-compatible object storage (AWS S3,
                                   Cloudflare R2, MinIO, Backblaze B2, etc.) using
                                   boto3 with short-lived presigned GET URLs.

Security rules:
  * Objects are PRIVATE by default (never public-read).
  * Object keys are deterministically scoped to user_id and job_id:
      users/{user_id}/jobs/{job_id}/{safe_filename}
  * Path traversal segments ('..', backslashes, leading slashes) are rejected.
  * Signed URL TTL is clamped between 60 and 3600 seconds (default: 300s).
"""

from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MIN_SIGNED_URL_TTL = 60
MAX_SIGNED_URL_TTL = 3600
DEFAULT_SIGNED_URL_TTL = 300


class StorageError(RuntimeError):
    """Raised when a storage operation fails or violates safety checks."""


class StorageService:
    """Unified private storage abstraction for DubSync AI media artifacts."""

    def __init__(
        self,
        provider: str = "local",
        local_root: Optional[Path | str] = None,
        bucket: str = "",
        region: str = "ap-south-1",
        access_key: str = "",
        secret_key: str = "",
        endpoint_url: Optional[str] = None,
        prefix: str = "",
        signed_url_expires_seconds: int = DEFAULT_SIGNED_URL_TTL,
        s3_client: Any = None,
    ) -> None:
        self.provider = (provider or "local").strip().lower()
        if self.provider not in ("local", "s3"):
            raise StorageError(f"Unsupported STORAGE_PROVIDER '{self.provider}'. Use 'local' or 's3'.")

        self.local_root = Path(local_root).resolve() if local_root else Path("storage").resolve()
        self.bucket = (bucket or "").strip()
        self.region = (region or "ap-south-1").strip()
        self.access_key = (access_key or "").strip()
        self.secret_key = (secret_key or "").strip()
        self.endpoint_url = (endpoint_url or "").strip() or None
        self.prefix = (prefix or "").strip().strip("/")
        self.signed_url_expires_seconds = max(
            MIN_SIGNED_URL_TTL,
            min(MAX_SIGNED_URL_TTL, int(signed_url_expires_seconds or DEFAULT_SIGNED_URL_TTL)),
        )
        self._s3_client = s3_client

        if self.provider == "local":
            self.local_root.mkdir(parents=True, exist_ok=True)
        elif self.provider == "s3" and not self.bucket:
            raise StorageError("S3_BUCKET must be configured when STORAGE_PROVIDER='s3'.")

    @classmethod
    def from_app_config(cls, config: Dict[str, Any], s3_client: Any = None) -> "StorageService":
        """Build a StorageService instance from Flask app.config."""
        provider = (config.get("STORAGE_PROVIDER") or "local").lower()
        local_root = config.get("LOCAL_STORAGE_ROOT") or config.get("OUTPUT_FOLDER") or "outputs"
        return cls(
            provider=provider,
            local_root=local_root,
            bucket=config.get("S3_BUCKET", ""),
            region=config.get("S3_REGION", "ap-south-1"),
            access_key=config.get("S3_ACCESS_KEY", ""),
            secret_key=config.get("S3_SECRET_KEY", ""),
            endpoint_url=config.get("S3_ENDPOINT_URL"),
            prefix=config.get("S3_PREFIX", ""),
            signed_url_expires_seconds=int(config.get("S3_SIGNED_URL_EXPIRES_SECONDS", DEFAULT_SIGNED_URL_TTL)),
            s3_client=s3_client,
        )

    @staticmethod
    def sanitize_key_segment(segment: str, label: str = "segment") -> str:
        raw = str(segment or "").strip()
        if not raw or raw in (".", "..") or "/" in raw or "\\" in raw or not SAFE_SEGMENT_RE.match(raw):
            raise StorageError(f"Invalid storage key {label}: {raw!r}")
        return raw

    def build_job_object_key(self, user_id: Optional[int], job_id: str, artifact_name: str) -> str:
        """
        Build a stable, user- and job-scoped object key:
          [prefix/]users/{user_id|anonymous}/jobs/{job_id}/{artifact_name}
        """
        user_seg = str(int(user_id)) if user_id is not None else "anonymous"
        job_seg = self.sanitize_key_segment(job_id, "job_id")
        file_seg = self.sanitize_key_segment(artifact_name, "artifact_name")
        parts = [p for p in (self.prefix, "users", user_seg, "jobs", job_seg, file_seg) if p]
        return posixpath.join(*parts)

    def _validate_key(self, key: str) -> str:
        clean = str(key or "").strip().replace("\\", "/")
        if not clean or clean.startswith("/"):
            raise StorageError(f"Invalid object key: {key!r}")
        posix = PurePosixPath(clean)
        if any(part in ("..", ".", "") for part in posix.parts):
            raise StorageError(f"Path traversal blocked in object key: {key!r}")
        return posix.as_posix()

    def _resolve_local_path(self, key: str) -> Path:
        safe_key = self._validate_key(key)
        candidate = (self.local_root / Path(*PurePosixPath(safe_key).parts)).resolve()
        try:
            candidate.relative_to(self.local_root)
        except ValueError as exc:
            raise StorageError(f"Local storage path escapes root directory: {key!r}") from exc
        return candidate

    def _get_s3_client(self):
        if self._s3_client is None:
            try:
                import boto3
                from botocore.config import Config as BotoConfig
            except ImportError as exc:
                raise StorageError("boto3 is required when STORAGE_PROVIDER='s3'.") from exc

            kwargs: Dict[str, Any] = {
                "region_name": self.region,
                "config": BotoConfig(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            }
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            if self.access_key and self.secret_key:
                kwargs["aws_access_key_id"] = self.access_key
                kwargs["aws_secret_access_key"] = self.secret_key
            self._s3_client = boto3.client("s3", **kwargs)
        return self._s3_client

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        safe_key = self._validate_key(key)
        if self.provider == "local":
            dest = self._resolve_local_path(safe_key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return safe_key

        client = self._get_s3_client()
        client.put_object(
            Bucket=self.bucket,
            Key=safe_key,
            Body=data,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )
        return safe_key

    def put_file(self, local_file_path: Path | str, key: str, content_type: str = "application/octet-stream") -> str:
        safe_key = self._validate_key(key)
        src = Path(local_file_path)
        if not src.is_file():
            raise StorageError(f"Source file does not exist: {src}")

        if self.provider == "local":
            dest = self._resolve_local_path(safe_key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() != dest:
                dest.write_bytes(src.read_bytes())
            return safe_key

        client = self._get_s3_client()
        client.upload_file(
            Filename=str(src),
            Bucket=self.bucket,
            Key=safe_key,
            ExtraArgs={
                "ContentType": content_type,
                "ServerSideEncryption": "AES256",
            },
        )
        return safe_key

    def exists(self, key: str) -> bool:
        safe_key = self._validate_key(key)
        if self.provider == "local":
            dest = self._resolve_local_path(safe_key)
            return dest.is_file() and dest.stat().st_size >= 0

        client = self._get_s3_client()
        try:
            client.head_object(Bucket=self.bucket, Key=safe_key)
            return True
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if str(code) in ("404", "NoSuchKey", "NotFound"):
                return False
            raise StorageError(f"S3 head_object failed for {safe_key}: {exc}") from exc

    def get_bytes(self, key: str) -> bytes:
        safe_key = self._validate_key(key)
        if self.provider == "local":
            dest = self._resolve_local_path(safe_key)
            if not dest.is_file():
                raise StorageError(f"Object not found: {safe_key}")
            return dest.read_bytes()

        client = self._get_s3_client()
        resp = client.get_object(Bucket=self.bucket, Key=safe_key)
        return resp["Body"].read()

    def get_local_path(self, key: str) -> Optional[Path]:
        if self.provider != "local":
            return None
        return self._resolve_local_path(key)

    def delete(self, key: str) -> bool:
        safe_key = self._validate_key(key)
        if self.provider == "local":
            dest = self._resolve_local_path(safe_key)
            if dest.is_file():
                dest.unlink()
                return True
            return False

        client = self._get_s3_client()
        client.delete_object(Bucket=self.bucket, Key=safe_key)
        return True

    def generate_signed_download_url(
        self,
        key: str,
        expires_seconds: Optional[int] = None,
        download_filename: Optional[str] = None,
        content_type: str = "video/mp4",
    ) -> Optional[str]:
        """
        Return a short-lived presigned GET URL for private S3 objects.
        Returns None for local storage (callers serve via Flask send_file with auth checks).
        """
        safe_key = self._validate_key(key)
        if self.provider == "local":
            return None

        ttl = self.signed_url_expires_seconds
        if expires_seconds is not None:
            ttl = max(MIN_SIGNED_URL_TTL, min(MAX_SIGNED_URL_TTL, int(expires_seconds)))

        params: Dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": safe_key,
            "ResponseContentType": content_type,
        }
        if download_filename:
            safe_name = os.path.basename(download_filename).replace('"', "")
            params["ResponseContentDisposition"] = f'attachment; filename="{safe_name}"'

        client = self._get_s3_client()
        return client.generate_presigned_url(
            ClientMethod="get_object",
            Params=params,
            ExpiresIn=ttl,
        )
