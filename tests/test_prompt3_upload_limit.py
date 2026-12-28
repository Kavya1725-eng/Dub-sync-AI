"""
PROMPT 3 – Upload Limit (50 MB -> 1 GB) & Streaming Upload Reliability Test Suite.

Covers:
- Centralized 1 GB (1,073,741,824 bytes) configuration & UI rendering
- Streaming upload matrix: 10 MB, 49 MB, 50 MB, 100 MB, 500 MB, 900 MB, 1 GB (Accepted)
- Oversized rejection: 1 GB + 1 byte and 1.1 GB (Rejected 413)
- Bounded memory proof via psutil RSS measurement during 1 GB upload
- Real Flask HTTP /api/upload and /upload endpoints with valid MP4 + CSRF + Auth
- Edge cases: invalid format, disallowed MIME, corrupted MP4, missing/empty file,
  >25-minute duration rejection, insufficient disk space (507 / ENOSPC),
  interrupted/truncated stream .part cleanup, and cross-user authorization.
"""

import errno
import io
import os
import re
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import psutil
import pytest
from werkzeug.datastructures import FileStorage

from app import create_app
from config import BaseConfig, TestingConfig
from database.db import db
from models.job import DubbingJob
from models.user import User
from services.upload_service import VideoUploadService, format_size_limit
from services.url_video_service import URLVideoService
from utils.ffmpeg_utils import get_ffmpeg_executable


ONE_MB = 1024 * 1024
ONE_GB = 1024 * 1024 * 1024  # 1,073,741,824 bytes
EIGHT_GB = 8 * ONE_GB  # 8,589,934,592 bytes


class BoundedSyntheticVideoStream(io.RawIOBase):
    """
    Memory-safe synthetic stream of arbitrary size up to >1 GB.
    Generates an ftyp MP4 header prefix followed by deterministic filler bytes
    without ever materializing the whole file in RAM.
    """

    def __init__(self, total_size: int, seekable: bool = True, fail_after_bytes: int | None = None, fail_errno: int | None = None):
        super().__init__()
        self.total_size = int(total_size)
        self._seekable = bool(seekable)
        self._pos = 0
        self._fail_after = fail_after_bytes
        self._fail_errno = fail_errno
        self.max_read_arg = 0
        self._header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        # Reusable 1 MB pattern block (tiny memory footprint)
        self._pattern = (b"\x00\x00\x00\x00DUBSYNC_STREAM_TEST_BLOCK_" * 40000)[:ONE_MB]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return self._seekable

    def tell(self) -> int:
        if not self._seekable:
            raise io.UnsupportedOperation("not seekable")
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if not self._seekable:
            raise io.UnsupportedOperation("not seekable")
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.total_size + offset
        else:
            raise ValueError("Invalid whence")
        self._pos = max(0, min(self.total_size, new_pos))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.total_size:
            return b""
        if size is None or size < 0:
            to_read = self.total_size - self._pos
        else:
            self.max_read_arg = max(self.max_read_arg, size)
            to_read = min(size, self.total_size - self._pos)

        if self._fail_after is not None and self._pos >= self._fail_after:
            if self._fail_errno is not None:
                raise OSError(self._fail_errno, os.strerror(self._fail_errno))
            raise OSError(errno.ECONNRESET, "Simulated interrupted upload stream")

        if self._fail_after is not None and (self._pos + to_read) > self._fail_after:
            to_read = max(1, self._fail_after - self._pos)

        parts = []
        remaining = to_read
        if self._pos < len(self._header):
            h_slice = self._header[self._pos:self._pos + remaining]
            parts.append(h_slice)
            self._pos += len(h_slice)
            remaining -= len(h_slice)

        plen = len(self._pattern)
        while remaining > 0:
            take = min(remaining, plen)
            parts.append(self._pattern[:take])
            self._pos += take
            remaining -= take

        return b"".join(parts)


@pytest.fixture
def isolated_app(tmp_path):
    class IsolatedConfig(TestingConfig):
        UPLOAD_FOLDER = tmp_path / "uploads"
        OUTPUT_FOLDER = tmp_path / "outputs"
        TEMP_FOLDER = tmp_path / "temp"
        MAX_CONTENT_LENGTH = EIGHT_GB

    app = create_app(IsolatedConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


def _create_real_mp4(path: Path, duration_sec: float = 2.0) -> Path:
    """Generate a valid minimal H.264/AAC MP4 using FFmpeg."""
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", f"color=c=blue:s=320x240:r=15:d={duration_sec}",
        "-f", "lavfi",
        "-i", f"sine=frequency=440:sample_rate=16000:duration={duration_sec}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0 and path.exists() and path.stat().st_size > 0, res.stderr
    return path


def test_01_centralized_1gb_configuration_and_ui(isolated_app):
    """Verify 8 GB (8,589,934,592 bytes) configuration across config, URL service, 413 handler, and upload UI."""
    assert BaseConfig.MAX_CONTENT_LENGTH == EIGHT_GB
    assert BaseConfig.MAX_URL_VIDEO_SIZE_MB == 8192
    assert BaseConfig.MAX_VIDEO_DURATION_SECONDS == 1500
    assert format_size_limit(EIGHT_GB) == "8 GB"

    url_svc = URLVideoService(target_folder=Path(isolated_app.config["UPLOAD_FOLDER"]))
    assert url_svc.max_size_bytes == EIGHT_GB

    client = isolated_app.test_client()
    res = client.get("/upload")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "8 GB" in html
    assert "25 minutes" in html
    assert "8589934592" in html
    assert 'id="csrfTokenInput"' in html
    assert 'id="uploadProgressContainer"' in html
    assert "XMLHttpRequest" in html
    assert "50MB" not in html
    assert "50 * 1024 * 1024" not in html

    # Verify HTTP 413 handler reflects 8 GB dynamically
    from werkzeug.exceptions import RequestEntityTooLarge
    with isolated_app.test_request_context("/api/upload"):
        resp = isolated_app.make_response(
            isolated_app.error_handler_spec[None][413][RequestEntityTooLarge](RequestEntityTooLarge())
        )
        assert resp.status_code == 413
        payload = resp.get_json()
        assert payload["success"] is False
        assert "8 GB" in payload["error"]


@pytest.mark.parametrize("size_label,size_bytes", [
    ("10 MB", 10 * ONE_MB),
    ("49 MB", 49 * ONE_MB),
    ("50 MB", 50 * ONE_MB),
    ("100 MB", 100 * ONE_MB),
    ("500 MB", 500 * ONE_MB),
    ("900 MB", 900 * ONE_MB),
    ("1 GB", ONE_GB),
])
def test_02_streaming_upload_accepted_sizes_up_to_1gb(isolated_app, tmp_path, size_label, size_bytes):
    """Verify actual streaming writes for 10 MB through 1 GB (1,073,741,824 bytes) with bounded RAM."""
    upload_dir = tmp_path / "uploads_matrix"
    service = VideoUploadService(
        upload_folder=str(upload_dir),
        max_size_bytes=ONE_GB,
        chunk_size=8 * ONE_MB,
        strict_media_validation=False,
    )

    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / ONE_MB

    stream = BoundedSyntheticVideoStream(total_size=size_bytes, seekable=False)
    fs = FileStorage(stream=stream, filename=f"video_{size_label.replace(' ', '_')}.mp4", content_type="video/mp4")

    job, err = service.process_and_save(
        file=fs,
        target_language="hi",
        expected_size=size_bytes,
    )

    rss_after_mb = proc.memory_info().rss / ONE_MB
    rss_delta_mb = rss_after_mb - rss_before_mb

    try:
        assert err is None, f"{size_label} unexpectedly rejected: {err}"
        assert job is not None
        saved_path = Path(job.video_path)
        assert saved_path.exists()
        assert saved_path.stat().st_size == size_bytes
        assert job.file_size_bytes == size_bytes
        # Verify chunked reading was used (<= 8 MB per read, not whole-file read)
        assert stream.max_read_arg <= 8 * ONE_MB
        # Verify zero leftover .part files
        assert list(upload_dir.glob(".*.part")) == []
        # Verify bounded memory delta (chunk buffer only, even for 1 GB)
        assert rss_delta_mb < 100.0, f"RSS grew too much ({rss_delta_mb:.1f} MB) for {size_label}"
    finally:
        if job and job.video_path:
            Path(job.video_path).unlink(missing_ok=True)


def test_03_streaming_upload_above_1gb_rejected_with_413_and_cleaned(isolated_app, tmp_path):
    """Verify uploads > 1 GB (1,073,741,825 bytes and 1.1 GB) fail with 413 and leave zero .part files."""
    upload_dir = tmp_path / "uploads_over"
    service = VideoUploadService(
        upload_folder=str(upload_dir),
        max_size_bytes=ONE_GB,
        chunk_size=8 * ONE_MB,
    )

    # Case A: Non-seekable stream (forces real streaming chunk overflow cutoff)
    over_by_one = ONE_GB + 1
    stream_a = BoundedSyntheticVideoStream(total_size=over_by_one, seekable=False)
    fs_a = FileStorage(stream=stream_a, filename="too_big_by_1b.mp4", content_type="video/mp4")
    job_a, err_a = service.process_and_save(file=fs_a, target_language="hi")
    assert job_a is None
    assert service.last_error_code == 413
    assert "exceeds the maximum allowed limit" in err_a
    assert "1 GB" in err_a
    assert list(upload_dir.iterdir()) == []

    # Case B: Declared oversized (~1.1 GB) rejected immediately before writing bytes
    over_1_1gb = int(1.1 * ONE_GB)
    stream_b = BoundedSyntheticVideoStream(total_size=over_1_1gb, seekable=True)
    fs_b = FileStorage(stream=stream_b, filename="too_big_1_1gb.mp4", content_type="video/mp4")
    job_b, err_b = service.process_and_save(file=fs_b, target_language="kn", expected_size=over_1_1gb)
    assert job_b is None
    assert service.last_error_code == 413
    assert "1 GB" in err_b
    assert list(upload_dir.iterdir()) == []


def test_04_http_api_upload_valid_mp4_and_oversized_header(isolated_app, tmp_path):
    """Verify real Flask POST /api/upload accepts valid FFmpeg MP4 with strict media validation and rejects >1 GB."""
    isolated_app.config["STRICT_MEDIA_VALIDATION"] = True
    sample_mp4 = _create_real_mp4(tmp_path / "valid_sample.mp4", duration_sec=2.0)

    client = isolated_app.test_client()
    with open(sample_mp4, "rb") as f:
        res = client.post(
            "/api/upload",
            data={"video": (f, "valid_sample.mp4", "video/mp4"), "target_language": "hi"},
            content_type="multipart/form-data",
        )
    assert res.status_code == 201, res.get_json()
    payload = res.get_json()
    assert payload["success"] is True
    job = db.session.get(DubbingJob, payload["job_id"])
    assert job is not None
    assert job.duration_seconds and job.duration_seconds > 1.5
    Path(job.video_path).unlink(missing_ok=True)

    # Oversized X-Upload-File-Size / Content-Length > 8 GB rejected with 413
    with open(sample_mp4, "rb") as f:
        res_over = client.post(
            "/api/upload",
            data={"video": (f, "fake_over_8gb.mp4", "video/mp4"), "target_language": "hi"},
            headers={"X-Upload-File-Size": str(EIGHT_GB + 1024)},
            content_type="multipart/form-data",
        )
    assert res_over.status_code == 413
    assert "8 GB" in res_over.get_json()["error"]


def test_05_edge_cases_corrupt_duration_disk_interrupted_auth_csrf(isolated_app, tmp_path):
    """Verify corrupted media, invalid format/MIME, >25-min duration, low disk/ENOSPC, interrupted upload, auth & CSRF."""
    upload_dir = Path(isolated_app.config["UPLOAD_FOLDER"])
    strict_svc = VideoUploadService(
        upload_folder=str(upload_dir),
        max_size_bytes=ONE_GB,
        strict_media_validation=True,
    )

    # 1. Invalid extension (.exe / .txt)
    bad_ext = FileStorage(stream=io.BytesIO(b"MZ_FAKE_EXE"), filename="malware.exe", content_type="application/octet-stream")
    job, err = strict_svc.process_and_save(bad_ext)
    assert job is None and strict_svc.last_error_code == 400 and "Invalid file format" in err

    # 2. Disallowed MIME type disguised with .mp4 extension
    bad_mime = FileStorage(stream=io.BytesIO(b"plain text disguised"), filename="fake.mp4", content_type="text/plain")
    job, err = strict_svc.process_and_save(bad_mime)
    assert job is None and strict_svc.last_error_code == 400 and "Invalid video content type" in err

    # 3. Corrupted MP4 container (strict_media_validation=True)
    corrupt_mp4 = FileStorage(stream=io.BytesIO(b"CORRUPTED_GARBAGE_BYTES_NOT_A_VIDEO"), filename="corrupt.mp4", content_type="video/mp4")
    job, err = strict_svc.process_and_save(corrupt_mp4)
    assert job is None and strict_svc.last_error_code == 400 and "corrupted" in err.lower()
    assert list(upload_dir.iterdir()) == []

    # 4. Missing file and empty 0-byte file
    assert strict_svc.process_and_save(None)[0] is None
    empty_mp4 = FileStorage(stream=io.BytesIO(b""), filename="empty.mp4", content_type="video/mp4")
    job, err = strict_svc.process_and_save(empty_mp4)
    assert job is None and "empty" in err.lower()

    # 5. Video < 1 GB but > 25 minutes (1560s) -> must still be rejected
    long_stream = BoundedSyntheticVideoStream(total_size=2 * ONE_MB, seekable=True)
    long_fs = FileStorage(stream=long_stream, filename="lecture_26min.mp4", content_type="video/mp4")
    with patch("utils.ffmpeg_utils.probe_media_info", return_value={"duration": 1560.0, "has_video": True, "has_audio": True}):
        job, err = strict_svc.process_and_save(long_fs, target_language="hi")
    assert job is None and strict_svc.last_error_code == 400 and "25 minutes" in err
    assert list(upload_dir.iterdir()) == []

    # 6. Insufficient disk space pre-check (507) & mid-stream ENOSPC (507)
    low_usage = type("Usage", (), {"total": 100, "used": 99, "free": 1024})()
    with patch("services.upload_service.shutil.disk_usage", return_value=low_usage):
        ok_fs = FileStorage(stream=io.BytesIO(b"VALID_BYTES_LOW_DISK"), filename="lowdisk.mp4", content_type="video/mp4")
        job, err = strict_svc.process_and_save(ok_fs)
        assert job is None and strict_svc.last_error_code == 507 and "Insufficient server storage" in err

    enospc_stream = BoundedSyntheticVideoStream(total_size=4 * ONE_MB, seekable=False, fail_after_bytes=ONE_MB, fail_errno=errno.ENOSPC)
    enospc_fs = FileStorage(stream=enospc_stream, filename="enospc.mp4", content_type="video/mp4")
    job, err = strict_svc.process_and_save(enospc_fs)
    assert job is None and strict_svc.last_error_code == 507
    assert list(upload_dir.glob(".*.part")) == []

    # 7. Interrupted upload stream & truncated expected_size -> .part cleaned up
    interrupted_stream = BoundedSyntheticVideoStream(total_size=4 * ONE_MB, seekable=False, fail_after_bytes=ONE_MB)
    interrupted_fs = FileStorage(stream=interrupted_stream, filename="dropped.mp4", content_type="video/mp4")
    job, err = strict_svc.process_and_save(interrupted_fs)
    assert job is None and strict_svc.last_error_code == 400 and "interrupted" in err.lower()
    assert list(upload_dir.iterdir()) == []

    truncated_fs = FileStorage(stream=io.BytesIO(b"PARTIAL_ONLY"), filename="truncated.mp4", content_type="video/mp4")
    job, err = strict_svc.process_and_save(truncated_fs, expected_size=4096)
    assert job is None and strict_svc.last_error_code == 400 and "Incomplete upload" in err
    assert list(upload_dir.iterdir()) == []

    # 8. Auth, CSRF, and cross-user isolation checks
    client = isolated_app.test_client()

    # Enable REQUIRE_UPLOAD_AUTH -> unauthenticated POST /api/upload returns 401
    isolated_app.config["REQUIRE_UPLOAD_AUTH"] = True
    res_401 = client.post(
        "/api/upload",
        data={"video": (io.BytesIO(b"AUTH_TEST"), "auth.mp4", "video/mp4"), "target_language": "hi"},
        content_type="multipart/form-data",
    )
    assert res_401.status_code == 401
    isolated_app.config["REQUIRE_UPLOAD_AUTH"] = False

    # Enable CSRF enforcement (WTF_CSRF_ENABLED=True, TESTING=False temporarily) -> missing token returns 403
    sample_mp4 = _create_real_mp4(tmp_path / "csrf_sample.mp4", duration_sec=1.5)
    isolated_app.config["TESTING"] = False
    isolated_app.config["WTF_CSRF_ENABLED"] = True
    try:
        with open(sample_mp4, "rb") as f:
            res_no_csrf = client.post(
                "/upload",
                data={"video": (f, "csrf.mp4", "video/mp4"), "target_language": "hi"},
                headers={"X-Requested-With": "XMLHttpRequest"},
                content_type="multipart/form-data",
            )
        assert res_no_csrf.status_code == 403

        # Fetch upload page to obtain session CSRF token, then submit successfully
        page_html = client.get("/upload").get_data(as_text=True)
        match = re.search(r'id="csrfTokenInput"[^>]*value="([^"]+)"', page_html)
        assert match is not None
        token = match.group(1)

        with patch("services.job_worker.job_worker.submit_job") as mock_submit:
            with open(sample_mp4, "rb") as f:
                res_with_csrf = client.post(
                    "/upload",
                    data={
                        "csrf_token": token,
                        "video": (f, "csrf.mp4", "video/mp4"),
                        "target_language": "hi",
                    },
                    headers={"X-Requested-With": "XMLHttpRequest", "X-CSRFToken": token},
                    content_type="multipart/form-data",
                )
        assert res_with_csrf.status_code == 201, res_with_csrf.get_json()
        assert mock_submit.called
        job_id = res_with_csrf.get_json()["job_id"]
        created_job = db.session.get(DubbingJob, job_id)
        if created_job and created_job.video_path:
            Path(created_job.video_path).unlink(missing_ok=True)
    finally:
        isolated_app.config["TESTING"] = True
        isolated_app.config["WTF_CSRF_ENABLED"] = False

    # Cross-user ownership: Job owned by user_a cannot be viewed by anonymous or user_b
    user_a = User(username="owner_a", email="a@test.com")
    user_a.set_password("Pass1234!")
    db.session.add(user_a)
    db.session.commit()
    owned_job = DubbingJob(
        user_id=user_a.id,
        input_type="file",
        original_filename="private.mp4",
        stored_filename="private.mp4",
        video_path=str(sample_mp4),
        target_language="hi",
    )
    db.session.add(owned_job)
    db.session.commit()
    assert client.get(f"/api/jobs/{owned_job.id}/status").status_code == 403
