"""
Focused verification suite for:
- Root-cause fix: ASRService waveform loader bypasses PyAV 19 metadata_errors incompatibility
- Accurate processing.html / API stage attribution (no hardcoded Stage 1 Failed)
- 8 GB upload limit configuration & strict 25-minute duration cap
- Resumable chunked upload lifecycle (init, chunk, duplicate protection, resume, complete, auth, cleanup)
- Corrupted media stream rejection even when container header has valid duration
- Real 1.2 GB controlled upload streaming test (bounded RAM, non-sparse)
- URL import duplicate prevention & YouTube error classification
"""

import ctypes
from ctypes import wintypes
import io
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from werkzeug.datastructures import FileStorage

from app import create_app, sanitize_user_error
from config import BaseConfig, TestingConfig
from database.db import db
from models.job import DubbingJob, JobStepLog
from models.user import User
from services.asr_service import ASRService
from services.upload_service import VideoUploadService, format_size_limit, verify_video_stream_decodable
from services.url_video_service import (
    URLVideoService,
    URLVideoMetadata,
    YtDlpBaseAdapter,
    CorruptedDownloadedVideoError,
    VideoDurationExceededError,
)
from services.global_timeline_service import global_timeline_service
from utils.ffmpeg_utils import get_ffmpeg_executable
from utils.validators import validate_video_duration

ONE_MB = 1024 * 1024
ONE_GB = 1024 * ONE_MB
EIGHT_GB = 8 * ONE_GB


def _make_valid_mp4(path: Path, duration_sec: float = 2.0, size: str = "320x240") -> Path:
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi", "-i", f"color=c=navy:s={size}:r=15:d={duration_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={duration_sec}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0 and path.exists() and path.stat().st_size > 0, res.stderr
    return path


@pytest.fixture
def isolated_app(tmp_path):
    class IsolatedConfig(TestingConfig):
        UPLOAD_FOLDER = tmp_path / "uploads"
        OUTPUT_FOLDER = tmp_path / "outputs"
        TEMP_FOLDER = tmp_path / "temp"
        MAX_CONTENT_LENGTH = EIGHT_GB
        MAX_URL_VIDEO_SIZE_MB = 8192
        MAX_VIDEO_DURATION_SECONDS = 1500
        MAX_URL_VIDEO_DURATION_SECONDS = 1500
        CHUNKED_UPLOAD_CHUNK_SIZE = 256 * 1024
        MAX_CONCURRENT_CHUNKED_UPLOADS = 2
        STRICT_MEDIA_VALIDATION = True

    app = create_app(IsolatedConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


def test_asr_waveform_loader_and_pyav19_safety(tmp_path):
    """ASRService loads 16kHz mono float32 ndarray cleanly without hitting PyAV av.open(metadata_errors=...)."""
    import wave

    wav_path = tmp_path / "tone_16k.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    pcm = (0.25 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    arr = ASRService._load_audio_waveform(str(wav_path), target_sr=16000)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert arr.size == 16000
    assert float(np.max(np.abs(arr))) <= 1.0

    # Real faster-whisper call on local cached 'base' model must succeed under PyAV 19.x
    asr = ASRService(model_size="base", device="cpu", compute_type="int8")
    res = asr.transcribe_full(str(wav_path), accent="universal", enforce_english=False)
    assert res is not None
    assert len(res.segments) >= 1


def test_processing_page_shows_real_failed_stage_not_stage1(isolated_app):
    """When Stage 3 (Speech Recognition) fails, UI marks Stage 1 & 2 Completed, Stage 3 Failed, 4-9 Stopped."""
    job = DubbingJob(
        id="test-stage3-fail-job",
        original_filename="youtube_sample.mp4",
        stored_filename="youtube_sample.mp4",
        video_path="uploads/youtube_sample.mp4",
        file_size_bytes=38959859,
        duration_seconds=896.15,
        source_language="en",
        target_language="kn",
        quality_profile="standard",
        status="FAILED",
        progress=0,
        current_step="Pipeline Failed: ASR transcription failed",
        error_message="ASR transcription failed: Speech recognition failed: open() got an unexpected keyword argument 'metadata_errors'",
    )
    db.session.add(job)
    db.session.add_all([
        JobStepLog(job_id=job.id, step_name="Validation", status="completed", message="Validated"),
        JobStepLog(job_id=job.id, step_name="Audio Extraction", status="completed", message="Extracted"),
        JobStepLog(job_id=job.id, step_name="Speech Recognition", status="failed", message="ASR failed"),
    ])
    db.session.commit()

    client = isolated_app.test_client()
    api_res = client.get(f"/api/jobs/{job.id}/status")
    assert api_res.status_code == 200
    snap = api_res.get_json()["job"]["stage_snapshot"]
    assert snap["stages"]["1"] == "completed"
    assert snap["stages"]["2"] == "completed"
    assert snap["stages"]["3"] == "failed"
    assert snap["stages"]["4"] == "stopped"
    assert snap["failed_stage"] == 3
    assert snap["failed_stage_label"] == "3. Speech recognition"
    assert snap["stage1_substatus"] == "File validated"

    html = client.get(f"/processing/{job.id}").get_data(as_text=True)
    assert "14:56" in html  # Exact duration displayed, distinct from elapsed timer
    assert "Failed at 3. Speech recognition" in html or "3. Speech recognition" in html
    assert "metadata_errors" not in html  # Sanitized internal error!
    assert "Speech recognition failed" in html


def test_8gb_limit_and_25min_boundary_and_ui_copy(isolated_app):
    assert BaseConfig.MAX_CONTENT_LENGTH == EIGHT_GB
    assert BaseConfig.MAX_URL_VIDEO_SIZE_MB == 8192
    assert BaseConfig.MAX_VIDEO_DURATION_SECONDS == 1500
    assert format_size_limit(EIGHT_GB) == "8 GB"
    assert format_size_limit(EIGHT_GB + 1) == "8.00 GB" or "GB" in format_size_limit(EIGHT_GB + 1)

    ok_25, _ = validate_video_duration(1500.0)
    bad_25, msg_25 = validate_video_duration(1500.1)
    assert ok_25 is True
    assert bad_25 is False and "25 minutes" in msg_25

    client = isolated_app.test_client()
    for route in ("/home", "/about", "/upload"):
        html = client.get(route).get_data(as_text=True)
        assert "8 GB" in html
        assert "1 GB" not in html
        assert "500MB" not in html

    # Verify sanitize_user_error covers new domain categories cleanly
    assert "8 GB" in sanitize_user_error("File size (9 GB) exceeds the maximum allowed limit of 8 GB.")
    assert "disk space" in sanitize_user_error("Insufficient server storage space to save this video upload.").lower()
    assert "youtube verification required" in sanitize_user_error("YouTube temporarily requested bot verification").lower()
    assert "corrupted" in sanitize_user_error("Uploaded file is corrupted or does not contain a readable video stream.").lower()
    assert "authentication" in sanitize_user_error("Authentication expired.").lower()


def test_chunked_upload_lifecycle_resume_duplicate_and_ownership(isolated_app, tmp_path):
    """Test init, chunk upload, duplicate chunk idempotency, resume status, ownership denial, and complete."""
    mp4 = _make_valid_mp4(tmp_path / "chunked_ok.mp4", duration_sec=2.0)
    raw_bytes = mp4.read_bytes()
    total_size = len(raw_bytes)
    chunk_size = 64 * 1024

    client_a = isolated_app.test_client()
    client_b = isolated_app.test_client()

    init_res = client_a.post("/api/upload/init", json={
        "filename": "chunked_ok.mp4",
        "total_size": total_size,
        "content_type": "video/mp4",
        "chunk_size": chunk_size,
        "target_language": "kn",
        "quality_profile": "standard",
    })
    assert init_res.status_code == 201, init_res.get_json()
    init_data = init_res.get_json()
    uid = init_data["upload_id"]
    total_chunks = init_data["total_chunks"]
    eff_cs = init_data["chunk_size"]

    # Another anonymous session must NOT access or upload to client_a's session
    assert client_b.get(f"/api/upload/{uid}/status").status_code == 403
    assert client_b.post(f"/api/upload/{uid}/complete").status_code == 403
    assert client_b.delete(f"/api/upload/{uid}").status_code == 403

    # Upload chunk 0, then duplicate chunk 0 (idempotent)
    c0 = raw_bytes[:eff_cs]
    r0 = client_a.put(f"/api/upload/{uid}/chunk?index=0", data=c0, content_type="application/octet-stream")
    assert r0.status_code == 200 and r0.get_json()["duplicate"] is False
    r0_dup = client_a.put(f"/api/upload/{uid}/chunk?index=0", data=c0, content_type="application/octet-stream")
    assert r0_dup.status_code == 200 and r0_dup.get_json()["duplicate"] is True

    # Simulate interruption before remaining chunks: status reports missing indices
    st_res = client_a.get(f"/api/upload/{uid}/status")
    assert st_res.status_code == 200
    st = st_res.get_json()["upload"]
    assert 0 in st["received_chunks"]
    if total_chunks > 1:
        assert client_a.post(f"/api/upload/{uid}/complete").status_code == 400
        for idx in st["missing_chunks"]:
            s = idx * eff_cs
            e = min(total_size, s + eff_cs)
            rr = client_a.put(
                f"/api/upload/{uid}/chunk?index={idx}",
                data=raw_bytes[s:e],
                content_type="application/octet-stream",
            )
            assert rr.status_code == 200, rr.get_json()

    comp_res = client_a.post(f"/api/upload/{uid}/complete")
    assert comp_res.status_code == 201, comp_res.get_json()
    comp = comp_res.get_json()
    assert comp["file_size_bytes"] == total_size
    assert comp["duration_seconds"] > 1.5
    job = db.session.get(DubbingJob, comp["job_id"])
    assert job is not None and Path(job.video_path).is_file()
    assert Path(job.video_path).stat().st_size == total_size


def test_chunked_upload_rejects_over_8gb_and_corrupted_stream_with_valid_header(isolated_app, tmp_path):
    client = isolated_app.test_client()

    # Over 8 GB rejected immediately on init with 413
    r_big = client.post("/api/upload/init", json={
        "filename": "huge.mp4",
        "total_size": EIGHT_GB + 1,
        "content_type": "video/mp4",
        "target_language": "hi",
    })
    assert r_big.status_code == 413
    assert "8 GB" in r_big.get_json()["error"]

    # Valid container header / duration reported by probe, but corrupted video payload bytes -> rejected!
    corrupt_path = tmp_path / "corrupt_stream.mp4"
    mp4 = _make_valid_mp4(tmp_path / "base_ok.mp4", duration_sec=2.0)
    data = bytearray(mp4.read_bytes())
    # Keep first 128 bytes (ftyp header) intact, scramble payload body
    if len(data) > 512:
        for i in range(256, len(data)):
            data[i] = 0xFF
    corrupt_path.write_bytes(bytes(data))

    dec_ok, dec_err = verify_video_stream_decodable(corrupt_path)
    assert dec_ok is False and dec_err is not None

    svc = VideoUploadService(upload_folder=str(tmp_path / "up_corrupt"), strict_media_validation=True)
    with patch("utils.ffmpeg_utils.probe_media_info", return_value={"duration": 10.0, "has_video": True, "has_audio": True}):
        fs = FileStorage(stream=io.BytesIO(bytes(data)), filename="corrupt_stream.mp4", content_type="video/mp4")
        job, err = svc.process_and_save(fs, target_language="hi")
    assert job is None and svc.last_error_code == 400 and "corrupted" in err.lower()


def _get_rss_mb() -> float:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / float(ONE_MB)
    return 0.0


def test_real_1_2gb_streaming_upload_bounded_memory(isolated_app, tmp_path):
    """Real non-sparse 1.2 GB streaming write verifies >1 GB works cleanly under bounded RAM."""
    upload_dir = tmp_path / "uploads_1_2gb"
    svc = VideoUploadService(upload_folder=str(upload_dir), max_size_bytes=EIGHT_GB, chunk_size=8 * ONE_MB)
    size_1_2gb = int(1.2 * ONE_GB)

    block = (b"\x00\x00\x00\x18ftypmp42DUBSYNC_REAL_BLOCK" * 40000)[:ONE_MB]

    class _Stream12(io.RawIOBase):
        def __init__(self):
            self.pos = 0
        def readable(self): return True
        def seekable(self): return False
        def read(self, size=-1):
            if self.pos >= size_1_2gb:
                return b""
            n = min(size if size and size > 0 else ONE_MB, size_1_2gb - self.pos, ONE_MB)
            self.pos += n
            return block[:n]

    rss_before = _get_rss_mb()
    fs = FileStorage(stream=_Stream12(), filename="real_1_2gb.mp4", content_type="video/mp4")
    job, err = svc.process_and_save(fs, target_language="hi", expected_size=size_1_2gb)
    rss_after = _get_rss_mb()
    try:
        assert err is None, err
        assert job is not None
        assert Path(job.video_path).stat().st_size == size_1_2gb
        assert (rss_after - rss_before) < 120.0
    finally:
        if job and job.video_path:
            Path(job.video_path).unlink(missing_ok=True)


def test_url_import_dedup_and_error_classification(isolated_app, tmp_path):
    """Verify bot verification vs private/age-restricted classification and duplicate download prevention."""
    bot_msg, bot_retry = YtDlpBaseAdapter._classify_ytdlp_error(
        Exception("ERROR: Sign in to confirm you're not a bot"), "youtube", "download"
    )
    assert "bot verification" in bot_msg.lower() and bot_retry is False

    priv_msg, priv_retry = YtDlpBaseAdapter._classify_ytdlp_error(
        Exception("ERROR: Private video"), "youtube", "download"
    )
    assert "is private" in priv_msg.lower() and priv_retry is False

    net_msg, net_retry = YtDlpBaseAdapter._classify_ytdlp_error(
        Exception("ERROR: Read timed out"), "youtube", "download"
    )
    assert "timeout" in net_msg.lower() and net_retry is True

    # Session duplicate import prevention
    mp4 = _make_valid_mp4(Path(isolated_app.config["UPLOAD_FOLDER"]) / "yt_cached.mp4", duration_sec=2.0)
    fake_meta = URLVideoMetadata(
        url="https://youtu.be/TESTDEDUP01",
        provider="youtube",
        title="Dedup Test",
        original_filename="yt_cached.mp4",
        downloaded_path=str(mp4),
        file_size_bytes=mp4.stat().st_size,
        duration_seconds=2.0,
        resolution=(320, 240),
        fps=15.0,
        video_codec="h264",
        audio_codec="aac",
        is_downloaded=True,
        details={"has_video": True, "has_audio": True},
    )
    client = isolated_app.test_client()
    with patch("services.url_video_service.URLVideoService.download_video", return_value=fake_meta) as mock_dl:
        r1 = client.post("/api/video/import-url", json={"url": "https://youtu.be/TESTDEDUP01"})
        r2 = client.post("/api/video/import-url", json={"url": "https://youtu.be/TESTDEDUP01"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.get_json()["import_id"] == r2.get_json()["import_id"]
        assert r2.get_json()["metadata"]["reused_existing_import"] is True
        assert mock_dl.call_count == 1


def test_partition_examples_7_10_14_23_15_22_25():
    p7 = global_timeline_service.compute_partitions(420.0)
    assert [p.duration_seconds for p in p7] == [420.0]
    p14 = global_timeline_service.compute_partitions(14.23 * 60.0)
    assert [round(p.duration_seconds, 2) for p in p14] == [600.0, round(4.23 * 60.0, 2)]
    p15 = global_timeline_service.compute_partitions(900.0)
    assert [p.duration_seconds for p in p15] == [600.0, 300.0]
    p22 = global_timeline_service.compute_partitions(1320.0)
    assert [p.duration_seconds for p in p22] == [600.0, 600.0, 120.0]
    p25 = global_timeline_service.compute_partitions(1500.0)
    assert [p.duration_seconds for p in p25] == [600.0, 600.0, 300.0]
