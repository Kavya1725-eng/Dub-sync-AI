import errno
import json
import math
import mimetypes
import os
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename
from config import BaseConfig
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.quality_profile import QualityProfileManager, InvalidQualityProfileError
from utils.validators import MAX_VIDEO_DURATION_SECONDS, validate_video_duration
from utils.logger import logger

# Supported formats: MP4, MOV, WEBM, MKV, AVI
ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "mkv", "avi"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "video/x-matroska",
    "video/mkv",
    "video/x-msvideo",
    "video/avi",
    "application/octet-stream"  # Browser generic binary fallback
}


def format_size_limit(size_bytes: int) -> str:
    """Format byte counts cleanly for UI labels and validation errors (e.g., 8 GB, 500 MB)."""
    size_bytes = max(0, int(size_bytes or 0))
    gb = 1024 * 1024 * 1024
    mb = 1024 * 1024
    if size_bytes >= gb:
        val = size_bytes / gb
        if abs(val - round(val)) < 1e-6:
            return f"{int(round(val))} GB"
        return f"{val:.2f} GB"
    if size_bytes >= mb:
        val = size_bytes / mb
        if abs(val - round(val)) < 1e-6:
            return f"{int(round(val))} MB"
        return f"{val:.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} bytes"


def verify_video_stream_decodable(video_path: Path, sample_seconds: float = 3.0, timeout: int = 20) -> Tuple[bool, Optional[str]]:
    """
    Fast media-stream integrity check suitable for multi-GB videos:
    1. Decodes at least one frame via OpenCV when available.
    2. Runs a bounded FFmpeg decode probe (`-v error -t <sample_seconds> -f null -`).
    Never reads the entire multi-GB file into Python RAM.
    """
    try:
        if not video_path.exists() or video_path.stat().st_size <= 0:
            return False, "Video file is missing or empty."
    except OSError as exc:
        return False, f"Video file is unreadable: {exc}"

    try:
        from utils.ffmpeg_utils import get_ffmpeg_executable
        ffmpeg_exe = get_ffmpeg_executable()
        cmd = [
            ffmpeg_exe,
            "-v", "error",
            "-t", str(max(0.5, float(sample_seconds))),
            "-i", str(video_path),
            "-f", "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        stderr_clean = (res.stderr or "").strip()
        if res.returncode != 0 or stderr_clean:
            logger.warning(f"FFmpeg decode probe failed on '{video_path.name}' (rc={res.returncode}): {stderr_clean[:240]}")
            return False, "Uploaded file is corrupted or does not contain a readable video stream."
    except subprocess.TimeoutExpired:
        logger.warning(f"FFmpeg decode probe timed out on '{video_path.name}'.")
        return False, "Video integrity verification timed out. Please try a different file."
    except Exception as ff_err:
        logger.debug(f"FFmpeg bounded decode probe note for '{video_path.name}': {ff_err}")

    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return False, "Uploaded file is corrupted or does not contain a readable video stream."
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None or frame.size == 0:
            return False, "Uploaded file is corrupted or contains no decodable video frames."
    except Exception as cv_err:
        logger.debug(f"OpenCV frame probe note for '{video_path.name}': {cv_err}")

    return True, None


_CHUNKED_UPLOAD_LOCK = threading.Lock()


class VideoUploadService:
    """
    Secure Video Upload Subsystem Service.
    Enforces extension validation, MIME type checking, size limitations (default 8 GB),
    bounded chunked disk streaming, resumable multi-part uploads, incomplete upload cleanup,
    disk-space checks, safe unique filename generation, container validation, and DB record persistence.
    """

    def __init__(
        self,
        upload_folder: Optional[str] = None,
        max_size_bytes: Optional[int] = None,
        max_duration_seconds: Optional[float] = None,
        chunk_size: Optional[int] = None,
        min_free_disk_bytes: Optional[int] = None,
        strict_media_validation: bool = False,
        chunked_upload_chunk_size: Optional[int] = None,
        chunked_upload_ttl_seconds: Optional[int] = None,
        max_concurrent_chunked_uploads: Optional[int] = None,
    ):
        self.upload_folder = Path(upload_folder) if upload_folder else Path(getattr(BaseConfig, "UPLOAD_FOLDER", "uploads"))
        self.upload_folder.mkdir(parents=True, exist_ok=True)
        self.chunked_root = self.upload_folder / ".chunked"
        self.max_size_bytes = int(
            max_size_bytes if max_size_bytes is not None else getattr(BaseConfig, "MAX_CONTENT_LENGTH", 8 * 1024 * 1024 * 1024)
        )
        self.max_duration_seconds = float(
            max_duration_seconds if max_duration_seconds is not None else getattr(BaseConfig, "MAX_VIDEO_DURATION_SECONDS", MAX_VIDEO_DURATION_SECONDS)
        )
        self.chunk_size = max(
            64 * 1024,
            int(chunk_size if chunk_size is not None else getattr(BaseConfig, "UPLOAD_CHUNK_SIZE", 8 * 1024 * 1024))
        )
        self.chunked_upload_chunk_size = max(
            64 * 1024,
            min(
                64 * 1024 * 1024,
                int(chunked_upload_chunk_size if chunked_upload_chunk_size is not None else getattr(BaseConfig, "CHUNKED_UPLOAD_CHUNK_SIZE", 16 * 1024 * 1024)),
            ),
        )
        self.chunked_upload_ttl_seconds = max(
            60,
            int(chunked_upload_ttl_seconds if chunked_upload_ttl_seconds is not None else getattr(BaseConfig, "CHUNKED_UPLOAD_TTL_SECONDS", 24 * 3600)),
        )
        self.max_concurrent_chunked_uploads = max(
            1,
            int(max_concurrent_chunked_uploads if max_concurrent_chunked_uploads is not None else getattr(BaseConfig, "MAX_CONCURRENT_CHUNKED_UPLOADS", 2)),
        )
        self.min_free_disk_bytes = max(
            0,
            int(min_free_disk_bytes if min_free_disk_bytes is not None else getattr(BaseConfig, "MIN_FREE_DISK_BUFFER_BYTES", 256 * 1024 * 1024))
        )
        self.strict_media_validation = bool(strict_media_validation)
        self.last_error_code: int = 400

    def cleanup_stale_part_files(self, max_age_seconds: int = 3600) -> int:
        """Remove abandoned hidden .*.part staging files older than max_age_seconds."""
        removed = 0
        now = time.time()
        try:
            for candidate in self.upload_folder.glob(".*.part"):
                try:
                    if candidate.is_file() and (now - candidate.stat().st_mtime) >= max_age_seconds:
                        candidate.unlink(missing_ok=True)
                        removed += 1
                except Exception:
                    pass
        except Exception:
            pass
        return removed

    def _estimate_stream_size(self, file: FileStorage, expected_size: Optional[int] = None) -> Optional[int]:
        """Determine known upload size without reading stream contents into memory."""
        if expected_size is not None and expected_size > 0:
            return int(expected_size)
        header_len = getattr(file, "content_length", None)
        if header_len and int(header_len) > 0:
            return int(header_len)
        stream = getattr(file, "stream", None)
        if stream is not None and hasattr(stream, "seekable"):
            try:
                if stream.seekable():
                    pos = stream.tell()
                    stream.seek(0, os.SEEK_END)
                    end_pos = stream.tell()
                    stream.seek(pos)
                    return int(end_pos)
            except Exception:
                try:
                    stream.seek(0)
                except Exception:
                    pass
        return None

    def validate_file(self, file: Optional[FileStorage], expected_size: Optional[int] = None) -> Tuple[bool, Optional[str]]:
        """
        Validates uploaded file against missing files, empty filenames,
        forbidden extensions, disallowed MIME types, and oversized limits.
        """
        self.last_error_code = 400

        if file is None or not isinstance(file, FileStorage):
            return False, "No file was provided in the upload request."

        if not file.filename or file.filename.strip() == "":
            return False, "No file selected or empty filename provided."

        filename = file.filename.strip()
        if "." not in filename:
            return False, f"File missing valid extension. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}."

        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return False, f"Invalid file format '.{ext}'. Supported video formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}."

        # MIME type validation: accept video/* or generic octet-stream, reject explicit non-video content types
        content_type = (file.content_type or "").lower().split(";")[0].strip()
        if content_type and content_type not in ALLOWED_MIME_TYPES:
            guessed_type, _ = mimetypes.guess_type(filename)
            is_video_subtype = content_type.startswith("video/")
            if not (is_video_subtype and guessed_type and guessed_type.lower() in ALLOWED_MIME_TYPES):
                logger.warning(f"Rejected MIME type '{content_type}' for file '{filename}'.")
                return False, f"Invalid video content type '{content_type}'. Must be a valid video stream."

        # Check known file size without reading payload into memory
        file_size = self._estimate_stream_size(file, expected_size=expected_size)
        if file_size is not None:
            if file_size <= 0:
                return False, "The uploaded video file is empty (0 bytes)."

            if file_size > self.max_size_bytes:
                self.last_error_code = 413
                max_lbl = format_size_limit(self.max_size_bytes)
                size_lbl = format_size_limit(file_size)
                if size_lbl == max_lbl:
                    return False, f"File size exceeds the maximum allowed limit of {max_lbl}."
                return False, f"File size ({size_lbl}) exceeds the maximum allowed limit of {max_lbl}."

        return True, None

    def process_and_save(
        self,
        file: Optional[FileStorage],
        user_id: Optional[int] = None,
        source_accent: str = "universal",
        target_language: str = "hi",
        email_recipient: Optional[str] = None,
        quality_profile: Optional[str] = None,
        expected_size: Optional[int] = None,
    ) -> Tuple[Optional[DubbingJob], Optional[str]]:
        """
        Streams the validated video file in fixed chunks to a temporary .part file,
        atomically promotes it outside static/, probes container validity and 25-min duration limit,
        and creates the associated database record linked to the user.
        """
        is_valid, error = self.validate_file(file, expected_size=expected_size)
        if not is_valid:
            return None, error

        # Resolve & validate quality profile
        try:
            profile_cfg = QualityProfileManager.get_profile(quality_profile)
            effective_profile = profile_cfg.name
        except InvalidQualityProfileError as e:
            self.last_error_code = 400
            return None, str(e)

        known_size = self._estimate_stream_size(file, expected_size=expected_size)
        try:
            free_bytes = shutil.disk_usage(self.upload_folder).free
            required_bytes = (known_size if known_size and known_size > 0 else 0) + self.min_free_disk_bytes
            if free_bytes < required_bytes or free_bytes <= self.min_free_disk_bytes:
                self.last_error_code = 507
                logger.error(
                    f"Insufficient disk space in '{self.upload_folder}': "
                    f"free={free_bytes}, required_with_buffer={required_bytes}"
                )
                return None, "Insufficient server storage space to save this video upload."
        except Exception as disk_err:
            logger.warning(f"Disk usage pre-check skipped: {disk_err}")

        part_path: Optional[Path] = None
        stored_path: Optional[Path] = None

        try:
            # 1. Sanitize original filename (for display only - NEVER trust for filesystem path)
            clean_original = secure_filename(file.filename) or "uploaded_video.mp4"
            ext = clean_original.rsplit(".", 1)[-1].lower() if "." in clean_original else "mp4"

            # 2. Generate cryptographically safe unique UUID filename + hidden .part staging file
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            stored_path = self.upload_folder / unique_filename
            part_path = self.upload_folder / f".{unique_filename}.part"

            # 3. Stream upload to disk in fixed chunks (bounded RAM regardless of file size)
            stream = file.stream
            try:
                if hasattr(stream, "seek") and hasattr(stream, "seekable") and stream.seekable():
                    stream.seek(0)
            except Exception:
                pass

            bytes_written = 0
            max_bytes = self.max_size_bytes
            size_exceeded_msg: Optional[str] = None

            try:
                with open(part_path, "wb") as out_f:
                    while True:
                        chunk = stream.read(self.chunk_size)
                        if not chunk:
                            break
                        bytes_written += len(chunk)
                        if bytes_written > max_bytes:
                            size_exceeded_msg = (
                                f"File size ({format_size_limit(bytes_written)}) exceeds the maximum allowed limit "
                                f"of {format_size_limit(max_bytes)}."
                            )
                            break
                        out_f.write(chunk)
                    if not size_exceeded_msg:
                        out_f.flush()
            except OSError as os_err:
                part_path.unlink(missing_ok=True)
                if os_err.errno == errno.ENOSPC:
                    self.last_error_code = 507
                    logger.error(f"ENOSPC while streaming upload '{clean_original}': {os_err}")
                    return None, "Insufficient server storage space while saving this video upload."
                self.last_error_code = 400
                logger.warning(f"Interrupted upload stream for '{clean_original}': {os_err}")
                return None, "Upload stream was interrupted before completion. Partial upload cleaned up."

            if size_exceeded_msg:
                part_path.unlink(missing_ok=True)
                self.last_error_code = 413
                logger.warning(f"Rejected oversized upload '{clean_original}': {size_exceeded_msg}")
                return None, size_exceeded_msg

            if bytes_written <= 0:
                part_path.unlink(missing_ok=True)
                self.last_error_code = 400
                return None, "The uploaded video file is empty (0 bytes)."

            if expected_size is not None and expected_size > 0 and bytes_written < int(expected_size):
                part_path.unlink(missing_ok=True)
                self.last_error_code = 400
                logger.warning(
                    f"Truncated upload '{clean_original}': received {bytes_written} bytes, expected {expected_size}."
                )
                return None, "Incomplete upload detected: received fewer bytes than expected. Partial upload cleaned up."

            # Atomically move completed upload into place
            os.replace(str(part_path), str(stored_path))
            part_path = None
            file_size = os.path.getsize(str(stored_path))

            # 3b. Validate container metadata and 25-minute maximum duration limit
            probed_duration = 0.0
            has_video_stream = False
            probe_failed = False
            try:
                from utils.ffmpeg_utils import probe_media_info
                probe_data = probe_media_info(str(stored_path))
                probed_duration = float((probe_data or {}).get("duration") or 0.0)
                has_video_stream = bool((probe_data or {}).get("has_video"))
            except Exception as probe_err:
                probe_failed = True
                logger.debug(f"Upload duration probe note for '{clean_original}': {probe_err}")

            if self.strict_media_validation and (probe_failed or not has_video_stream or probed_duration <= 0.0):
                stored_path.unlink(missing_ok=True)
                self.last_error_code = 400
                logger.warning(f"Rejected corrupted/unreadable video '{clean_original}' (has_video={has_video_stream}, duration={probed_duration}).")
                return None, "Uploaded file is corrupted or does not contain a readable video stream."

            if probed_duration > 0.0:
                is_dur_ok, dur_err = validate_video_duration(probed_duration, self.max_duration_seconds)
                if not is_dur_ok:
                    stored_path.unlink(missing_ok=True)
                    self.last_error_code = 400
                    logger.warning(f"Rejected upload '{clean_original}' (duration={probed_duration:.1f}s): {dur_err}")
                    return None, dur_err

            if self.strict_media_validation:
                dec_ok, dec_err = verify_video_stream_decodable(stored_path)
                if not dec_ok:
                    stored_path.unlink(missing_ok=True)
                    self.last_error_code = 400
                    return None, dec_err or "Uploaded file is corrupted or does not contain a readable video stream."

            logger.info(
                f"Securely saved upload: '{clean_original}' -> '{unique_filename}' "
                f"({file_size} bytes, duration={probed_duration:.2f}s, Profile: {effective_profile})"
            )

            # 4. Create Database Job record
            job = DubbingJob(
                user_id=user_id,
                input_type="file",
                original_filename=clean_original,
                stored_filename=unique_filename,
                video_path=str(stored_path),
                file_size_bytes=file_size,
                duration_seconds=probed_duration if probed_duration > 0.0 else None,
                source_language="en",
                source_accent=source_accent,
                target_language=target_language,
                quality_profile=effective_profile,
                email_recipient=email_recipient,
                status="pending",
                progress=0,
                current_step="Uploaded & Validated"
            )
            db.session.add(job)
            db.session.commit()

            # 5. Log initial step
            initial_log = JobStepLog(
                job_id=job.id,
                step_name="Video Ingestion",
                status="completed",
                message=f"Securely uploaded and validated video ({file_size / (1024*1024):.2f} MB)."
            )
            db.session.add(initial_log)
            db.session.commit()

            return job, None

        except Exception as e:
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if stored_path is not None:
                try:
                    stored_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.last_error_code = 500
            logger.exception(f"Failed to process and store video upload: {e}")
            db.session.rollback()
            return None, f"Internal error during file storage: {str(e)}"

    # ------------------------------------------------------------------
    # Resumable Chunked Upload Session Support (up to 8 GB, bounded RAM)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid_upload_id(upload_id: str) -> bool:
        if not upload_id or not isinstance(upload_id, str):
            return False
        clean = upload_id.strip()
        return 16 <= len(clean) <= 64 and clean.isalnum()

    def _chunk_session_dir(self, upload_id: str) -> Path:
        root = self.chunked_root.resolve()
        candidate = (root / upload_id).resolve()
        if candidate.parent != root:
            raise ValueError("Invalid upload session path.")
        return candidate

    def _load_chunk_meta(self, upload_id: str) -> Optional[Dict[str, Any]]:
        if not self._is_valid_upload_id(upload_id):
            return None
        meta_path = self._chunk_session_dir(upload_id) / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _save_chunk_meta(self, session_dir: Path, meta: Dict[str, Any]) -> None:
        meta_path = session_dir / "meta.json"
        tmp_path = session_dir / "meta.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
            f.flush()
        os.replace(str(tmp_path), str(meta_path))

    @staticmethod
    def _verify_chunk_owner(meta: Dict[str, Any], user_id: Optional[int], owner_token: Optional[str]) -> bool:
        meta_uid = meta.get("user_id")
        if meta_uid is not None:
            return user_id is not None and int(user_id) == int(meta_uid)
        expected_tok = str(meta.get("owner_token") or "")
        if not expected_tok or not owner_token:
            return False
        return secrets.compare_digest(expected_tok, str(owner_token))

    def cleanup_stale_chunked_uploads(self, now_ts: Optional[float] = None) -> int:
        """Remove expired or malformed chunked upload sessions."""
        removed = 0
        now = float(now_ts if now_ts is not None else time.time())
        if not self.chunked_root.exists():
            return 0
        try:
            for entry in list(self.chunked_root.iterdir()):
                if not entry.is_dir():
                    continue
                meta_path = entry / "meta.json"
                expired = False
                if not meta_path.is_file():
                    expired = (now - entry.stat().st_mtime) >= self.chunked_upload_ttl_seconds
                else:
                    try:
                        with open(meta_path, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        expired = now >= float(meta.get("expires_at") or 0.0)
                    except Exception:
                        expired = True
                if expired:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
        except Exception:
            pass
        return removed

    def _validate_filename_and_mime(self, filename: str, content_type: str = "") -> Tuple[bool, Optional[str], str]:
        clean_name = (filename or "").strip()
        if not clean_name:
            return False, "No file selected or empty filename provided.", ""
        if "." not in clean_name:
            return False, f"File missing valid extension. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}.", ""
        ext = clean_name.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return False, f"Invalid file format '.{ext}'. Supported video formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}.", ""
        ctype = (content_type or "").lower().split(";")[0].strip()
        if ctype and ctype not in ALLOWED_MIME_TYPES:
            guessed_type, _ = mimetypes.guess_type(clean_name)
            is_video_subtype = ctype.startswith("video/")
            if not (is_video_subtype and guessed_type and guessed_type.lower() in ALLOWED_MIME_TYPES):
                return False, f"Invalid video content type '{ctype}'. Must be a valid video stream.", ""
        return True, None, ext

    def init_chunked_upload(
        self,
        filename: str,
        total_size: int,
        content_type: str = "",
        chunk_size: Optional[int] = None,
        user_id: Optional[int] = None,
        owner_token: Optional[str] = None,
        source_accent: str = "universal",
        target_language: str = "hi",
        quality_profile: Optional[str] = None,
        email_recipient: Optional[str] = None,
        save_to_history: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Initializes a bounded, expiring, ownership-bound resumable chunked upload session."""
        self.last_error_code = 400
        ok, err, ext = self._validate_filename_and_mime(filename, content_type)
        if not ok:
            return None, err

        try:
            total_size_int = int(total_size)
        except (TypeError, ValueError):
            return None, "Invalid total file size."
        if total_size_int <= 0:
            return None, "The uploaded video file is empty (0 bytes)."
        if total_size_int > self.max_size_bytes:
            self.last_error_code = 413
            max_lbl = format_size_limit(self.max_size_bytes)
            size_lbl = format_size_limit(total_size_int)
            if size_lbl == max_lbl:
                return None, f"File size exceeds the maximum allowed limit of {max_lbl}."
            return None, f"File size ({size_lbl}) exceeds the maximum allowed limit of {max_lbl}."

        try:
            profile_cfg = QualityProfileManager.get_profile(quality_profile)
            effective_profile = profile_cfg.name
        except InvalidQualityProfileError as e:
            return None, str(e)

        eff_chunk_size = self.chunked_upload_chunk_size
        if chunk_size is not None:
            try:
                req_cs = int(chunk_size)
                eff_chunk_size = max(64 * 1024, min(64 * 1024 * 1024, req_cs))
            except (TypeError, ValueError):
                return None, "Invalid chunk size."

        total_chunks = int(math.ceil(total_size_int / float(eff_chunk_size)))
        clean_original = secure_filename(filename) or f"uploaded_video.{ext}"
        if "." not in clean_original:
            clean_original = f"{clean_original}.{ext}"

        with _CHUNKED_UPLOAD_LOCK:
            self.cleanup_stale_chunked_uploads()
            self.chunked_root.mkdir(parents=True, exist_ok=True)

            active_sessions = 0
            reserved_bytes = 0
            for entry in self.chunked_root.iterdir():
                if not entry.is_dir():
                    continue
                m_path = entry / "meta.json"
                if m_path.is_file():
                    try:
                        with open(m_path, "r", encoding="utf-8") as f:
                            m = json.load(f)
                        active_sessions += 1
                        rem = max(0, int(m.get("total_size") or 0) - int(m.get("received_bytes") or 0))
                        reserved_bytes += rem
                    except Exception:
                        pass

            if active_sessions >= self.max_concurrent_chunked_uploads:
                self.last_error_code = 429
                return None, "Maximum concurrent uploads reached. Please wait for an active upload to finish or cancel it."

            try:
                free_bytes = shutil.disk_usage(self.upload_folder).free
                required_bytes = total_size_int + reserved_bytes + self.min_free_disk_bytes
                if free_bytes < required_bytes or free_bytes <= self.min_free_disk_bytes:
                    self.last_error_code = 507
                    logger.error(
                        f"Insufficient disk space for chunked upload: free={free_bytes}, required_with_buffer={required_bytes}"
                    )
                    return None, "Insufficient server storage space to accept this video upload."
            except Exception as disk_err:
                logger.warning(f"Disk usage pre-check skipped for chunked init: {disk_err}")

            upload_id = uuid.uuid4().hex
            session_dir = self._chunk_session_dir(upload_id)
            session_dir.mkdir(parents=True, exist_ok=False)
            (session_dir / "data.part").touch()

            now = time.time()
            effective_owner_tok = str(owner_token or secrets.token_hex(24))
            meta = {
                "upload_id": upload_id,
                "user_id": user_id,
                "owner_token": effective_owner_tok,
                "original_filename": clean_original,
                "ext": ext,
                "content_type": content_type or "",
                "total_size": total_size_int,
                "chunk_size": eff_chunk_size,
                "total_chunks": total_chunks,
                "received_chunks": [],
                "received_bytes": 0,
                "source_accent": source_accent,
                "target_language": target_language,
                "quality_profile": effective_profile,
                "email_recipient": email_recipient or "",
                "save_to_history": bool(save_to_history),
                "created_at": now,
                "updated_at": now,
                "expires_at": now + self.chunked_upload_ttl_seconds,
            }
            self._save_chunk_meta(session_dir, meta)

        return {
            "upload_id": upload_id,
            "owner_token": effective_owner_tok,
            "chunk_size": eff_chunk_size,
            "total_chunks": total_chunks,
            "total_size": total_size_int,
            "received_chunks": [],
            "received_bytes": 0,
            "expires_at": meta["expires_at"],
        }, None

    def get_chunked_upload_status(
        self,
        upload_id: str,
        user_id: Optional[int] = None,
        owner_token: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        self.last_error_code = 404
        meta = self._load_chunk_meta(upload_id)
        if not meta:
            return None, "Upload session not found or expired."
        if time.time() >= float(meta.get("expires_at") or 0.0):
            self.abort_chunked_upload(upload_id, user_id=user_id, owner_token=owner_token, force=True)
            return None, "Upload session expired. Please restart the upload."
        if not self._verify_chunk_owner(meta, user_id, owner_token):
            self.last_error_code = 403
            return None, "You do not have permission to access this upload session."

        received = set(int(i) for i in meta.get("received_chunks") or [])
        total_chunks = int(meta["total_chunks"])
        return {
            "upload_id": meta["upload_id"],
            "original_filename": meta["original_filename"],
            "total_size": int(meta["total_size"]),
            "chunk_size": int(meta["chunk_size"]),
            "total_chunks": total_chunks,
            "received_chunks": sorted(received),
            "missing_chunks": [i for i in range(total_chunks) if i not in received],
            "received_bytes": int(meta.get("received_bytes") or 0),
            "expires_at": meta["expires_at"],
        }, None

    def save_chunk(
        self,
        upload_id: str,
        chunk_index: int,
        stream: Any,
        user_id: Optional[int] = None,
        owner_token: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Writes a validated chunk at its exact byte offset with duplicate protection and bounded RAM."""
        self.last_error_code = 400
        with _CHUNKED_UPLOAD_LOCK:
            meta = self._load_chunk_meta(upload_id)
            if not meta:
                self.last_error_code = 404
                return None, "Upload session not found or expired."
            if time.time() >= float(meta.get("expires_at") or 0.0):
                shutil.rmtree(self._chunk_session_dir(upload_id), ignore_errors=True)
                self.last_error_code = 404
                return None, "Upload session expired. Please restart the upload."
            if not self._verify_chunk_owner(meta, user_id, owner_token):
                self.last_error_code = 403
                return None, "You do not have permission to upload to this session."

            total_chunks = int(meta["total_chunks"])
            chunk_size = int(meta["chunk_size"])
            total_size = int(meta["total_size"])
            if not isinstance(chunk_index, int) or chunk_index < 0 or chunk_index >= total_chunks:
                return None, f"Invalid chunk index {chunk_index}. Expected 0..{total_chunks - 1}."

            expected_offset = chunk_index * chunk_size
            expected_len = min(chunk_size, total_size - expected_offset)

            received = set(int(i) for i in meta.get("received_chunks") or [])
            if chunk_index in received:
                # Duplicate chunk upload is idempotent
                return {
                    "upload_id": upload_id,
                    "chunk_index": chunk_index,
                    "duplicate": True,
                    "received_chunks_count": len(received),
                    "total_chunks": total_chunks,
                    "received_bytes": int(meta.get("received_bytes") or 0),
                }, None

            session_dir = self._chunk_session_dir(upload_id)
            part_path = session_dir / "data.part"
            if not part_path.exists():
                part_path.touch()

            # Read chunk into bounded buffer strictly capped at expected_len + 1
            read_buf_max = expected_len + 1
            written = 0
            pieces: List[bytes] = []
            try:
                while written < read_buf_max:
                    piece = stream.read(min(1024 * 1024, read_buf_max - written))
                    if not piece:
                        break
                    pieces.append(piece)
                    written += len(piece)
            except OSError as read_err:
                logger.warning(f"Chunk stream read interrupted for upload {upload_id} chunk {chunk_index}: {read_err}")
                return None, "Upload stream was interrupted before chunk completed."

            if written > expected_len:
                return None, f"Chunk {chunk_index} exceeds expected size ({expected_len} bytes)."
            if written != expected_len:
                return None, f"Chunk {chunk_index} size mismatch: received {written} bytes, expected {expected_len} bytes."

            try:
                free_bytes = shutil.disk_usage(self.upload_folder).free
                if free_bytes <= self.min_free_disk_bytes or free_bytes < expected_len:
                    self.last_error_code = 507
                    return None, "Insufficient server storage space while receiving video chunk."
            except Exception:
                pass

            try:
                with open(part_path, "r+b") as out_f:
                    out_f.seek(expected_offset)
                    for p in pieces:
                        out_f.write(p)
                    out_f.flush()
            except OSError as os_err:
                if os_err.errno == errno.ENOSPC:
                    self.last_error_code = 507
                    return None, "Insufficient server storage space while writing video chunk."
                self.last_error_code = 500
                logger.error(f"Failed writing chunk {chunk_index} for {upload_id}: {os_err}")
                return None, "Failed to persist uploaded chunk."

            received.add(chunk_index)
            meta["received_chunks"] = sorted(received)
            meta["received_bytes"] = int(meta.get("received_bytes") or 0) + written
            meta["updated_at"] = time.time()
            self._save_chunk_meta(session_dir, meta)

            return {
                "upload_id": upload_id,
                "chunk_index": chunk_index,
                "duplicate": False,
                "bytes_written": written,
                "received_chunks_count": len(received),
                "total_chunks": total_chunks,
                "received_bytes": meta["received_bytes"],
            }, None

    def complete_chunked_upload(
        self,
        upload_id: str,
        user_id: Optional[int] = None,
        owner_token: Optional[str] = None,
    ) -> Tuple[Optional[DubbingJob], Optional[str]]:
        """Finalizes a chunked upload via atomic move, filesystem size check, strict media probe, and DB job creation."""
        self.last_error_code = 400
        stored_path: Optional[Path] = None
        session_dir: Optional[Path] = None

        with _CHUNKED_UPLOAD_LOCK:
            meta = self._load_chunk_meta(upload_id)
            if not meta:
                self.last_error_code = 404
                return None, "Upload session not found or expired."
            if time.time() >= float(meta.get("expires_at") or 0.0):
                shutil.rmtree(self._chunk_session_dir(upload_id), ignore_errors=True)
                self.last_error_code = 404
                return None, "Upload session expired. Please restart the upload."
            if not self._verify_chunk_owner(meta, user_id, owner_token):
                self.last_error_code = 403
                return None, "You do not have permission to finalize this upload session."

            total_chunks = int(meta["total_chunks"])
            received = set(int(i) for i in meta.get("received_chunks") or [])
            missing = [i for i in range(total_chunks) if i not in received]
            if missing:
                return None, f"Incomplete upload detected: missing {len(missing)} chunk(s)."

            total_size = int(meta["total_size"])
            if total_size > self.max_size_bytes:
                self.last_error_code = 413
                shutil.rmtree(self._chunk_session_dir(upload_id), ignore_errors=True)
                return None, (
                    f"File size ({format_size_limit(total_size)}) exceeds the maximum allowed limit "
                    f"of {format_size_limit(self.max_size_bytes)}."
                )

            session_dir = self._chunk_session_dir(upload_id)
            part_path = session_dir / "data.part"
            if not part_path.is_file():
                self.last_error_code = 404
                shutil.rmtree(session_dir, ignore_errors=True)
                return None, "Uploaded data file is missing. Please restart the upload."

            actual_size = part_path.stat().st_size
            if actual_size != total_size:
                self.last_error_code = 400
                return None, f"File size verification failed: expected {total_size} bytes, got {actual_size} bytes."

            ext = str(meta.get("ext") or "mp4").lower()
            if ext not in ALLOWED_EXTENSIONS:
                shutil.rmtree(session_dir, ignore_errors=True)
                return None, f"Invalid file format '.{ext}'."

            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            stored_path = self.upload_folder / unique_filename
            os.replace(str(part_path), str(stored_path))
            shutil.rmtree(session_dir, ignore_errors=True)
            session_dir = None

        try:
            # Verify real filesystem size post-move
            file_size = os.path.getsize(str(stored_path))
            if file_size <= 0:
                stored_path.unlink(missing_ok=True)
                return None, "The uploaded video file is empty (0 bytes)."
            if file_size > self.max_size_bytes:
                stored_path.unlink(missing_ok=True)
                self.last_error_code = 413
                return None, (
                    f"File size ({format_size_limit(file_size)}) exceeds the maximum allowed limit "
                    f"of {format_size_limit(self.max_size_bytes)}."
                )

            # Validate container metadata, readable video stream, and strict 25-minute limit
            probed_duration = 0.0
            has_video_stream = False
            probe_failed = False
            try:
                from utils.ffmpeg_utils import probe_media_info
                probe_data = probe_media_info(str(stored_path))
                probed_duration = float((probe_data or {}).get("duration") or 0.0)
                has_video_stream = bool((probe_data or {}).get("has_video"))
            except Exception as probe_err:
                probe_failed = True
                logger.debug(f"Chunked upload duration probe note: {probe_err}")

            if self.strict_media_validation and (probe_failed or not has_video_stream or probed_duration <= 0.0):
                stored_path.unlink(missing_ok=True)
                self.last_error_code = 400
                return None, "Uploaded file is corrupted or does not contain a readable video stream."

            if probed_duration > 0.0:
                is_dur_ok, dur_err = validate_video_duration(probed_duration, self.max_duration_seconds)
                if not is_dur_ok:
                    stored_path.unlink(missing_ok=True)
                    self.last_error_code = 400
                    return None, dur_err

            if self.strict_media_validation:
                dec_ok, dec_err = verify_video_stream_decodable(stored_path)
                if not dec_ok:
                    stored_path.unlink(missing_ok=True)
                    self.last_error_code = 400
                    return None, dec_err or "Uploaded file is corrupted or does not contain a readable video stream."

            job = DubbingJob(
                user_id=meta.get("user_id"),
                input_type="file",
                original_filename=meta["original_filename"],
                stored_filename=unique_filename,
                video_path=str(stored_path.resolve()),
                file_size_bytes=file_size,
                duration_seconds=probed_duration if probed_duration > 0.0 else None,
                source_language="en",
                source_accent=meta.get("source_accent", "universal"),
                target_language=meta.get("target_language", "hi"),
                quality_profile=meta.get("quality_profile", "standard"),
                save_to_history=bool(meta.get("save_to_history", True)),
                email_recipient=meta.get("email_recipient", ""),
                status="pending",
                progress=0,
                current_step="Uploaded & Validated",
            )
            db.session.add(job)
            db.session.commit()

            initial_log = JobStepLog(
                job_id=job.id,
                step_name="Video Ingestion",
                status="completed",
                message=f"Securely uploaded (chunked) and validated video ({file_size / (1024*1024):.2f} MB).",
            )
            db.session.add(initial_log)
            db.session.commit()

            logger.info(
                f"Completed chunked upload '{meta['original_filename']}' -> '{unique_filename}' "
                f"({file_size} bytes, duration={probed_duration:.2f}s, job_id={job.id})"
            )
            return job, None

        except Exception as e:
            if stored_path is not None:
                try:
                    stored_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.last_error_code = 500
            logger.exception(f"Failed finalizing chunked upload {upload_id}: {e}")
            db.session.rollback()
            return None, f"Job creation failed after upload assembly: {str(e)}"

    def abort_chunked_upload(
        self,
        upload_id: str,
        user_id: Optional[int] = None,
        owner_token: Optional[str] = None,
        force: bool = False,
    ) -> Tuple[bool, Optional[str]]:
        self.last_error_code = 404
        with _CHUNKED_UPLOAD_LOCK:
            meta = self._load_chunk_meta(upload_id)
            if not meta and not force:
                return False, "Upload session not found."
            if meta and not force and not self._verify_chunk_owner(meta, user_id, owner_token):
                self.last_error_code = 403
                return False, "You do not have permission to cancel this upload session."
            if self._is_valid_upload_id(upload_id):
                shutil.rmtree(self._chunk_session_dir(upload_id), ignore_errors=True)
            return True, None
