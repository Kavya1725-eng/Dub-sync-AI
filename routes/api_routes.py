import os
import queue
import threading
from pathlib import Path
from typing import Optional
from flask import Blueprint, request, jsonify, current_app, Response, send_file, session
from flask_login import current_user
from config import BaseConfig
from database.db import db
from models.job import DubbingJob, JobStepLog
from models.dictionary import CustomDictionaryEntry
from services.custom_dictionary_service import custom_dictionary_service, CustomDictionaryValidationError
from utils.validators import allowed_file, validate_job_parameters, validate_video_duration
from utils.file_utils import sanitize_filename, generate_unique_filename, cleanup_temp_files
from services.url_downloader import URLDownloaderService
from services.url_video_service import (
    URLVideoService,
    URLVideoServiceError,
    SSRFSecurityError,
    UnsupportedURLError,
    VideoDownloadError,
    VideoDurationExceededError,
    VideoSizeLimitExceededError
)
from services.pipeline_orchestrator import PipelineOrchestrator
from services.dubbing_pipeline import DubbingPipelineService
from services.quality_profile import QualityProfileManager, InvalidQualityProfileError
from utils.logger import logger

api_bp = Blueprint("api", __name__, url_prefix="/api")


def check_job_api_auth(job: DubbingJob) -> bool:
    """Verifies that the current user owns this job if it has an owner."""
    if job.user_id is not None:
        if not current_user.is_authenticated or current_user.id != job.user_id:
            return False
    return True


def async_run_pipeline(app, job_id: str) -> bool:
    """Executes dubbing pipeline within Flask application context inside the bounded worker."""
    with app.app_context():
        pipeline = DubbingPipelineService(app)
        return bool(pipeline.run(job_id))


from services.upload_service import VideoUploadService


def _build_api_upload_service() -> VideoUploadService:
    """Create VideoUploadService configured with centralized app upload limits."""
    return VideoUploadService(
        upload_folder=current_app.config["UPLOAD_FOLDER"],
        max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", BaseConfig.MAX_CONTENT_LENGTH),
        max_duration_seconds=current_app.config.get("MAX_VIDEO_DURATION_SECONDS", BaseConfig.MAX_VIDEO_DURATION_SECONDS),
        chunk_size=current_app.config.get("UPLOAD_CHUNK_SIZE", BaseConfig.UPLOAD_CHUNK_SIZE),
        min_free_disk_bytes=current_app.config.get("MIN_FREE_DISK_BUFFER_BYTES", BaseConfig.MIN_FREE_DISK_BUFFER_BYTES),
        strict_media_validation=bool(
            current_app.config.get("STRICT_MEDIA_VALIDATION", not current_app.config.get("TESTING", False))
        ),
        chunked_upload_chunk_size=current_app.config.get("CHUNKED_UPLOAD_CHUNK_SIZE", BaseConfig.CHUNKED_UPLOAD_CHUNK_SIZE),
        chunked_upload_ttl_seconds=current_app.config.get("CHUNKED_UPLOAD_TTL_SECONDS", BaseConfig.CHUNKED_UPLOAD_TTL_SECONDS),
        max_concurrent_chunked_uploads=current_app.config.get("MAX_CONCURRENT_CHUNKED_UPLOADS", BaseConfig.MAX_CONCURRENT_CHUNKED_UPLOADS),
    )


_STEP_NAME_TO_STAGE_INDEX = {
    "video ingestion": 1,
    "validation": 1,
    "audio extraction": 2,
    "speech recognition": 3,
    "text translation": 4,
    "translation": 4,
    "text-to-speech": 5,
    "speech generation": 5,
    "speaker diarization": 6,
    "speaker classification": 6,
    "visual tracking": 6,
    "pause analysis": 7,
    "audio assembly": 7,
    "audio verification": 7,
    "pause alignment": 7,
    "lip synchronization": 8,
    "final video validation": 9,
    "output validation": 9,
    "finalization": 9,
    "final video generation": 9,
    "pipeline complete": 9,
    "completion": 9,
}

_STATUS_TO_STAGE_INDEX = {
    "PENDING": 1,
    "QUEUED": 1,
    "UPLOADING": 1,
    "DOWNLOADING_URL": 1,
    "CHECKING_LENGTH": 1,
    "VALIDATING": 1,
    "EXTRACTING_AUDIO": 2,
    "TRANSCRIBING": 3,
    "TRANSLATING": 4,
    "GENERATING_SPEECH": 5,
    "GENERATING_TTS": 5,
    "SYNTHESIZING_SPEECH": 5,
    "DETECTING_SPEAKERS": 6,
    "CLASSIFYING_SPEAKERS": 6,
    "DETECTING_PAUSES": 7,
    "ANALYZING_PAUSES": 7,
    "ALIGNING_PAUSES": 7,
    "ALIGNING_AUDIO": 7,
    "TIMING_ADJUSTMENT": 7,
    "VERIFYING_AUDIO": 7,
    "LIP_SYNC": 8,
    "MERGING_LIPSYNC": 8,
    "READY_FOR_WAV2LIP": 8,
    "FINALIZING": 9,
}

_STAGE_LABELS = {
    1: "1. Video upload",
    2: "2. Audio extraction",
    3: "3. Speech recognition",
    4: "4. Translation",
    5: "5. Speech generation",
    6: "6. Speaker identification",
    7: "7. Pause alignment",
    8: "8. Lip synchronization",
    9: "9. Final video generation",
}


def compute_stage_snapshot(job: DubbingJob, logs=None) -> dict:
    """
    Derives accurate per-stage statuses (1..9) from real JobStepLog rows and job state
    so the processing UI never misattributes downstream failures to Stage 1 and never
    advances a stage prematurely before its sub-steps complete.
    """
    if logs is None:
        logs = JobStepLog.query.filter_by(job_id=job.id).order_by(JobStepLog.timestamp.asc()).all()

    raw_status = (job.status or "PENDING").upper().replace("STAGE_", "")
    is_completed = raw_status == "COMPLETED"
    is_failed = raw_status == "FAILED"

    stage_state = {i: "pending" for i in range(1, 10)}
    last_started_idx = None
    explicit_failed_idx = None
    has_mapped_logs = False
    stage1_substatus = "Waiting for upload"

    for entry in logs:
        s_name = (getattr(entry, "step_name", "") or "").strip().lower()
        s_stat = (getattr(entry, "status", "") or "").strip().lower()
        idx = _STEP_NAME_TO_STAGE_INDEX.get(s_name)
        if not idx:
            continue
        has_mapped_logs = True
        if s_stat == "started":
            last_started_idx = idx
            if stage_state[idx] != "failed":
                stage_state[idx] = "active"
            if idx == 1:
                stage1_substatus = "Verifying file" if s_name == "validation" else "Receiving or downloading"
        elif s_stat == "completed":
            if stage_state[idx] != "failed":
                stage_state[idx] = "completed"
            if idx == 1:
                stage1_substatus = "File validated"
        elif s_stat == "failed":
            stage_state[idx] = "failed"
            explicit_failed_idx = idx
            if idx == 1:
                stage1_substatus = "Upload failed"

    if is_completed:
        for i in range(1, 10):
            stage_state[i] = "completed"
        failed_idx = None
        stage1_substatus = "File validated"
    elif is_failed:
        failed_idx = explicit_failed_idx
        if failed_idx is None:
            meta = job.get_processing_metadata() or {}
            fs_name = (meta.get("failed_stage") or "").strip().lower()
            prev_st = str((meta.get("startup_recovery") or {}).get("previous_status") or "").strip().upper().replace("STAGE_", "")
            failed_idx = (
                _STEP_NAME_TO_STAGE_INDEX.get(fs_name)
                or _STATUS_TO_STAGE_INDEX.get(fs_name.upper())
                or _STATUS_TO_STAGE_INDEX.get(prev_st)
                or last_started_idx
                or 1
            )
        stage_state[failed_idx] = "failed"
        for i in range(1, 10):
            if i == failed_idx:
                stage_state[i] = "failed"
            elif stage_state[i] == "completed":
                continue
            else:
                stage_state[i] = "stopped"
        if failed_idx == 1:
            stage1_substatus = "Upload failed"
        elif stage_state[1] == "completed":
            stage1_substatus = "File validated"
    else:
        failed_idx = None
        active_idx = _STATUS_TO_STAGE_INDEX.get(raw_status)
        if not has_mapped_logs and active_idx is not None:
            for i in range(1, active_idx):
                stage_state[i] = "completed"
            stage_state[active_idx] = "active"
            if active_idx > 1:
                stage1_substatus = "File validated"
        elif active_idx is not None and stage_state[active_idx] == "pending":
            stage_state[active_idx] = "active"

        if raw_status in ("PENDING", "QUEUED"):
            if stage_state[1] != "completed":
                stage1_substatus = "File validated" if (job.video_path and os.path.exists(job.video_path)) else "Waiting for upload"
        elif raw_status in ("UPLOADING", "DOWNLOADING_URL"):
            stage1_substatus = "Receiving or downloading"
            stage_state[1] = "active"
        elif raw_status in ("CHECKING_LENGTH", "VALIDATING"):
            stage1_substatus = "Verifying file"
            stage_state[1] = "active"

    return {
        "stages": {str(k): v for k, v in stage_state.items()},
        "failed_stage": failed_idx,
        "failed_stage_label": _STAGE_LABELS.get(failed_idx) if failed_idx else None,
        "stage1_substatus": stage1_substatus,
    }


def _check_csrf_if_enabled() -> bool:
    import hmac
    if not current_app.config.get("WTF_CSRF_ENABLED", True) or current_app.config.get("TESTING", False):
        return True
    expected_csrf = session.get("_csrf_token") or ""
    submitted_csrf = (request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or "").strip()
    return bool(expected_csrf and submitted_csrf and hmac.compare_digest(str(expected_csrf), str(submitted_csrf)))


def _parse_expected_upload_size() -> Optional[int]:
    raw_exp_size = (request.headers.get("X-Upload-File-Size") or "").strip()
    if raw_exp_size.isdigit() and int(raw_exp_size) > 0:
        return int(raw_exp_size)
    return None

@api_bp.route("/profiles", methods=["GET"])
@api_bp.route("/quality-profiles", methods=["GET"])
def get_quality_profiles():
    """Returns available quality profiles for frontend UI selection."""
    return jsonify({
        "success": True,
        "profiles": QualityProfileManager.list_profiles(),
        "default": QualityProfileManager.get_default_profile_name()
    })


@api_bp.route("/video/check-url", methods=["GET", "POST"])
def check_video_url():
    """
    Inspects an online video URL (YouTube, Instagram, Facebook, Direct)
    and returns its metadata (title, duration, provider, thumbnail, resolution)
    without downloading the entire stream.
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
        url = (data.get("url") or data.get("video_url") or "").strip()
    else:
        url = request.args.get("url", "").strip()

    if not url:
        return jsonify({"success": False, "error": "Video URL is required."}), 400

    service = URLVideoService()
    if not service.is_valid_url(url):
        return jsonify({
            "success": False,
            "error": "Invalid video URL. Scheme must be http/https and cannot access local or private network resources."
        }), 400

    try:
        metadata = service.inspect_url(url)
        return jsonify({
            "success": True,
            "metadata": metadata.to_dict()
        })
    except SSRFSecurityError as e:
        return jsonify({"success": False, "error": f"Security restriction: {str(e)}"}), 400
    except UnsupportedURLError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except URLVideoServiceError as e:
        logger.warning(f"URL check failed for {url}: {e}")
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.warning(f"URL check unexpected failure for {url}: {type(e).__name__}: {e}")
        return jsonify({
            "success": False,
            "error": "Unable to inspect this video URL due to an unexpected error. Please try again or upload the MP4 file directly."
        }), 400


@api_bp.route("/video/import-url", methods=["POST"])
def import_video_url():
    """
    Actually downloads and physically verifies an online video URL (size, duration,
    readable video + audio streams), binding it to the current user/session via an
    opaque `import_id` so Start Dubbing can safely consume it without re-downloading.
    """
    import hmac
    import uuid

    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": "Authentication required to import videos."}), 401

    if current_app.config.get("WTF_CSRF_ENABLED", True) and not current_app.config.get("TESTING", False):
        expected_csrf = session.get("_csrf_token") or ""
        submitted_csrf = (request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or "").strip()
        if not expected_csrf or not submitted_csrf or not hmac.compare_digest(str(expected_csrf), str(submitted_csrf)):
            return jsonify({"success": False, "state": "IMPORT_FAILED", "error": "Security token expired or invalid. Please refresh the page and try again."}), 403

    data = request.get_json(silent=True) or request.form
    url = (data.get("url") or data.get("video_url") or "").strip()
    if not url:
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": "Please enter a valid video URL to import."}), 400

    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)

    url_service = URLVideoService(target_folder=upload_folder)
    url_service.max_size_bytes = int(current_app.config.get("MAX_URL_VIDEO_SIZE_MB", BaseConfig.MAX_URL_VIDEO_SIZE_MB)) * 1024 * 1024
    url_service.max_duration_sec = float(current_app.config.get("MAX_URL_VIDEO_DURATION_SECONDS", BaseConfig.MAX_URL_VIDEO_DURATION_SECONDS))
    url_service.timeout_sec = int(current_app.config.get("URL_DOWNLOAD_TIMEOUT_SECONDS", BaseConfig.URL_DOWNLOAD_TIMEOUT_SECONDS))
    url_service.min_free_disk_bytes = int(current_app.config.get("MIN_FREE_DISK_BUFFER_BYTES", BaseConfig.MIN_FREE_DISK_BUFFER_BYTES))
    if not url_service.is_valid_url(url):
        return jsonify({
            "success": False,
            "state": "IMPORT_FAILED",
            "error": "Invalid video URL. Scheme must be http/https and cannot access local or private networks."
        }), 400

    # Prevent duplicate downloads if the exact same URL was already imported and verified in this session
    user_id = current_user.id if current_user.is_authenticated else None
    existing_map = dict(session.get("imported_url_videos") or {})
    for existing_id, rec in existing_map.items():
        if rec.get("source_url") == url and rec.get("user_id") == user_id:
            rec_path = Path(rec.get("video_path", ""))
            if rec_path.is_file() and rec_path.stat().st_size > 0 and rec_path.stat().st_size <= url_service.max_size_bytes:
                public_meta = {
                    "import_id": existing_id,
                    "provider": rec.get("provider"),
                    "title": rec.get("title"),
                    "original_filename": rec.get("original_filename"),
                    "file_size_bytes": int(rec_path.stat().st_size),
                    "duration_seconds": round(float(rec.get("duration_seconds") or 0.0), 2),
                    "resolution": list(rec.get("resolution") or [0, 0]),
                    "fps": round(float(rec.get("fps") or 0.0), 2),
                    "video_codec": rec.get("video_codec") or "",
                    "audio_codec": rec.get("audio_codec") or "",
                    "has_video": bool(rec.get("has_video", True)),
                    "has_audio": bool(rec.get("has_audio", True)),
                    "is_downloaded": True,
                    "reused_existing_import": True,
                }
                logger.info(f"[URL_IMPORT_REUSED] import_id={existing_id} user_id={user_id} file={rec_path.name}")
                return jsonify({
                    "success": True,
                    "state": "IMPORT_COMPLETED",
                    "import_id": existing_id,
                    "metadata": public_meta,
                }), 200

    try:
        meta = url_service.download_video(url, require_audio=True)
        dl_path = Path(meta.downloaded_path) if meta.downloaded_path else None
        if not dl_path or not dl_path.exists() or dl_path.stat().st_size <= 0:
            raise VideoDownloadError("Downloaded video file is missing or empty after import.")

        import_id = uuid.uuid4().hex
        user_id = current_user.id if current_user.is_authenticated else None
        imported_map = dict(session.get("imported_url_videos") or {})
        # Keep session compact (cap at 5 pending unstarted imports)
        if len(imported_map) >= 5:
            oldest_key = next(iter(imported_map))
            imported_map.pop(oldest_key, None)

        imported_map[import_id] = {
            "import_id": import_id,
            "user_id": user_id,
            "source_url": url,
            "provider": meta.provider,
            "title": meta.title,
            "original_filename": meta.original_filename,
            "stored_filename": dl_path.name,
            "video_path": str(dl_path.resolve()),
            "file_size_bytes": int(meta.file_size_bytes),
            "duration_seconds": round(float(meta.duration_seconds), 2),
            "resolution": list(meta.resolution),
            "fps": round(float(meta.fps), 2),
            "video_codec": meta.video_codec,
            "audio_codec": meta.audio_codec,
            "has_video": bool(meta.details.get("has_video", True)),
            "has_audio": bool(meta.details.get("has_audio", True)),
        }
        session["imported_url_videos"] = imported_map
        session.modified = True

        public_meta = {
            "import_id": import_id,
            "provider": meta.provider,
            "title": meta.title,
            "original_filename": meta.original_filename,
            "file_size_bytes": int(meta.file_size_bytes),
            "duration_seconds": round(float(meta.duration_seconds), 2),
            "resolution": list(meta.resolution),
            "fps": round(float(meta.fps), 2),
            "video_codec": meta.video_codec,
            "audio_codec": meta.audio_codec,
            "has_video": bool(meta.details.get("has_video", True)),
            "has_audio": bool(meta.details.get("has_audio", True)),
            "is_downloaded": True,
        }
        logger.info(
            f"[URL_IMPORT_BOUND] import_id={import_id} user_id={user_id} file={dl_path.name} "
            f"bytes={meta.file_size_bytes} dur={meta.duration_seconds:.2f}s res={meta.resolution}"
        )
        return jsonify({
            "success": True,
            "state": "IMPORT_COMPLETED",
            "import_id": import_id,
            "metadata": public_meta,
        }), 200
    except SSRFSecurityError as e:
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": f"Security restriction: {str(e)}"}), 400
    except VideoSizeLimitExceededError as e:
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": str(e)}), 413
    except VideoDurationExceededError as e:
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": str(e)}), 400
    except URLVideoServiceError as e:
        logger.warning(f"URL import failed for {url}: {e}")
        return jsonify({"success": False, "state": "IMPORT_FAILED", "error": str(e)}), 400
    except Exception as e:
        logger.exception(f"Unexpected URL import failure for {url}: {e}")
        return jsonify({
            "success": False,
            "state": "IMPORT_FAILED",
            "error": "Unable to download and verify this video from the provided URL."
        }), 500


@api_bp.route("/upload", methods=["POST"])
def api_upload():
    """
    Dedicated REST endpoint for secure video upload & validation.
    Returns JSON metadata without exposing server filesystem paths.
    """
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required to upload videos."}), 401

    file = request.files.get("video")
    source_accent = request.form.get("source_accent", "universal").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", QualityProfileManager.get_default_profile_name())).strip().lower()
    email_recipient = request.form.get("email", "").strip()

    upload_service = _build_api_upload_service()

    user_id = current_user.id if current_user.is_authenticated else None
    job, error_msg = upload_service.process_and_save(
        file=file,
        user_id=user_id,
        source_accent=source_accent,
        target_language=target_language,
        email_recipient=email_recipient,
        quality_profile=quality_profile,
        expected_size=_parse_expected_upload_size(),
    )

    if error_msg:
        return jsonify({"success": False, "error": error_msg}), upload_service.last_error_code

    return jsonify({
        "success": True,
        "job_id": job.id,
        "original_filename": job.original_filename,
        "file_size_bytes": job.file_size_bytes,
        "quality_profile": job.quality_profile,
        "status": job.status,
        "created_at": job.created_at.isoformat() if job.created_at else None
    }), 201


def _get_chunk_owner_token(upload_id: Optional[str] = None) -> Optional[str]:
    hdr = (request.headers.get("X-Upload-Token") or "").strip()
    if hdr:
        return hdr
    if upload_id:
        tok_map = session.get("chunked_upload_tokens") or {}
        return tok_map.get(upload_id)
    return None


@api_bp.route("/upload/init", methods=["POST"])
def api_upload_init():
    """Initializes a resumable chunked upload session (supports up to 8 GB, bounded RAM)."""
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required to upload videos."}), 401
    if not _check_csrf_if_enabled():
        return jsonify({"success": False, "error": "Security token expired or invalid. Please refresh the page and try again."}), 403

    data = request.get_json(silent=True) or request.form
    filename = (data.get("filename") or "").strip()
    content_type = (data.get("content_type") or "").strip()
    total_size = data.get("total_size")
    chunk_size = data.get("chunk_size")
    source_language = (data.get("source_language") or "en").strip().lower()
    source_accent = (data.get("source_accent") or "universal").strip().lower()
    target_language = (data.get("target_language") or "hi").strip().lower()
    quality_profile = (data.get("quality_profile") or current_app.config.get("DUBBING_QUALITY_PROFILE", QualityProfileManager.get_default_profile_name())).strip().lower()
    email_recipient = (data.get("email") or "").strip()
    save_to_history = str(data.get("save_to_history", "true")).lower() == "true"

    is_valid, err_msg = validate_job_parameters(source_language, source_accent, target_language)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    info, err = upload_service.init_chunked_upload(
        filename=filename,
        total_size=total_size,
        content_type=content_type,
        chunk_size=chunk_size,
        user_id=user_id,
        source_accent=source_accent,
        target_language=target_language,
        quality_profile=quality_profile,
        email_recipient=email_recipient,
        save_to_history=save_to_history,
    )
    if err:
        return jsonify({"success": False, "error": err}), upload_service.last_error_code

    tok_map = dict(session.get("chunked_upload_tokens") or {})
    if len(tok_map) >= 10:
        tok_map.pop(next(iter(tok_map)), None)
    tok_map[info["upload_id"]] = info["owner_token"]
    session["chunked_upload_tokens"] = tok_map
    session.modified = True

    return jsonify({
        "success": True,
        "upload_id": info["upload_id"],
        "chunk_size": info["chunk_size"],
        "total_chunks": info["total_chunks"],
        "total_size": info["total_size"],
        "received_chunks": info["received_chunks"],
        "expires_at": info["expires_at"],
    }), 201


@api_bp.route("/upload/<upload_id>/status", methods=["GET"])
def api_upload_status(upload_id: str):
    """Returns received/missing chunk indices for safe resume after network interruption."""
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    status_info, err = upload_service.get_chunked_upload_status(
        upload_id=upload_id,
        user_id=user_id,
        owner_token=_get_chunk_owner_token(upload_id),
    )
    if err:
        return jsonify({"success": False, "error": err}), upload_service.last_error_code
    return jsonify({"success": True, "upload": status_info}), 200


@api_bp.route("/upload/<upload_id>/chunk", methods=["PUT", "POST"])
def api_upload_chunk(upload_id: str):
    """Receives a single validated chunk of a resumable upload session."""
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if not _check_csrf_if_enabled():
        return jsonify({"success": False, "error": "Security token expired or invalid. Please refresh the page and try again."}), 403

    raw_idx = request.args.get("index") or request.headers.get("X-Chunk-Index") or request.form.get("chunk_index")
    if raw_idx is None or not str(raw_idx).isdigit():
        return jsonify({"success": False, "error": "Valid non-negative chunk index is required."}), 400
    chunk_index = int(raw_idx)

    stream = request.files["chunk"].stream if "chunk" in request.files else request.stream
    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    res_info, err = upload_service.save_chunk(
        upload_id=upload_id,
        chunk_index=chunk_index,
        stream=stream,
        user_id=user_id,
        owner_token=_get_chunk_owner_token(upload_id),
    )
    if err:
        return jsonify({"success": False, "error": err}), upload_service.last_error_code
    return jsonify({"success": True, **res_info}), 200


@api_bp.route("/upload/<upload_id>/complete", methods=["POST"])
def api_upload_complete(upload_id: str):
    """Verifies all chunks, checks media integrity & 25-min limit, creates DubbingJob, and starts pipeline."""
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if not _check_csrf_if_enabled():
        return jsonify({"success": False, "error": "Security token expired or invalid. Please refresh the page and try again."}), 403

    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    job, err = upload_service.complete_chunked_upload(
        upload_id=upload_id,
        user_id=user_id,
        owner_token=_get_chunk_owner_token(upload_id),
    )
    if err:
        return jsonify({"success": False, "error": err}), upload_service.last_error_code

    tok_map = dict(session.get("chunked_upload_tokens") or {})
    if upload_id in tok_map:
        tok_map.pop(upload_id, None)
        session["chunked_upload_tokens"] = tok_map
        session.modified = True

    if not current_app.config.get("TESTING") or current_app.config.get("ENABLE_TEST_WORKER"):
        from services.job_worker import job_worker
        app_obj = current_app._get_current_object()
        job_worker.submit_job(app_obj, job.id, runner_fn=async_run_pipeline, job_label="dubbing_pipeline")

    return jsonify({
        "success": True,
        "job_id": job.id,
        "original_filename": job.original_filename,
        "file_size_bytes": job.file_size_bytes,
        "duration_seconds": job.duration_seconds,
        "quality_profile": job.quality_profile,
        "status": job.status,
        "redirect_url": f"/processing/{job.id}",
    }), 201


@api_bp.route("/upload/<upload_id>", methods=["DELETE"])
def api_upload_abort(upload_id: str):
    """Aborts an active chunked upload session and cleans up temporary files."""
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required."}), 401
    if not _check_csrf_if_enabled():
        return jsonify({"success": False, "error": "Security token expired or invalid."}), 403

    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    ok, err = upload_service.abort_chunked_upload(
        upload_id=upload_id,
        user_id=user_id,
        owner_token=_get_chunk_owner_token(upload_id),
    )
    if not ok:
        return jsonify({"success": False, "error": err}), upload_service.last_error_code

    tok_map = dict(session.get("chunked_upload_tokens") or {})
    if upload_id in tok_map:
        tok_map.pop(upload_id, None)
        session["chunked_upload_tokens"] = tok_map
        session.modified = True

    return jsonify({"success": True, "message": "Upload session aborted and cleaned up."}), 200


@api_bp.route("/jobs", methods=["POST"])
def create_job():
    """
    Accepts video upload (file or URL) and initiates the real AI dubbing pipeline.
    """
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required to upload videos."}), 401

    source_language = request.form.get("source_language", "en").strip().lower()
    source_accent = request.form.get("source_accent", "universal").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", QualityProfileManager.get_default_profile_name())).strip().lower()
    email_recipient = request.form.get("email", "").strip()
    save_to_history = request.form.get("save_to_history", "true").lower() == "true"
    input_mode = request.form.get("input_mode", "").strip().lower()
    video_url = request.form.get("video_url", "").strip()
    file = request.files.get("video")

    # Validate language parameters
    is_valid, err_msg = validate_job_parameters(source_language, source_accent, target_language)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    # Validate quality profile
    try:
        profile_cfg = QualityProfileManager.get_profile(quality_profile)
        effective_profile = profile_cfg.name
    except InvalidQualityProfileError as e:
        return jsonify({"success": False, "error": str(e)}), 400

    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)

    is_url_mode = (input_mode == "url") or (not input_mode and video_url and (not file or not file.filename))
    is_file_mode = (input_mode == "file") or (not input_mode and file and file.filename)

    # 1. Handle URL input if in URL mode
    if is_url_mode:
        if not video_url:
            return jsonify({"success": False, "error": "Please enter a valid video URL."}), 400

        url_service = URLVideoService(target_folder=upload_folder)
        url_service.max_size_bytes = int(current_app.config.get("MAX_URL_VIDEO_SIZE_MB", BaseConfig.MAX_URL_VIDEO_SIZE_MB)) * 1024 * 1024
        url_service.max_duration_sec = float(current_app.config.get("MAX_URL_VIDEO_DURATION_SECONDS", BaseConfig.MAX_URL_VIDEO_DURATION_SECONDS))
        url_service.timeout_sec = int(current_app.config.get("URL_DOWNLOAD_TIMEOUT_SECONDS", BaseConfig.URL_DOWNLOAD_TIMEOUT_SECONDS))
        url_service.min_free_disk_bytes = int(current_app.config.get("MIN_FREE_DISK_BUFFER_BYTES", BaseConfig.MIN_FREE_DISK_BUFFER_BYTES))
        if not url_service.is_valid_url(video_url):
            return jsonify({
                "success": False,
                "error": "Invalid video URL provided. Scheme must be http or https and cannot access private/local networks."
            }), 400

        try:
            url_meta = url_service.download_video(video_url)
            user_id = current_user.id if current_user.is_authenticated else None
            job = DubbingJob(
                user_id=user_id,
                input_type="url",
                source_url=video_url,
                original_filename=url_meta.original_filename,
                stored_filename=Path(url_meta.downloaded_path).name,
                video_path=url_meta.downloaded_path,
                file_size_bytes=url_meta.file_size_bytes,
                duration_seconds=url_meta.duration_seconds,
                source_language=source_language,
                source_accent=source_accent,
                target_language=target_language,
                quality_profile=effective_profile,
                save_to_history=save_to_history,
                email_recipient=email_recipient
            )
            # Store URL source telemetry
            parsed_domain = ""
            try:
                from urllib.parse import urlparse
                parsed_domain = urlparse(video_url).netloc
            except Exception:
                pass

            job.set_processing_metadata({
                "source_type": "url",
                "source_provider": url_meta.provider,
                "source_url_domain": parsed_domain,
                "original_filename": url_meta.original_filename,
                "downloaded_filename": Path(url_meta.downloaded_path).name,
                "source_duration": url_meta.duration_seconds,
                "source_resolution": list(url_meta.resolution)
            })
            db.session.add(job)
            db.session.commit()
            db.session.add(JobStepLog(
                job_id=job.id,
                step_name="Video Ingestion",
                status="completed",
                message=f"Downloaded and validated URL video ({url_meta.file_size_bytes / (1024*1024):.2f} MB, {url_meta.duration_seconds:.1f}s)."
            ))
            db.session.commit()
        except SSRFSecurityError as e:
            return jsonify({"success": False, "error": f"Security restriction: {str(e)}"}), 400
        except VideoSizeLimitExceededError as e:
            return jsonify({"success": False, "error": str(e)}), 413
        except VideoDurationExceededError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except URLVideoServiceError as e:
            logger.warning(f"URL video download failed for {video_url}: {e}")
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            logger.warning(f"URL video download unexpected failure for {video_url}: {e}")
            return jsonify({
                "success": False,
                "error": "Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."
            }), 400

    # 2. Handle File Upload using VideoUploadService
    elif is_file_mode:
        if not file or not file.filename:
            return jsonify({"success": False, "error": "Please provide a valid video file."}), 400

        upload_service = _build_api_upload_service()
        user_id = current_user.id if current_user.is_authenticated else None
        job, error_msg = upload_service.process_and_save(
            file=file,
            user_id=user_id,
            source_accent=source_accent,
            target_language=target_language,
            email_recipient=email_recipient,
            quality_profile=effective_profile,
            expected_size=_parse_expected_upload_size(),
        )
        if error_msg:
            return jsonify({"success": False, "error": error_msg}), upload_service.last_error_code
        job.save_to_history = save_to_history
        db.session.commit()

    else:
        return jsonify({"success": False, "error": "Please provide either a video file upload or a video URL."}), 400

    logger.info(f"Created DubbingJob ID: {job.id} (Input: {job.input_type}, Target: {target_language}, Profile: {job.quality_profile})")

    # Launch AI Pipeline on bounded worker pool with GPU execution lock
    if not current_app.config.get("TESTING") or current_app.config.get("ENABLE_TEST_WORKER"):
        from services.job_worker import job_worker
        app_obj = current_app._get_current_object()
        job_worker.submit_job(
            app_obj,
            job.id,
            runner_fn=async_run_pipeline,
            job_label="dubbing_pipeline"
        )

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "AI Video Dubbing pipeline initiated.",
        "job": job.to_dict()
    }), 201


@api_bp.route("/jobs/<job_id>/status", methods=["GET"])
def get_job_status(job_id: str):
    """Returns real-time progress, status, and download links for the job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job."}), 403

    job_dict = job.to_dict()
    job_dict["stage_snapshot"] = compute_stage_snapshot(job)
    return jsonify({
        "success": True,
        "job": job_dict
    })


@api_bp.route("/jobs/<job_id>/logs", methods=["GET"])
def get_job_logs(job_id: str):
    """Returns live step logs for execution traceability."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job logs."}), 403

    logs = JobStepLog.query.filter_by(job_id=job_id).order_by(JobStepLog.timestamp.asc()).all()
    return jsonify({
        "success": True,
        "logs": [l.to_dict() for l in logs]
    })


@api_bp.route("/jobs/<job_id>", methods=["DELETE"])
def delete_job(job_id: str):
    """Deletes a job and its associated temp/output files."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized to delete this job."}), 403

    cleanup_temp_files(
        job.video_path,
        job.extracted_audio_path,
        job.synthesized_audio_path,
        job.aligned_audio_path,
        job.output_video_path
    )

    db.session.delete(job)
    db.session.commit()
    logger.info(f"Deleted Job ID: {job_id}")

    return jsonify({"success": True, "message": f"Job {job_id} deleted successfully."})


def async_run_lipsync(app, job_id: str) -> bool:
    """Executes Stage 10 lip sync within Flask application context inside the bounded worker."""
    with app.app_context():
        orchestrator = PipelineOrchestrator(app)
        return bool(orchestrator.run_lipsync(job_id))


@api_bp.route("/jobs/<job_id>/lipsync", methods=["POST"])
def trigger_lipsync(job_id: str):
    """
    Triggers Stage 10: Audio-Video Merging & Lip Synchronization (Wav2Lip / Fallback)
    for a job that has completed audio alignment and verification.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job."}), 403

    if not job.aligned_audio_path or not os.path.exists(job.aligned_audio_path):
        return jsonify({
            "success": False,
            "error": "Master aligned audio is not yet generated or verified for this job."
        }), 400

    from services.job_worker import job_worker
    app_obj = current_app._get_current_object()
    job_worker.submit_job(
        app_obj,
        job.id,
        runner_fn=async_run_lipsync,
        job_label="lipsync"
    )

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "Lip synchronization initiated.",
        "status": job.status
    }), 202


@api_bp.route("/lipsync/environment", methods=["GET"])
def get_lipsync_environment():
    """
    Returns diagnostic inspection of PyTorch, CUDA, FFmpeg, and Wav2Lip checkpoint status.
    Never downloads arbitrary weights files.
    """
    from services.lipsync_service import LipSyncService
    lipsync = LipSyncService()
    env_status = lipsync.check_environment_compatibility()
    return jsonify({
        "success": True,
        "environment": env_status.to_dict()
    })


from services.incremental_pipeline_orchestrator import (
    IncrementalPipelineOrchestrator,
    PipelineEventBroker,
    PipelineEventType
)
from flask import Response
import json


def async_run_incremental_pipeline(app, job_id: str) -> bool:
    """Executes the incremental pipeline within Flask app context inside the bounded worker."""
    with app.app_context():
        orchestrator = IncrementalPipelineOrchestrator(app)
        return bool(orchestrator.run_incremental_pipeline(job_id))


@api_bp.route("/jobs/incremental", methods=["POST"])
def create_incremental_job():
    """
    Initiates the live/incremental progressive dubbing pipeline.
    Segments are processed through ASR -> NMT -> TTS -> Alignment -> Assembly -> Wav2Lip on the fly.
    """
    if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
        return jsonify({"success": False, "error": "Authentication required to upload videos."}), 401

    source_language = request.form.get("source_language", "en").strip().lower()
    source_accent = request.form.get("source_accent", "universal").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", QualityProfileManager.get_default_profile_name())).strip().lower()
    save_to_history = request.form.get("save_to_history", "true").lower() == "true"
    email_recipient = request.form.get("email", "").strip()

    is_valid, err_msg = validate_job_parameters(source_language, source_accent, target_language)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    if "video" not in request.files:
        return jsonify({"success": False, "error": "Video file upload is required for incremental dubbing."}), 400

    file = request.files["video"]
    upload_service = _build_api_upload_service()
    user_id = current_user.id if current_user.is_authenticated else None
    job, error_msg = upload_service.process_and_save(
        file=file,
        user_id=user_id,
        source_accent=source_accent,
        target_language=target_language,
        email_recipient=email_recipient,
        quality_profile=quality_profile,
        expected_size=_parse_expected_upload_size(),
    )
    if error_msg:
        return jsonify({"success": False, "error": error_msg}), upload_service.last_error_code

    job.save_to_history = save_to_history
    db.session.commit()

    logger.info(f"Created Incremental DubbingJob ID: {job.id} (Target: {target_language})")

    # Launch Incremental Pipeline on bounded worker pool
    if not current_app.config.get("TESTING") or current_app.config.get("ENABLE_TEST_WORKER"):
        from services.job_worker import job_worker
        app_obj = current_app._get_current_object()
        job_worker.submit_job(
            app_obj,
            job.id,
            runner_fn=async_run_incremental_pipeline,
            job_label="incremental_pipeline"
        )

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "Incremental live dubbing pipeline initiated.",
        "mode": "incremental",
        "events_url": f"/api/jobs/{job.id}/events",
        "job": job.to_dict()
    }), 201


@api_bp.route("/jobs/<job_id>/events", methods=["GET"])
def stream_job_events(job_id: str):
    """
    SSE (Server-Sent Events) endpoint streaming real-time segment-by-segment progress events.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job events."}), 403

    def _event_generator():
        q = PipelineEventBroker.subscribe(job_id)
        try:
            while True:
                try:
                    event = q.get(timeout=20)
                    yield f"data: {json.dumps(event.to_dict())}\n\n"
                    if event.event_type in (PipelineEventType.FINAL_VIDEO_READY, PipelineEventType.PIPELINE_ERROR):
                        break
                except queue.Empty:
                    # Heartbeat comment to keep connection alive
                    yield ": keepalive\n\n"
        finally:
            PipelineEventBroker.unsubscribe(job_id, q)

    return Response(
        _event_generator(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


@api_bp.route("/jobs/<job_id>/incremental_status", methods=["GET"])
def get_incremental_status(job_id: str):
    """
    Polling-based status endpoint returning latest job status and all granular segment events.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job status."}), 403

    history = PipelineEventBroker.get_history(job_id)
    job_dict = job.to_dict()
    if job.status not in ("completed", "COMPLETED", "failed", "FAILED"):
        try:
            from services.device_manager import device_manager
            live_telemetry = device_manager.get_telemetry_snapshot()
            if not isinstance(job_dict.get("processing_metadata"), dict):
                job_dict["processing_metadata"] = {}
            job_dict["processing_metadata"]["gpu_telemetry"] = live_telemetry
        except Exception:
            pass

    return jsonify({
        "success": True,
        "job": job_dict,
        "events": history
    })


# ==============================================================================
# Custom Dictionary API Endpoints
# ==============================================================================

@api_bp.route("/dictionary", methods=["GET"])
def get_dictionary_entries():
    """Returns custom dictionary entries with optional filters."""
    target_lang = request.args.get("target_language") or request.args.get("language")
    category = request.args.get("category")
    search = request.args.get("search") or request.args.get("q")
    enabled_only = request.args.get("enabled_only", "false").lower() in ("true", "1", "yes")
    user_id = current_user.id if current_user.is_authenticated else None

    # Seed default terms if database is empty
    custom_dictionary_service.seed_default_terms_if_empty(user_id=user_id)

    entries = custom_dictionary_service.get_entries(
        user_id=user_id,
        target_language=target_lang,
        category=category,
        search=search,
        enabled_only=enabled_only
    )
    return jsonify({
        "success": True,
        "count": len(entries),
        "entries": [e.to_dict() for e in entries]
    })


@api_bp.route("/dictionary", methods=["POST"])
def create_dictionary_entry():
    """Adds a new custom dictionary entry."""
    data = request.get_json(silent=True) or request.form
    src = (data.get("source_term") or "").strip()
    rep = (data.get("replacement_term") or "").strip()
    target_lang = (data.get("target_language") or "all").strip()
    case_sens = bool(data.get("case_sensitive", False))
    cat = (data.get("category") or "general").strip()
    enabled = bool(data.get("enabled", True))
    user_id = current_user.id if current_user.is_authenticated else None

    try:
        entry = custom_dictionary_service.add_entry(
            source_term=src,
            replacement_term=rep,
            target_language=target_lang,
            user_id=user_id,
            case_sensitive=case_sens,
            category=cat,
            enabled=enabled
        )
        return jsonify({
            "success": True,
            "message": f"Added dictionary entry for '{src}' -> '{rep}'",
            "entry": entry.to_dict()
        }), 201
    except CustomDictionaryValidationError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception:
        logger.exception("Error creating dictionary entry")
        return jsonify({"success": False, "error": "Unable to save dictionary entry right now. Please try again."}), 500


@api_bp.route("/dictionary/<int:entry_id>", methods=["PUT", "PATCH"])
def update_dictionary_entry(entry_id: int):
    """Updates an existing custom dictionary entry."""
    data = request.get_json(silent=True) or request.form
    user_id = current_user.id if current_user.is_authenticated else None

    try:
        entry = custom_dictionary_service.update_entry(
            entry_id=entry_id,
            source_term=data.get("source_term"),
            replacement_term=data.get("replacement_term"),
            target_language=data.get("target_language"),
            case_sensitive=data.get("case_sensitive"),
            category=data.get("category"),
            enabled=data.get("enabled"),
            user_id=user_id
        )
        return jsonify({
            "success": True,
            "message": "Dictionary entry updated successfully.",
            "entry": entry.to_dict()
        })
    except CustomDictionaryValidationError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception:
        logger.exception("Error updating dictionary entry")
        return jsonify({"success": False, "error": "Unable to update dictionary entry right now. Please try again."}), 500


@api_bp.route("/dictionary/<int:entry_id>", methods=["DELETE"])
def delete_dictionary_entry(entry_id: int):
    """Deletes a custom dictionary entry."""
    user_id = current_user.id if current_user.is_authenticated else None
    deleted = custom_dictionary_service.delete_entry(entry_id=entry_id, user_id=user_id)
    if not deleted:
        return jsonify({"success": False, "error": "Dictionary entry not found or unauthorized."}), 404
    return jsonify({"success": True, "message": "Dictionary entry deleted successfully."})


@api_bp.route("/dictionary/import", methods=["POST"])
def import_dictionary_csv():
    """Imports dictionary terms from an uploaded CSV file or text payload."""
    user_id = current_user.id if current_user.is_authenticated else None
    csv_text = ""

    if "file" in request.files:
        uploaded = request.files["file"]
        if uploaded and uploaded.filename:
            csv_text = uploaded.read().decode("utf-8", errors="replace")
    elif request.is_json:
        data = request.get_json(silent=True) or {}
        csv_text = data.get("csv_content", "")
    elif request.form.get("csv_content"):
        csv_text = request.form.get("csv_content", "")

    if not csv_text.strip():
        return jsonify({"success": False, "error": "No CSV content or file provided."}), 400

    result = custom_dictionary_service.import_from_csv(csv_content=csv_text, user_id=user_id)
    return jsonify({
        "success": True,
        "imported_count": result["imported_count"],
        "skipped_count": result["skipped_count"],
        "errors": result["errors"]
    })


@api_bp.route("/dictionary/export", methods=["GET"])
def export_dictionary_csv():
    """Exports custom dictionary entries as downloadable CSV."""
    user_id = current_user.id if current_user.is_authenticated else None
    target_lang = request.args.get("target_language")
    csv_str = custom_dictionary_service.export_to_csv(user_id=user_id, target_language=target_lang)

    return Response(
        csv_str,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=dubsync_custom_dictionary.csv",
            "Content-Type": "text/csv; charset=utf-8"
        }
    )


# ==============================================================================
# Segments & Manifest API Endpoints
# ==============================================================================

@api_bp.route("/jobs/<job_id>/segments", methods=["GET"])
def get_job_segments(job_id: str):
    """Returns the segmented outputs metadata and download URLs for a job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job segments."}), 403

    segments = job.get_segments()
    return jsonify({
        "success": True,
        "job_id": job.id,
        "duration_seconds": job.duration_seconds,
        "is_segmented": job.is_segmented,
        "segment_count": job.segment_count or len(segments),
        "completed_segments": job.completed_segments,
        "segments": segments,
        "complete_download_url": f"/api/jobs/{job.id}/download/complete" if job.status in ("completed", "COMPLETED") else None
    })


@api_bp.route("/jobs/<job_id>/manifest", methods=["GET"])
def get_job_manifest(job_id: str):
    """Returns manifest.json content for a completed job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job manifest."}), 403

    output_root = Path(current_app.config.get("OUTPUT_FOLDER", "outputs"))
    manifest_path = job.output_manifest_path or str(output_root / job.id / "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            return jsonify({"success": True, "manifest": manifest_data})
        except Exception:
            logger.exception("Failed to parse manifest JSON for job %s", job_id)
            return jsonify({"success": False, "error": "Unable to read video output manifest right now."}), 500

    # Build fallback manifest representation from job record
    return jsonify({
        "success": True,
        "manifest": {
            "job_id": job.id,
            "source_duration": job.duration_seconds,
            "segment_count": job.segment_count,
            "segments": job.get_segments(),
            "complete_video": "dubbed_complete.mp4"
        }
    })


@api_bp.route("/jobs/<job_id>/segments/<int:part_index>/download", methods=["GET"])
def download_job_segment(job_id: str, part_index: int):
    """Downloads a specific output segment (e.g. dubbed_part_01.mp4)."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized download access."}), 403

    part_filename = f"dubbed_part_{part_index:02d}.mp4"
    output_root = Path(current_app.config.get("OUTPUT_FOLDER", "outputs"))
    part_path = output_root / job.id / part_filename

    # Also check if it was single segment fallback
    if not part_path.exists():
        if part_index == 1 and job.output_video_path and os.path.exists(job.output_video_path):
            part_path = Path(job.output_video_path)
        else:
            return jsonify({"success": False, "error": f"Segment part {part_index} not found on server."}), 404

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(part_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Part{part_index:02d}.mp4"
    )


@api_bp.route("/jobs/<job_id>/download/complete", methods=["GET"])
def download_complete_job_video(job_id: str):
    """Downloads the combined complete dubbed video."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized download access."}), 403

    output_root = Path(current_app.config.get("OUTPUT_FOLDER", "outputs"))
    complete_path = output_root / job.id / "dubbed_complete.mp4"
    if not complete_path.exists():
        if job.output_video_path and os.path.exists(job.output_video_path):
            complete_path = Path(job.output_video_path)
        else:
            return jsonify({"success": False, "error": "Complete video file not found on server."}), 404

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(complete_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Complete.mp4"
    )


@api_bp.route("/voice-engine/health", methods=["GET"])
def voice_engine_health():
    """Returns read-only health of active voice engine & persistent IndicF5 worker (no secrets/paths)."""
    enabled = bool(current_app.config.get("DUBSYNC_INDICF5_ENABLED", False))
    worker_url = current_app.config.get("INDICF5_WORKER_URL", "http://127.0.0.1:5055")
    profile = current_app.config.get("INDICF5_QUALITY_PROFILE", "balanced")
    payload = {
        "success": True,
        "indicf5_enabled": enabled,
        "active_default_provider": "indicf5" if enabled else current_app.config.get("TTS_PROVIDER", "indic_tts"),
        "supported_target_languages": ["hi", "kn"],
        "quality_profile": profile,
        "approved_profiles": ["balanced", "high", "max_quality"],
        "worker_status": "DISABLED_BY_FLAG" if not enabled else "UNKNOWN",
        "worker": None,
    }
    if enabled:
        try:
            from services.tts.providers.indicf5_provider import IndicF5TTSProvider
            prov = IndicF5TTSProvider(worker_url=worker_url, quality_profile=profile)
            h = prov.get_worker_health(timeout=2.5)
            payload["worker_status"] = h.get("state", "UNKNOWN")
            # Expose only safe non-secret operational fields
            gpu = h.get("gpu") or {}
            payload["worker"] = {
                "state": h.get("state"),
                "model_loaded": bool(h.get("model_loaded", False)),
                "queue_depth": h.get("queue_depth", 0),
                "cached_speakers_count": len(h.get("cached_speakers") or []),
                "thermal_halted": bool(h.get("thermal_halted", False)),
                "gpu_temp_c": gpu.get("temp_c"),
                "torch_alloc_mb": gpu.get("torch_alloc_mb"),
                "torch_reserved_mb": gpu.get("torch_reserved_mb"),
                "counters": h.get("counters"),
            }
        except Exception as exc:
            payload["worker_status"] = "OFFLINE"
            payload["worker"] = {"state": "OFFLINE", "error": type(exc).__name__}
    return jsonify(payload)




