import hmac
import os
from pathlib import Path
from flask import Blueprint, render_template, abort, send_file, redirect, url_for, flash, request, jsonify, current_app, session
from flask_login import current_user, login_required
from config import BaseConfig
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.upload_service import VideoUploadService, format_size_limit
from services.url_video_service import (
    URLVideoService,
    URLVideoServiceError,
    SSRFSecurityError,
    UnsupportedURLError,
    VideoDurationExceededError,
    VideoSizeLimitExceededError
)
from services.quality_profile import QualityProfileManager
from utils.validators import validate_video_duration
from utils.logger import logger

dubbing_bp = Blueprint("dubbing", __name__)


def verify_job_authorization(job: DubbingJob) -> bool:
    """
    Ensures the requesting user has permission to access the job.
    If the job belongs to a user, the current_user must be authenticated and match user_id.
    """
    if job.user_id is not None:
        if not current_user.is_authenticated or current_user.id != job.user_id:
            return False
    return True


@dubbing_bp.route("/new", methods=["GET", "POST"])
@dubbing_bp.route("/upload", methods=["GET", "POST"])
def upload_page():
    """Renders the New Dubbing / Upload page and handles video submissions (File or URL)."""
    if request.method == "POST":
        input_mode = request.form.get("input_mode", "").strip().lower()
        file = request.files.get("video")
        video_url = request.form.get("video_url", "").strip()
        source_language = request.form.get("source_language", "en").strip().lower()
        source_accent = request.form.get("source_accent", "universal").strip().lower()
        target_language = request.form.get("target_language", "hi").strip().lower()
        quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", QualityProfileManager.get_default_profile_name())).strip().lower()
        email_recipient = request.form.get("email", "").strip()

        is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json

        if current_app.config.get("REQUIRE_UPLOAD_AUTH", False) and not current_user.is_authenticated:
            auth_err = "Authentication required to upload videos."
            if is_ajax:
                return jsonify({"success": False, "error": auth_err}), 401
            flash(auth_err, "warning")
            return redirect(url_for("auth.login"))

        if current_app.config.get("WTF_CSRF_ENABLED", True) and not current_app.config.get("TESTING", False):
            expected_csrf = session.get("_csrf_token") or ""
            submitted_csrf = (request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or "").strip()
            if not expected_csrf or not submitted_csrf or not hmac.compare_digest(str(expected_csrf), str(submitted_csrf)):
                csrf_err = "Security token expired or invalid (CSRF check failed). Please refresh the page and try again."
                if is_ajax:
                    return jsonify({"success": False, "error": csrf_err}), 403
                flash(csrf_err, "danger")
                return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 403

        if source_language != "en":
            error_msg = "Only English source videos are supported. English speech was not detected or specified."
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), 400
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 400

        if target_language not in ("hi", "kn"):
            error_msg = f"Unsupported target language '{target_language}'. Only Hindi ('hi') and Kannada ('kn') are supported."
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), 400
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 400

        job = None
        error_msg = None
        error_status = 400
        user_id = current_user.id if current_user.is_authenticated else None

        # Determine effective mode
        is_url_mode = (input_mode == "url") or (not input_mode and video_url and (not file or not file.filename))
        is_file_mode = (input_mode == "file") or (not input_mode and file and file.filename)

        # 1. Handle URL Import (prefer pre-downloaded, verified session import_id)
        if is_url_mode:
            import_id = (request.form.get("import_id") or "").strip()
            imported_map = dict(session.get("imported_url_videos") or {})
            if import_id:
                rec = imported_map.get(import_id)
                if not rec:
                    error_msg = "Imported video session expired or was not found. Please import the video URL again."
                elif rec.get("user_id") is not None and rec.get("user_id") != user_id:
                    error_msg = "You do not have permission to use this imported video."
                    error_status = 403
                else:
                    upload_root = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
                    rec_path = Path(rec.get("video_path", "")).resolve()
                    max_allowed_bytes = int(current_app.config.get("MAX_URL_VIDEO_SIZE_MB", BaseConfig.MAX_URL_VIDEO_SIZE_MB)) * 1024 * 1024
                    max_allowed_dur = float(current_app.config.get("MAX_URL_VIDEO_DURATION_SECONDS", BaseConfig.MAX_URL_VIDEO_DURATION_SECONDS))
                    try:
                        in_upload_root = rec_path.is_relative_to(upload_root)
                    except AttributeError:
                        in_upload_root = str(rec_path).startswith(str(upload_root))

                    if not in_upload_root or not rec_path.is_file() or rec_path.stat().st_size <= 0:
                        error_msg = "The imported video file is no longer available on disk. Please import the URL again."
                    else:
                        actual_size = int(rec_path.stat().st_size)
                        rec_dur = float(rec.get("duration_seconds") or 0.0)
                        is_dur_ok, dur_err = validate_video_duration(rec_dur, max_allowed_dur)
                        if actual_size > max_allowed_bytes:
                            error_msg = f"File size ({format_size_limit(actual_size)}) exceeds the maximum allowed limit of {format_size_limit(max_allowed_bytes)}."
                            error_status = 413
                        elif not is_dur_ok:
                            error_msg = dur_err
                            error_status = 400
                        else:
                            parsed_domain = ""
                            try:
                                from urllib.parse import urlparse
                                parsed_domain = urlparse(rec.get("source_url") or video_url).netloc
                            except Exception:
                                pass
                            job = DubbingJob(
                                user_id=user_id,
                                input_type="url",
                                source_url=rec.get("source_url") or video_url,
                                original_filename=rec.get("original_filename") or rec_path.name,
                                stored_filename=rec.get("stored_filename") or rec_path.name,
                                video_path=str(rec_path),
                                file_size_bytes=actual_size,
                                duration_seconds=rec_dur,
                                source_language=source_language,
                                source_accent=source_accent,
                                target_language=target_language,
                                quality_profile=quality_profile,
                                save_to_history=True,
                                email_recipient=email_recipient
                            )
                            job.set_processing_metadata({
                                "source_type": "url",
                                "source_provider": rec.get("provider"),
                                "source_url_domain": parsed_domain,
                                "original_filename": rec.get("original_filename"),
                                "downloaded_filename": rec.get("stored_filename"),
                                "source_duration": rec_dur,
                                "source_resolution": rec.get("resolution"),
                                "video_codec": rec.get("video_codec"),
                                "audio_codec": rec.get("audio_codec"),
                                "import_id": import_id,
                                "verified_has_audio": True,
                                "verified_has_video": True,
                            })
                            db.session.add(job)
                            db.session.commit()
                            db.session.add(JobStepLog(
                                job_id=job.id,
                                step_name="Video Ingestion",
                                status="completed",
                                message=f"Imported and validated URL video ({actual_size / (1024*1024):.2f} MB, {rec_dur:.1f}s)."
                            ))
                            db.session.commit()
                            imported_map.pop(import_id, None)
                            session["imported_url_videos"] = imported_map
                            session.modified = True
            elif not video_url:
                error_msg = "Please enter a valid video URL to import."
            else:
                url_service = URLVideoService(target_folder=current_app.config["UPLOAD_FOLDER"])
                url_service.max_size_bytes = int(current_app.config.get("MAX_URL_VIDEO_SIZE_MB", BaseConfig.MAX_URL_VIDEO_SIZE_MB)) * 1024 * 1024
                url_service.max_duration_sec = float(current_app.config.get("MAX_URL_VIDEO_DURATION_SECONDS", BaseConfig.MAX_URL_VIDEO_DURATION_SECONDS))
                url_service.timeout_sec = int(current_app.config.get("URL_DOWNLOAD_TIMEOUT_SECONDS", BaseConfig.URL_DOWNLOAD_TIMEOUT_SECONDS))
                url_service.min_free_disk_bytes = int(current_app.config.get("MIN_FREE_DISK_BUFFER_BYTES", BaseConfig.MIN_FREE_DISK_BUFFER_BYTES))
                if not url_service.is_valid_url(video_url):
                    error_msg = "Invalid video URL provided. Scheme must be http or https and cannot access private/local networks."
                else:
                    try:
                        url_meta = url_service.download_video(video_url)
                        parsed_domain = ""
                        try:
                            from urllib.parse import urlparse
                            parsed_domain = urlparse(video_url).netloc
                        except Exception:
                            pass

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
                            quality_profile=quality_profile,
                            save_to_history=True,
                            email_recipient=email_recipient
                        )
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
                        error_msg = f"Security restriction: {str(e)}"
                    except VideoSizeLimitExceededError as e:
                        error_msg = str(e)
                        error_status = 413
                    except VideoDurationExceededError as e:
                        error_msg = str(e)
                    except URLVideoServiceError as e:
                        logger.warning(f"URL video download failed on upload page for {video_url}: {e}")
                        error_msg = str(e)
                    except Exception as e:
                        logger.warning(f"URL video download unexpected failure on upload page for {video_url}: {e}")
                        error_msg = "Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."

        # 2. Handle File Upload
        elif is_file_mode:
            if not file or not file.filename:
                error_msg = "Please select a valid video file to upload."
            else:
                expected_size = None
                raw_exp_size = (request.headers.get("X-Upload-File-Size") or "").strip()
                if raw_exp_size.isdigit() and int(raw_exp_size) > 0:
                    expected_size = int(raw_exp_size)

                upload_service = VideoUploadService(
                    upload_folder=current_app.config["UPLOAD_FOLDER"],
                    max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", BaseConfig.MAX_CONTENT_LENGTH),
                    max_duration_seconds=current_app.config.get("MAX_VIDEO_DURATION_SECONDS", BaseConfig.MAX_VIDEO_DURATION_SECONDS),
                    chunk_size=current_app.config.get("UPLOAD_CHUNK_SIZE", BaseConfig.UPLOAD_CHUNK_SIZE),
                    min_free_disk_bytes=current_app.config.get("MIN_FREE_DISK_BUFFER_BYTES", BaseConfig.MIN_FREE_DISK_BUFFER_BYTES),
                    strict_media_validation=bool(
                        current_app.config.get("STRICT_MEDIA_VALIDATION", not current_app.config.get("TESTING", False))
                    ),
                )
                job, error_msg = upload_service.process_and_save(
                    file=file,
                    user_id=user_id,
                    source_accent=source_accent,
                    target_language=target_language,
                    email_recipient=email_recipient,
                    quality_profile=quality_profile,
                    expected_size=expected_size,
                )
                if error_msg:
                    error_status = upload_service.last_error_code
        else:
            error_msg = "Please select a video file or enter a video URL."

        if error_msg:
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), error_status
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), error_status

        # Launch bounded background pipeline worker (skip in unit test environments)
        if not current_app.config.get("TESTING"):
            from routes.api_routes import async_run_pipeline
            from services.job_worker import job_worker
            app_obj = current_app._get_current_object()
            job_worker.submit_job(
                app_obj,
                job.id,
                runner_fn=async_run_pipeline,
                job_label="dubbing_pipeline"
            )

        if is_ajax:
            return jsonify({
                "success": True,
                "job_id": job.id,
                "original_filename": job.original_filename,
                "status": job.status,
                "redirect_url": url_for("dubbing.processing_page", job_id=job.id)
            }), 201

        flash(f"Video '{job.original_filename}' submitted! Dubbing pipeline started.", "success")
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    profiles = QualityProfileManager.list_profiles()
    default_profile = QualityProfileManager.get_default_profile_name()
    return render_template("upload.html", profiles=profiles, default_profile=default_profile)


@dubbing_bp.route("/processing/<job_id>")
def processing_page(job_id: str):
    """Renders the real-time processing dashboard for an active or completed dubbing job."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this dubbing job.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    from routes.api_routes import compute_stage_snapshot
    step_logs = JobStepLog.query.filter_by(job_id=job_id).order_by(JobStepLog.timestamp.asc()).all()
    stage_snapshot = compute_stage_snapshot(job, step_logs)
    quality_cfg = QualityProfileManager.get_profile(job.quality_profile)
    dur_total = int(round(float(job.duration_seconds or 0.0)))
    duration_mmss = f"{dur_total // 60:02d}:{dur_total % 60:02d}" if dur_total > 0 else "—"
    has_output_video = bool(
        job.output_video_path and os.path.isfile(job.output_video_path) and os.path.getsize(job.output_video_path) > 0
    )
    return render_template(
        "processing.html",
        job=job,
        logs=step_logs,
        stage_snapshot=stage_snapshot,
        duration_mmss=duration_mmss,
        quality_config=quality_cfg,
        has_output_video=has_output_video,
    )


def _format_part_duration(seconds: float) -> str:
    """Formats a duration in seconds as clean customer-facing minutes or seconds."""
    secs = float(seconds or 0.0)
    if secs >= 60.0:
        mins = secs / 60.0
        if abs(mins - round(mins)) < 0.05:
            m_int = int(round(mins))
            return f"{m_int} minute{'s' if m_int != 1 else ''}"
        return f"{mins:.1f} minutes"
    return f"{secs:.1f} seconds"


@dubbing_bp.route("/result/<job_id>")
def result_page(job_id: str):
    """Renders the final result preview and download page for a completed dubbing job."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this dubbing job result.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    # If job is still processing, redirect to processing page
    if job.status not in ("completed", "COMPLETED", "failed", "FAILED"):
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    meta = job.get_processing_metadata()
    quality_cfg = QualityProfileManager.get_profile(job.quality_profile)

    validated_parts = []
    raw_segments = job.get_segments() or []
    out_base = Path(current_app.config.get("OUTPUT_FOLDER", "outputs")) / job.id

    for seg in raw_segments:
        p_idx = int(seg.get("part", len(validated_parts) + 1))
        p_file = seg.get("file") or f"dubbed_part_{p_idx:02d}.mp4"
        candidate = out_base / p_file
        if not candidate.exists():
            candidate = Path("outputs") / job.id / p_file
        if not candidate.exists() and len(raw_segments) == 1 and p_idx == 1 and job.output_video_path:
            candidate = Path(job.output_video_path)

        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0 and seg.get("validation_status", "PASSED") != "FAILED":
            seg_item = dict(seg)
            seg_item["part"] = p_idx
            seg_item["duration_label"] = _format_part_duration(seg.get("duration", 0.0))
            seg_item["size_mb"] = round(candidate.stat().st_size / (1024 * 1024), 2)
            validated_parts.append(seg_item)

    if not validated_parts and job.output_video_path and os.path.exists(job.output_video_path) and os.path.getsize(job.output_video_path) > 0:
        validated_parts.append({
            "part": 1,
            "start": 0.0,
            "end": round(float(job.duration_seconds or 0.0), 2),
            "duration": round(float(job.duration_seconds or 0.0), 2),
            "duration_label": _format_part_duration(job.duration_seconds or 0.0),
            "file": Path(job.output_video_path).name,
            "validation_status": "PASSED",
            "size_mb": round(os.path.getsize(job.output_video_path) / (1024 * 1024), 2),
        })

    total_duration_label = _format_part_duration(job.duration_seconds or 0.0) if job.duration_seconds else "—"
    has_output_video = bool(
        job.output_video_path and os.path.isfile(job.output_video_path) and os.path.getsize(job.output_video_path) > 0
    )
    has_original_video = bool(
        job.video_path and os.path.isfile(job.video_path) and os.path.getsize(job.video_path) > 0
    )
    return render_template(
        "result.html",
        job=job,
        meta=meta,
        quality_config=quality_cfg,
        validated_parts=validated_parts,
        total_duration_label=total_duration_label,
        has_output_video=has_output_video,
        has_original_video=has_original_video,
    )


@dubbing_bp.route("/jobs/<job_id>")
def job_detail(job_id: str):
    """Router for job details: redirects to result if completed, else processing."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this job.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    if job.status in ("completed", "COMPLETED"):
        return redirect(url_for("dubbing.result_page", job_id=job.id))
    return redirect(url_for("dubbing.processing_page", job_id=job.id))


@dubbing_bp.route("/history")
@login_required
def history_page():
    """Renders user's personal video dubbing history records."""
    jobs = DubbingJob.query.filter_by(user_id=current_user.id).order_by(DubbingJob.created_at.desc()).all()
    output_available_map = {
        j.id: bool(j.output_video_path and os.path.isfile(j.output_video_path) and os.path.getsize(j.output_video_path) > 0)
        for j in jobs
    }
    return render_template("history.html", jobs=jobs, output_available_map=output_available_map)


@dubbing_bp.route("/download/<job_id>")
def download_output(job_id: str):
    """Securely validates and serves the final dubbed video MP4."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You are not authorized to download this video.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    if job.status not in ("completed", "COMPLETED"):
        flash("Video processing is not yet completed.", "warning")
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    if not job.output_video_path or not os.path.exists(job.output_video_path):
        flash("The final video file is not available on the server.", "danger")
        return redirect(url_for("dubbing.history_page"))

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        job.output_video_path,
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}.mp4"
    )


@dubbing_bp.route("/stream/<job_id>")
def stream_video(job_id: str):
    """Streams the final dubbed video directly for in-browser playback."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        abort(403, description="Unauthorized to stream this video.")

    if not job.output_video_path or not os.path.exists(job.output_video_path):
        abort(404, description="Output video file not found on server.")

    return send_file(
        job.output_video_path,
        mimetype="video/mp4",
        as_attachment=False
    )


@dubbing_bp.route("/stream_original/<job_id>")
def stream_original_video(job_id: str):
    """Streams the original source video for side-by-side comparison in Result."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        abort(403, description="Unauthorized to stream this video.")

    if not job.video_path or not os.path.exists(job.video_path):
        abort(404, description="Original source video not found on server.")

    return send_file(
        job.video_path,
        mimetype="video/mp4",
        as_attachment=False
    )


@dubbing_bp.route("/dictionary")
def dictionary_page():
    """Safely redirects deactivated public dictionary route to the homepage."""
    return redirect(url_for("main.index"))


@dubbing_bp.route("/stream/<job_id>/part/<int:part_index>")
def stream_segment_output(job_id: str, part_index: int):
    """Securely streams a specific validated output part for in-browser preview."""
    job = DubbingJob.query.get_or_404(job_id)

    if not verify_job_authorization(job):
        abort(403, description="Unauthorized to stream this video segment.")

    part_filename = f"dubbed_part_{part_index:02d}.mp4"
    out_base = Path(current_app.config.get("OUTPUT_FOLDER", "outputs")) / job.id
    part_path = out_base / part_filename
    if not part_path.exists():
        part_path = Path("outputs") / job.id / part_filename

    if not part_path.exists():
        if part_index == 1 and job.output_video_path and os.path.exists(job.output_video_path):
            part_path = Path(job.output_video_path)
        else:
            abort(404, description=f"Output part {part_index} not found on server.")

    return send_file(
        str(part_path),
        mimetype="video/mp4",
        as_attachment=False
    )


@dubbing_bp.route("/download/<job_id>/part/<int:part_index>")
def download_segment_output(job_id: str, part_index: int):
    """Securely downloads a specific dubbed segment partition (e.g. dubbed_part_01.mp4)."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You are not authorized to download this video segment.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    part_filename = f"dubbed_part_{part_index:02d}.mp4"
    out_base = Path(current_app.config.get("OUTPUT_FOLDER", "outputs")) / job.id
    part_path = out_base / part_filename
    if not part_path.exists():
        part_path = Path("outputs") / job.id / part_filename

    if not part_path.exists():
        if part_index == 1 and job.output_video_path and os.path.exists(job.output_video_path):
            part_path = Path(job.output_video_path)
        else:
            flash(f"Segment Part {part_index} not found on server.", "danger")
            return redirect(url_for("dubbing.result_page", job_id=job.id))

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(part_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Part{part_index:02d}.mp4"
    )

