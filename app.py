import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
try:
    from zoneinfo import ZoneInfo
    IST_TIMEZONE = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TIMEZONE = timezone(timedelta(hours=5, minutes=30), name="IST")
from flask import Flask, render_template, jsonify, session
from flask_login import LoginManager
from flask_cors import CORS
from config import get_config, BaseConfig
from database import db, init_db
from models.user import User
from services.upload_service import VideoUploadService, format_size_limit
from utils.logger import setup_logger
from utils.file_utils import ensure_directories
from utils.security import generate_secure_token

# Initialize Login Manager
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"


def sanitize_user_error(message) -> str:
    """Convert raw backend error details into safe, customer-facing error copy."""
    fallback = "Your video could not be processed. Please try again."
    if not message:
        return fallback

    raw = str(message).strip()
    if not raw:
        return fallback

    low = raw.lower()

    # Check domain-specific messages first
    if "no decodable speech" in low or "no audible speech" in low:
        return "Audio stream contained no decodable speech. Please provide a clear audio video."
    if "no audio stream" in low:
        return "Downloaded video contains no audio stream. Dubbing requires a video with spoken English audio."
    if "only english" in low or "non-english speech" in low:
        return "Only English source videos are supported."
    if ("duration" in low and ("exceed" in low or "25 minute" in low or "maximum" in low)) or "1500" in low:
        return "The video exceeds the allowed duration."
    if ("format" in low or "extension" in low or "content type" in low or "mime" in low) and (
        "unsupported" in low or "invalid" in low or "not supported" in low
    ):
        return "The uploaded file format is not supported."
    if "exceeds" in low and ("size" in low or "8 gb" in low or "1 gb" in low or "limit" in low):
        return "The uploaded file exceeds the maximum allowed size (8 GB)."
    if "insufficient server storage" in low or "insufficient disk space" in low or "enospc" in low or "no space left" in low:
        return "Insufficient disk space on the server to store this video."
    if "not a bot" in low or "bot verification" in low or "captcha" in low:
        return "YouTube verification required for automated requests from this network. Please try again later or upload the video file directly."
    if "network timeout" in low or "timed out" in low or "connection error" in low:
        return "Network connection failed or timed out while fetching the video. Please try again."
    if "upload stream was interrupted" in low or "incomplete upload" in low or "download interrupted" in low:
        return "The upload or download was interrupted before completion. Please try again."
    if "age-restricted" in low or "members-only" in low or "login-required" in low or "requires authentication" in low:
        return "This video is age-restricted, members-only, or login-required and cannot be imported."
    if "is private" in low or "private video" in low:
        return "This video is private and cannot be imported."
    if "file not found" in low or "no longer available on disk" in low or "file is missing" in low:
        return "The video file could not be found on the server. Please upload or import it again."
    if "corrupted" in low or "could not be parsed as a valid video" in low or "no readable video stream" in low:
        return "The media file is corrupted or does not contain a readable video stream."
    if "security token expired" in low or "authentication expired" in low or "authentication required" in low:
        return "Authentication expired or required. Please refresh or sign in and try again."
    if "job creation failed" in low:
        return "Job creation failed after validation. Please try again."
    if "asr transcription failed" in low or "speech recognition failed" in low:
        return "Speech recognition failed while processing the audio track. Please try again."
    if "audio extraction failed" in low:
        return "Audio extraction failed while reading the video file. Please verify the file and try again."
    if "unable to import this video" in low or "failed to download" in low or "yt-dlp" in low:
        return "Unable to import this video from the provided URL. Please check the link and try again."

    # Strip internal tracebacks, file paths, and internal service/model names
    sensitive_markers = (
        "traceback",
        'file "',
        "c:\\",
        "/users/",
        "/home/",
        "cuda",
        "cudnn",
        "faster-whisper",
        "faster_whisper",
        "nllb",
        "wav2lip",
        "edgetts",
        "edge-tts",
        "gtts",
        "ffmpeg",
        "ffprobe",
        "runtimeerror",
        "valueerror",
        "oserror",
        "sqlite3",
        "psycopg2",
        "postgresql",
        "neondb",
        "neon.tech",
        "pgbouncer",
        "sqlalchemy",
        "exception",
        "pyannote",
        "librosa",
    )
    if any(marker in low for marker in sensitive_markers):
        return fallback

    return raw[:240]


@login_manager.user_loader
def load_user(user_id):
    """Flask-Login user loader callback."""
    return User.query.get(int(user_id))


def create_app(config_class=None):
    """
    Flask Application Factory.
    Initializes configuration, extensions, blueprints, and error handlers.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")

    # Load configuration
    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)

    # Ensure required runtime storage directories exist
    ensure_directories(
        app.config["UPLOAD_FOLDER"],
        app.config["OUTPUT_FOLDER"],
        app.config["TEMP_FOLDER"],
        app.config["BASE_DIR"] / "database",
        app.config["BASE_DIR"] / "logs"
    )

    # Configure centralized logging
    logger = setup_logger(
        name="dubsync",
        log_level=app.config.get("LOG_LEVEL", "INFO"),
        log_file=app.config.get("LOG_FILE")
    )
    app.logger = logger

    # Initialize extensions
    CORS(app)
    init_db(app)
    login_manager.init_app(app)

    # Safe startup recovery for jobs interrupted by a prior server shutdown
    if (
        not app.config.get("TESTING")
        and os.environ.get("DUBSYNC_DISABLE_STARTUP_RECOVERY", "false").lower() != "true"
    ):
        try:
            from services.job_worker import job_worker
            recovered = job_worker.recover_interrupted_jobs(app)
            if recovered:
                logger.warning(f"Startup recovery handled {len(recovered)} interrupted job(s).")
            upload_svc = VideoUploadService(upload_folder=str(app.config["UPLOAD_FOLDER"]))
            stale_parts = upload_svc.cleanup_stale_part_files()
            stale_chunks = upload_svc.cleanup_stale_chunked_uploads()
            if stale_parts:
                logger.info(f"Startup cleanup removed {stale_parts} stale .part upload file(s).")
            if stale_chunks:
                logger.info(f"Startup cleanup removed {stale_chunks} expired chunked upload session(s).")
        except Exception as rec_err:
            logger.exception(f"Startup job recovery failed: {rec_err}")

    def get_csrf_token() -> str:
        """Generate or retrieve session-bound CSRF token for form and XHR uploads."""
        token = session.get("_csrf_token")
        if not token:
            token = generate_secure_token(32)
            session["_csrf_token"] = token
        return token

    app.jinja_env.globals["csrf_token"] = get_csrf_token

    @app.context_processor
    def inject_upload_limits():
        max_bytes = int(app.config.get("MAX_CONTENT_LENGTH", BaseConfig.MAX_CONTENT_LENGTH))
        max_dur_sec = float(app.config.get("MAX_VIDEO_DURATION_SECONDS", BaseConfig.MAX_VIDEO_DURATION_SECONDS))
        return {
            "max_upload_bytes": max_bytes,
            "max_upload_label": format_size_limit(max_bytes),
            "max_duration_minutes": int(round(max_dur_sec / 60.0)),
        }

    # Register IST (Asia/Kolkata) datetime formatting filter for customer-facing templates
    @app.template_filter("format_ist")
    def format_ist_filter(value, fmt="%d %b %Y, %I:%M %p IST"):
        """Convert a database UTC datetime (naive or aware) to Asia/Kolkata (IST) for display."""
        if not value:
            return "—"
        dt = value
        if isinstance(dt, str):
            try:
                dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
            except Exception:
                return value
        if not isinstance(dt, datetime):
            return str(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ist_dt = dt.astimezone(IST_TIMEZONE)
        return ist_dt.strftime(fmt)

    @app.template_filter("safe_user_error")
    def safe_user_error_filter(message):
        """Render customer-safe error messages without internal tracebacks or paths."""
        return sanitize_user_error(message)

    # Register Blueprints
    from routes import main_bp, auth_bp, dubbing_bp, api_bp
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(dubbing_bp)
    app.register_blueprint(api_bp)

    # Register Error Handlers
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        app.logger.exception(f"Server Error 500: {str(e)}")
        return render_template("errors/500.html"), 500

    @app.errorhandler(413)
    def request_entity_too_large(e):
        max_bytes = int(app.config.get("MAX_CONTENT_LENGTH", BaseConfig.MAX_CONTENT_LENGTH))
        limit_label = format_size_limit(max_bytes)
        return jsonify({
            "success": False,
            "error": f"File size exceeds the {limit_label} maximum limit."
        }), 413

    # CLI Command to initialize DB (respects SKIP_DB_INIT_DDL safety guard)
    @app.cli.command("init-db")
    def init_db_command():
        """Initialize the database tables when SKIP_DB_INIT_DDL is disabled."""
        if app.config.get("SKIP_DB_INIT_DDL", False):
            print("SKIP_DB_INIT_DDL=true: refusing automatic db.create_all(). Use explicit SQL migrations.")
            return
        with app.app_context():
            db.create_all()
            print("Database initialized successfully.")

    return app


# Do NOT auto-create the Flask app or touch the database on module import.
# WSGI servers should invoke the factory (e.g. gunicorn "app:create_app()")
# or opt in explicitly via DUBSYNC_AUTO_CREATE_APP=true.
app = create_app() if os.getenv("DUBSYNC_AUTO_CREATE_APP", "false").lower() == "true" else None

if __name__ == "__main__":
    if app is None:
        app = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    use_reloader = os.environ.get("FLASK_USE_RELOADER", "false").lower() == "true"
    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug_mode,
        use_reloader=use_reloader,
        threaded=True
    )
