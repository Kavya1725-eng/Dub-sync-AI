import os
from datetime import timedelta
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Ensure required runtime folders exist
(BASE_DIR / "database").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "outputs").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "temp").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_PATH = (BASE_DIR / "database" / "dubsync.db").as_posix()


def _resolve_database_uri() -> str:
    """Resolve database URI, converting relative SQLite paths to absolute paths."""
    uri = os.getenv("DATABASE_URL")
    if not uri:
        return f"sqlite:///{DEFAULT_SQLITE_PATH}"
    
    if uri.startswith("postgres://"):
        return uri.replace("postgres://", "postgresql://", 1)

    if uri.startswith("sqlite:///"):
        raw_path = uri[10:]
        if raw_path == ":memory:":
            return "sqlite:///:memory:"
        # If relative path
        if not os.path.isabs(raw_path) and ":" not in raw_path:
            abs_p = (BASE_DIR / raw_path).resolve()
            abs_p.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_p.as_posix()}"
        else:
            return f"sqlite:///{Path(raw_path).as_posix()}"
            
    return uri


def _resolve_unpooled_database_uri() -> str:
    """Resolve optional direct/unpooled PostgreSQL URI for DDL migrations & admin tasks."""
    uri = os.getenv("DATABASE_URL_UNPOOLED", "").strip()
    if not uri:
        return ""
    if uri.startswith("postgres://"):
        return uri.replace("postgres://", "postgresql://", 1)
    return uri


def _is_sqlite_uri(uri: str) -> bool:
    return (uri or "").lower().startswith("sqlite")


def _build_engine_options(uri: str) -> dict:
    """
    Build SQLAlchemy engine options.
    Applies connection pooling strictly for non-SQLite databases (e.g. Neon PostgreSQL);
    SQLite (:memory: / file) must not receive pool_size / max_overflow.
    """
    if _is_sqlite_uri(uri):
        return {"pool_pre_ping": True}
    return {
        "pool_pre_ping": True,
        "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
        "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "10")),
        "pool_recycle": int(os.getenv("DB_POOL_RECYCLE", "1800")),
        "pool_timeout": int(os.getenv("DB_POOL_TIMEOUT", "30")),
        "connect_args": {
            "connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT", "15")),
            "application_name": os.getenv("DB_APPLICATION_NAME", "dubsync-ai"),
        },
    }


class BaseConfig:
    """Base configuration with shared defaults."""
    SECRET_KEY = os.getenv("SECRET_KEY", "dubsync-ai-default-dev-secret-key-change-in-prod-2026")
    
    # Project Paths
    BASE_DIR = BASE_DIR
    UPLOAD_FOLDER = BASE_DIR / os.getenv("UPLOAD_FOLDER", "uploads")
    OUTPUT_FOLDER = BASE_DIR / os.getenv("OUTPUT_FOLDER", "outputs")
    TEMP_FOLDER = BASE_DIR / os.getenv("TEMP_FOLDER", "temp")
    
    # Upload Limitations
    DEFAULT_MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024  # 8 GB (8,589,934,592 bytes)
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", DEFAULT_MAX_UPLOAD_BYTES))
    UPLOAD_CHUNK_SIZE = int(os.getenv("UPLOAD_CHUNK_SIZE", 8 * 1024 * 1024))  # 8 MB streaming buffer
    CHUNKED_UPLOAD_CHUNK_SIZE = int(os.getenv("CHUNKED_UPLOAD_CHUNK_SIZE", 16 * 1024 * 1024))  # 16 MB per HTTP chunk
    CHUNKED_UPLOAD_TTL_SECONDS = int(os.getenv("CHUNKED_UPLOAD_TTL_SECONDS", 24 * 3600))  # 24-hour expiration
    MAX_CONCURRENT_CHUNKED_UPLOADS = int(os.getenv("MAX_CONCURRENT_CHUNKED_UPLOADS", 2))
    MIN_FREE_DISK_BUFFER_BYTES = int(os.getenv("MIN_FREE_DISK_BUFFER_BYTES", 256 * 1024 * 1024))  # 256 MB safety headroom
    REQUIRE_UPLOAD_AUTH = os.getenv("REQUIRE_UPLOAD_AUTH", "false").lower() == "true"
    WTF_CSRF_ENABLED = os.getenv("WTF_CSRF_ENABLED", "true").lower() == "true"
    ALLOWED_EXTENSIONS = {"mp4", "webm", "mov", "mkv", "avi"}
    MAX_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", 1500))  # 25 mins (1500s)

    # URL Video Ingestion Limitations & Security
    MAX_URL_VIDEO_SIZE_MB = int(os.getenv("MAX_URL_VIDEO_SIZE_MB", 8192))  # 8 GB (8192 MB)
    MAX_URL_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_URL_VIDEO_DURATION_SECONDS", 1500))  # 25 mins
    URL_DOWNLOAD_TIMEOUT_SECONDS = int(os.getenv("URL_DOWNLOAD_TIMEOUT_SECONDS", 120))  # 120 seconds
    
    # Supported Languages (Universal English Speech Recognition)
    SUPPORTED_SOURCE_LANGUAGES = {"en": "English (All Accents Supported)"}
    SUPPORTED_TARGET_LANGUAGES = {
        "hi": "Hindi",
        "kn": "Kannada"
    }
    
    # Database Configuration
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri()
    SQLALCHEMY_DATABASE_URI_UNPOOLED = _resolve_unpooled_database_uri()
    SQLALCHEMY_ENGINE_OPTIONS = _build_engine_options(SQLALCHEMY_DATABASE_URI)
    SKIP_DB_INIT_DDL = os.getenv("SKIP_DB_INIT_DDL", "false").lower() == "true"

    # Session & Cookie Security (cross-device hardened defaults)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    REMEMBER_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    PERMANENT_SESSION_LIFETIME = timedelta(
        hours=int(os.getenv("PERMANENT_SESSION_LIFETIME_HOURS", "24"))
    )

    # Object Storage Abstraction ('local' for dev, 's3' for private cloud storage)
    STORAGE_PROVIDER = os.getenv("STORAGE_PROVIDER", "local").lower()
    S3_BUCKET = os.getenv("S3_BUCKET", "")
    S3_REGION = os.getenv("S3_REGION", "ap-south-1")
    S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "")
    S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "")
    S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "")
    S3_PREFIX = os.getenv("S3_PREFIX", "dubsync")
    S3_SIGNED_URL_EXPIRES_SECONDS = int(os.getenv("S3_SIGNED_URL_EXPIRES_SECONDS", "300"))

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = BASE_DIR / "logs" / "dubsync.log"

    # AI Pipeline Models & Device Configuration
    WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
    WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    WHISPER_BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "16"))
    WHISPER_USE_BATCHED = os.getenv("WHISPER_USE_BATCHED", "true").lower() == "true"
    WHISPER_KEEP_WARM = os.getenv("WHISPER_KEEP_WARM", "true").lower() == "true"
    NLLB_MODEL_NAME = os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M")
    DEVICE = os.getenv("DEVICE", "cuda")
    TTS_CONCURRENCY = int(os.getenv("TTS_CONCURRENCY", "4"))

    # Wav2Lip Neural Lip Sync Configuration (GPU-first on all platforms including Windows)
    WAV2LIP_CHECKPOINT_PATH = os.getenv(
        "WAV2LIP_CHECKPOINT_PATH",
        (BASE_DIR / "models" / "checkpoints" / "Wav2Lip-SD-GAN.pt").as_posix()
    )
    WAV2LIP_DEVICE = os.getenv("WAV2LIP_DEVICE", "auto")
    WAV2LIP_BATCH_SIZE = int(os.getenv("WAV2LIP_BATCH_SIZE", "32"))
    WAV2LIP_FALLBACK_ON_ERROR = os.getenv("WAV2LIP_FALLBACK_ON_ERROR", "true").lower() == "true"
    WAV2LIP_SMOOTH_BOX = os.getenv("WAV2LIP_SMOOTH_BOX", "true").lower() == "true"

    # Deployment & Licensing Mode ('academic' or 'commercial')
    DEPLOYMENT_MODE = os.getenv("DEPLOYMENT_MODE", "academic").lower()

    # AI Pipeline Providers
    ASR_PROVIDER = os.getenv("ASR_PROVIDER", "faster_whisper").lower()
    TRANSLATION_PROVIDER = os.getenv("TRANSLATION_PROVIDER", "nllb").lower()
    TTS_PROVIDER = os.getenv("TTS_PROVIDER", "indic_tts").lower()
    DIARIZATION_PROVIDER = os.getenv("DIARIZATION_PROVIDER", "pyannote").lower()
    LIPSYNC_PROVIDER = os.getenv("LIPSYNC_PROVIDER", "wav2lip").lower()

    # Persistent IndicF5 Voice Worker Feature Flag (disabled by default until validated)
    DUBSYNC_INDICF5_ENABLED = os.getenv("DUBSYNC_INDICF5_ENABLED", "false").lower() == "true"
    INDICF5_WORKER_URL = os.getenv("INDICF5_WORKER_URL", "http://127.0.0.1:5055").rstrip("/")
    INDICF5_QUALITY_PROFILE = os.getenv("INDICF5_QUALITY_PROFILE", "balanced").lower()
    INDICF5_WORKER_TIMEOUT_SECONDS = float(os.getenv("INDICF5_WORKER_TIMEOUT_SECONDS", "120"))
    INDICF5_WORKER_TOKEN = os.getenv("INDICF5_WORKER_TOKEN", "")
    INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS = os.getenv("INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS", "true").lower() == "true"

    # Configurable Quality Profile System ('fast', 'standard', 'high')
    DUBBING_QUALITY_PROFILE = os.getenv("DUBBING_QUALITY_PROFILE", "standard").lower()
    FAST_VIDEO_HEIGHT = int(os.getenv("FAST_VIDEO_HEIGHT", "360"))
    FAST_VIDEO_FPS = float(os.getenv("FAST_VIDEO_FPS", "15.0"))
    FAST_WAV2LIP_BATCH_SIZE = int(os.getenv("FAST_WAV2LIP_BATCH_SIZE", "32"))
    STANDARD_VIDEO_HEIGHT = int(os.getenv("STANDARD_VIDEO_HEIGHT", "720"))
    STANDARD_WAV2LIP_BATCH_SIZE = int(os.getenv("STANDARD_WAV2LIP_BATCH_SIZE", "32"))
    HIGH_VIDEO_HEIGHT = int(os.getenv("HIGH_VIDEO_HEIGHT", "1080"))
    HIGH_WAV2LIP_BATCH_SIZE = int(os.getenv("HIGH_WAV2LIP_BATCH_SIZE", "48"))


class DevelopmentConfig(BaseConfig):
    """Development environment configuration."""
    DEBUG = True
    TESTING = False
    ENV = "development"


class TestingConfig(BaseConfig):
    """Testing environment configuration."""
    DEBUG = False
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_DATABASE_URI_UNPOOLED = ""
    SQLALCHEMY_ENGINE_OPTIONS = {}
    SKIP_DB_INIT_DDL = False
    SESSION_COOKIE_SECURE = False
    REMEMBER_COOKIE_SECURE = False
    STORAGE_PROVIDER = "local"
    WTF_CSRF_ENABLED = False


class ProductionConfig(BaseConfig):
    """Production environment configuration."""
    DEBUG = False
    TESTING = False
    ENV = "production"
    SECRET_KEY = os.getenv("SECRET_KEY")
    SKIP_DB_INIT_DDL = os.getenv("SKIP_DB_INIT_DDL", "true").lower() == "true"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "true").lower() == "true"
    REMEMBER_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "true").lower() == "true"


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig
}


def get_config():
    env = os.getenv("FLASK_ENV", os.getenv("APP_ENV", "development")).lower()
    return config_by_name.get(env, DevelopmentConfig)
