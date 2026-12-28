import re
from typing import Tuple, Optional


ALLOWED_EXTENSIONS = {"mp4", "webm", "mov", "mkv", "avi"}
SUPPORTED_TARGET_LANGUAGES = {"hi", "kn"}


def allowed_file(filename: str, allowed_extensions: set = None) -> bool:
    """Check if the uploaded file has a permitted extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    allowed = allowed_extensions if allowed_extensions is not None else ALLOWED_EXTENSIONS
    return ext in allowed


def validate_email(email: str) -> bool:
    """Validate email format."""
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    return bool(re.match(pattern, email))


def validate_job_parameters(
    source_language: str,
    source_accent: str = "universal",
    target_language: str = "hi"
) -> Tuple[bool, Optional[str]]:
    """
    Validate the input parameters for a dubbing job.
    Source must be English ('en') supporting any accent automatically.
    Target must be in {hi (Hindi), kn (Kannada)}.
    """
    if source_language.lower() != "en":
        return False, "Only English ('en') source video is supported in this release."

    if target_language.lower() not in SUPPORTED_TARGET_LANGUAGES:
        return False, f"Unsupported target language '{target_language}'. Must be 'hi' (Hindi) or 'kn' (Kannada)."

    return True, None


MAX_VIDEO_DURATION_SECONDS = 1500.0  # 25 minutes
SEGMENT_THRESHOLD_SECONDS = 600.0   # 10 minutes


def validate_video_duration(
    duration_seconds: float,
    max_duration_seconds: float = MAX_VIDEO_DURATION_SECONDS
) -> Tuple[bool, Optional[str]]:
    """
    Validate input video duration against maximum supported limit (25 minutes / 1500s).
    
    Returns:
        Tuple[bool, Optional[str]]: (is_valid, error_message)
    """
    if duration_seconds <= 0:
        return False, "Invalid video duration (0s or negative)."
    if duration_seconds > max_duration_seconds:
        return False, "Maximum supported video duration is 25 minutes."
    return True, None


def requires_segmentation(
    duration_seconds: float,
    segment_threshold: float = SEGMENT_THRESHOLD_SECONDS
) -> bool:
    """Check if video exceeds 10-minute threshold for segmented processing."""
    return duration_seconds > segment_threshold
