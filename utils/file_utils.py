import os
import uuid
import shutil
from pathlib import Path
from werkzeug.utils import secure_filename
from typing import Tuple


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent directory traversal and invalid characters."""
    clean = secure_filename(filename)
    if not clean:
        clean = f"upload_{uuid.uuid4().hex[:8]}.mp4"
    return clean


def generate_unique_filename(original_filename: str) -> str:
    """Generate a unique filename preserving the original extension."""
    clean_name = sanitize_filename(original_filename)
    ext = clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else "mp4"
    unique_id = uuid.uuid4().hex
    return f"{unique_id}.{ext}"


def ensure_directories(*dirs: Path) -> None:
    """Ensure that the specified directories exist on the filesystem."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def cleanup_temp_files(*file_paths: str) -> None:
    """Safely remove temporary files without raising errors if they don't exist."""
    for f in file_paths:
        if f:
            try:
                p = Path(f)
                if p.is_file():
                    p.unlink(missing_ok=True)
                elif p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
            except Exception:
                pass


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds via centralized media prober or cv2."""
    if not video_path or not os.path.exists(video_path):
        return 0.0
    try:
        from utils.ffmpeg_utils import probe_media_info
        info = probe_media_info(video_path)
        if info.get("duration", 0.0) > 0:
            return float(info["duration"])
    except Exception:
        pass

    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps > 0:
                return float(frame_count / fps)
    except Exception:
        pass

    return 0.0


def get_video_resolution(video_path: str) -> Tuple[int, int]:
    """Get (width, height) resolution of video file."""
    if not video_path or not os.path.exists(video_path):
        return (1280, 720)
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        pass
    return (1280, 720)

