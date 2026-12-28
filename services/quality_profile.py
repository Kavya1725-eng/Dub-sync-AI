"""
DubSync AI - Configurable Processing-Quality System
Module: services/quality_profile.py

Defines standard quality profiles for video dubbing & lip-syncing:
1. FAST: Maximum 360p downscaling, 15 FPS, optimized batch size & fast encoding presets.
2. STANDARD: Maximum 480p downscaling, source FPS preserved where practical, balanced quality.
3. HIGH: Source resolution and FPS within safe limits, maximum visual fidelity.

Provides robust profile validation, configuration resolution, and timing-preserving video transformations.
"""

import os
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List, Union

from utils.logger import logger
from config import BaseConfig


class QualityProfileName(str, Enum):
    FAST = "fast"
    STANDARD = "standard"
    HIGH = "high"

    @classmethod
    def from_string(cls, value: Union[str, 'QualityProfileName']) -> 'QualityProfileName':
        """Safely parses a string or enum into a QualityProfileName, defaulting to FAST on invalid."""
        if isinstance(value, cls):
            return value
        if not value or not isinstance(value, str):
            return cls.FAST
        clean = value.strip().lower()
        try:
            return cls(clean)
        except ValueError:
            return cls.FAST


class InvalidQualityProfileError(ValueError):
    """Raised when an unrecognized quality profile is requested."""
    pass


@dataclass(frozen=True)
class QualityProfileConfig:
    """
    Configuration specification for a video dubbing quality profile.
    """
    name: str
    display_name: str
    description: str
    max_height: Optional[int]          # Maximum height in pixels (e.g. 360, 480, or None for high)
    target_fps: Optional[float]        # Target FPS (e.g. 15.0 for FAST, None to preserve source)
    wav2lip_batch_size: int            # Wav2Lip PyTorch inference batch size
    ffmpeg_preset: str                 # FFmpeg x264 preset ('ultrafast', 'veryfast', 'medium')
    audio_bitrate: str                 # AAC audio bitrate ('96k', '128k', '192k')
    speed_factor_label: str            # User-friendly performance descriptor
    crf: int = 28                      # Quality factor for temporary proxy encoding
    is_default: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "max_height": self.max_height,
            "target_fps": self.target_fps,
            "wav2lip_batch_size": self.wav2lip_batch_size,
            "ffmpeg_preset": self.ffmpeg_preset,
            "audio_bitrate": self.audio_bitrate,
            "speed_factor_label": self.speed_factor_label,
            "crf": self.crf,
            "is_default": self.is_default
        }


# ==============================================================================
# Quality Profile Catalog & Resolver
# ==============================================================================

class QualityProfileManager:
    """
    Central manager and resolver for dubbing processing quality profiles.
    Reads global defaults from config and environment variables with safe fallbacks.
    """

    SUPPORTED_PROFILES = {
        QualityProfileName.FAST.value,
        QualityProfileName.STANDARD.value,
        QualityProfileName.HIGH.value
    }

    @classmethod
    def get_default_profile_name(cls) -> str:
        """Returns the configured default profile name, defaulting to 'standard'."""
        configured = os.getenv("DUBBING_QUALITY_PROFILE") or getattr(BaseConfig, "DUBBING_QUALITY_PROFILE", "standard")
        clean = (configured or "standard").strip().lower()
        return clean if clean in cls.SUPPORTED_PROFILES else QualityProfileName.STANDARD.value

    @classmethod
    def get_profile(cls, name: Optional[Union[str, QualityProfileName]] = None) -> QualityProfileConfig:
        """
        Resolves and returns the QualityProfileConfig for the given profile name.
        If name is None or empty, returns the default profile ('fast').
        Raises InvalidQualityProfileError if name is invalid.
        """
        if name is None:
            target_name = cls.get_default_profile_name()
        elif isinstance(name, QualityProfileName):
            target_name = name.value
        elif isinstance(name, str) and not name.strip():
            target_name = cls.get_default_profile_name()
        else:
            target_name = str(name).strip().lower()

        if target_name not in cls.SUPPORTED_PROFILES:
            supported = ", ".join(sorted(cls.SUPPORTED_PROFILES))
            raise InvalidQualityProfileError(
                f"Invalid quality profile '{name}'. Supported profiles are: {supported}."
            )

        # FAST Profile
        if target_name == QualityProfileName.FAST.value:
            fast_height = int(os.getenv("FAST_VIDEO_HEIGHT", getattr(BaseConfig, "FAST_VIDEO_HEIGHT", 360)))
            fast_fps = float(os.getenv("FAST_VIDEO_FPS", getattr(BaseConfig, "FAST_VIDEO_FPS", 15.0)))
            fast_batch = int(os.getenv("FAST_WAV2LIP_BATCH_SIZE", getattr(BaseConfig, "FAST_WAV2LIP_BATCH_SIZE", 32)))
            return QualityProfileConfig(
                name=QualityProfileName.FAST.value,
                display_name="Fast (Rapid Preview)",
                description="360p downscaled processing at 15 FPS for rapid low-power previews.",
                max_height=fast_height,
                target_fps=fast_fps,
                wav2lip_batch_size=fast_batch,
                ffmpeg_preset="ultrafast",
                audio_bitrate="96k",
                crf=28,
                speed_factor_label="Fastest Preview (~2-3x speedup on CPU)",
                is_default=(cls.get_default_profile_name() == QualityProfileName.FAST.value)
            )

        # STANDARD Profile (Standard HD - Recommended Balanced Quality)
        elif target_name == QualityProfileName.STANDARD.value:
            std_height = int(os.getenv("STANDARD_VIDEO_HEIGHT", getattr(BaseConfig, "STANDARD_VIDEO_HEIGHT", 720)))
            std_batch = int(os.getenv("STANDARD_WAV2LIP_BATCH_SIZE", getattr(BaseConfig, "STANDARD_WAV2LIP_BATCH_SIZE", 32)))
            return QualityProfileConfig(
                name=QualityProfileName.STANDARD.value,
                display_name="Standard HD (Recommended)",
                description="720p HD output with source framerate, sharp lip definition, and clear 160k AAC audio.",
                max_height=std_height,
                target_fps=None,  # Preserve source FPS
                wav2lip_batch_size=std_batch,
                ffmpeg_preset="veryfast",
                audio_bitrate="160k",
                crf=20,
                speed_factor_label="Recommended HD Quality",
                is_default=(cls.get_default_profile_name() == QualityProfileName.STANDARD.value)
            )

        # HIGH Profile (Studio Fidelity)
        else:
            high_height = int(os.getenv("HIGH_VIDEO_HEIGHT", getattr(BaseConfig, "HIGH_VIDEO_HEIGHT", 1080)))
            high_batch = int(os.getenv("HIGH_WAV2LIP_BATCH_SIZE", getattr(BaseConfig, "HIGH_WAV2LIP_BATCH_SIZE", 48)))
            return QualityProfileConfig(
                name=QualityProfileName.HIGH.value,
                display_name="High Quality (Studio)",
                description="Maximum 1080p studio fidelity and framerate with uncompressed acoustics.",
                max_height=high_height,
                target_fps=None,  # Source FPS
                wav2lip_batch_size=high_batch,
                ffmpeg_preset="medium",
                audio_bitrate="192k",
                crf=18,
                speed_factor_label="Maximum Studio Quality",
                is_default=(cls.get_default_profile_name() == QualityProfileName.HIGH.value)
            )

    @classmethod
    def list_profiles(cls) -> List[Dict[str, Any]]:
        """Returns structured metadata list of all available quality profiles for frontend UI."""
        return [
            cls.get_profile(QualityProfileName.FAST.value).to_dict(),
            cls.get_profile(QualityProfileName.STANDARD.value).to_dict(),
            cls.get_profile(QualityProfileName.HIGH.value).to_dict(),
        ]

    @classmethod
    def get_config(cls, name: Optional[Union[str, QualityProfileName]] = None) -> QualityProfileConfig:
        """Safe resolver that returns the QualityProfileConfig, falling back to default/FAST if invalid."""
        try:
            return cls.get_profile(name)
        except InvalidQualityProfileError:
            return cls.get_profile(QualityProfileName.FAST.value)

    @classmethod
    def is_valid_profile(cls, name: Optional[str]) -> bool:
        """Returns True if the profile name is recognized."""
        if not name or not isinstance(name, str):
            return False
        return name.strip().lower() in cls.SUPPORTED_PROFILES


# ==============================================================================
# Video Preprocessing & Timing Transformation
# ==============================================================================

def get_video_stream_info(video_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Probes video dimensions, FPS, frame count, and duration using the centralized
    media prober (verified FFprobe or verified FFmpeg + OpenCV fallback).
    """
    from utils.ffmpeg_utils import probe_media_info

    data = probe_media_info(video_path)
    if not data.get("has_video"):
        raise ValueError(f"No video stream found in '{video_path}'")

    v = data.get("video", {})
    w = int(v.get("width", 0))
    h = int(v.get("height", 0))
    fps = float(v.get("fps") or 0.0)
    if fps <= 0:
        r_fps = v.get("r_frame_rate", "25/1")
        try:
            num, den = map(float, str(r_fps).split("/"))
            fps = num / den if den > 0 else 25.0
        except Exception:
            fps = 25.0

    duration = float(v.get("duration") or data.get("duration") or 0.0)
    frame_count = int(round(duration * fps)) if duration > 0 else 0

    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if cv_frames > 0:
                frame_count = cv_frames
                if duration > 0.5:
                    avg_fps = frame_count / duration
                    if abs(fps - avg_fps) > 5.0 and avg_fps >= 10.0:
                        logger.info(f"Correcting container nominal FPS {fps:.2f} to physical stream FPS {avg_fps:.2f}")
                        fps = avg_fps
        cap.release()
    except Exception:
        pass

    return {
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "duration": round(duration, 3),
        "frame_count": frame_count
    }


def prepare_processing_video(
    source_video_path: Union[str, Path],
    output_processing_path: Union[str, Path, QualityProfileConfig],
    profile: Optional[Union[QualityProfileConfig, str, Path]] = None
) -> Tuple[str, Dict[str, Any]]:
    """
    Creates an explicit temporary processing copy of the source video conforming
    to the selected quality profile (resolution limit and/or target FPS).
    
    Preserves:
    - Audio/video duration synchronization.
    - Explicit constant-frame-rate timestamps.
    - Source aspect ratio (with even dimensions for libx264 compatibility).

    Returns:
        Tuple[str, Dict[str, Any]]: (effective_video_path, transformation_telemetry)
    """
    # Flexibly handle swapped arguments (source, profile, output) vs (source, output, profile)
    if isinstance(output_processing_path, QualityProfileConfig):
        actual_profile = output_processing_path
        actual_out_path = Path(profile).resolve() if profile is not None else Path(str(source_video_path) + ".proc.mp4")
    elif isinstance(profile, QualityProfileConfig):
        actual_profile = profile
        actual_out_path = Path(output_processing_path).resolve()
    else:
        actual_profile = QualityProfileManager.get_config(str(profile) if profile else None)
        actual_out_path = Path(output_processing_path).resolve()

    if not actual_out_path.suffix:
        actual_out_path = actual_out_path / f"processing_source_{actual_profile.name.lower()}.mp4"

    src_path = Path(source_video_path).resolve()
    out_path = actual_out_path
    profile = actual_profile
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not src_path.exists():
        raise FileNotFoundError(f"Source video file not found: {src_path}")

    src_info = get_video_stream_info(src_path)
    src_w, src_h = src_info["width"], src_info["height"]
    src_fps = src_info["fps"]
    src_dur = src_info["duration"]

    needs_rescaling = (profile.max_height is not None and src_h > profile.max_height)
    needs_fps_change = (profile.target_fps is not None and abs(src_fps - profile.target_fps) > 0.5)

    telemetry: Dict[str, Any] = {
        "source_resolution": (src_w, src_h),
        "source_fps": src_fps,
        "source_duration": src_dur,
        "target_profile": profile.name,
        "rescaled": needs_rescaling,
        "fps_resampled": needs_fps_change,
        "effective_resolution": (src_w, src_h),
        "effective_fps": src_fps,
        "effective_duration": src_dur,
    }

    # If video stream is unparseable or mock file with 0 dimensions, bypass transformation
    if src_w == 0 or src_h == 0:
        logger.info(f"Source video '{src_path.name}' has unparseable or zero dimensions ({src_w}x{src_h}). Using original file.")
        return str(src_path), telemetry

    # If neither rescaling nor FPS adjustment is needed, return original source
    if not needs_rescaling and not needs_fps_change:
        logger.info(f"Quality profile '{profile.name}': source video already matches target parameters ({src_w}x{src_h} @ {src_fps:.1f}fps).")
        return str(src_path), telemetry

    # Build FFmpeg filter chain
    filters = []
    
    if needs_rescaling:
        # Compute exact dimensions preserving aspect ratio and ensuring even pixel dimensions
        max_h = profile.max_height
        if src_h > max_h:
            target_h = int(round(max_h / 2.0) * 2)
            target_w = int(round((src_w * (target_h / float(src_h))) / 2.0) * 2)
        else:
            target_h = int(round(src_h / 2.0) * 2)
            target_w = int(round(src_w / 2.0) * 2)
        target_w = max(2, target_w)
        target_h = max(2, target_h)
        filters.append(f"scale={target_w}:{target_h}")
    elif src_w % 2 != 0 or src_h % 2 != 0:
        target_w = int(round(src_w / 2.0) * 2)
        target_h = int(round(src_h / 2.0) * 2)
        filters.append(f"scale={target_w}:{target_h}")

    if needs_fps_change and profile.target_fps is not None:
        target_fps = profile.target_fps
        filters.append(f"fps={target_fps}")
    else:
        filters.append(f"fps={src_fps:.3f}")

    filter_str = ",".join(filters)
    from utils.ffmpeg_utils import get_ffmpeg_executable
    ffmpeg_exe = get_ffmpeg_executable()

    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(src_path),
        "-vf", filter_str,
        "-c:v", "libx264",
        "-preset", profile.ffmpeg_preset,
        "-crf", str(profile.crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", profile.audio_bitrate,
        "-strict", "-2",
        "-ar", "44100",
        "-movflags", "+faststart",
        "-vsync", "cfr",
        str(out_path)
    ]

    logger.info(f"Generating temporary processing video for profile '{profile.name}': {' '.join(cmd)}")
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        err_msg = res.stderr.strip() or "Unknown FFmpeg error"
        raise RuntimeError(f"Failed to generate preprocessed video copy: {err_msg}")

    # Inspect resulting preprocessed video
    processed_info = get_video_stream_info(out_path)
    telemetry["effective_resolution"] = (processed_info["width"], processed_info["height"])
    telemetry["effective_fps"] = processed_info["fps"]
    telemetry["effective_duration"] = processed_info["duration"]
    telemetry["effective_frames"] = processed_info["frame_count"]
    telemetry["preprocessed_path"] = str(out_path)

    logger.info(
        f"Preprocessed video generated successfully: {processed_info['width']}x{processed_info['height']} @ "
        f"{processed_info['fps']:.1f}fps ({processed_info['duration']:.2f}s, {processed_info['frame_count']} frames)."
    )

    return str(out_path), telemetry
