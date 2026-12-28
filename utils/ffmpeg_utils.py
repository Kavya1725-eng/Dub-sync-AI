"""
DubSync AI — Centralized FFmpeg & FFprobe Resolution and Media Probing Utilities.

Provides execution-verified binary discovery for FFmpeg and FFprobe across Windows/Linux,
preventing broken PATH shims (such as non-functional panda3d_tools executables) from breaking
media extraction, audio assembly, lip-sync encoding, or output verification.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

_VERIFIED_FFMPEG_EXE: Optional[str] = None
_VERIFIED_FFPROBE_CHECKED: bool = False
_VERIFIED_FFPROBE_EXE: Optional[str] = None


def _verify_binary(exe_path: Union[str, Path], timeout: int = 5) -> bool:
    """Verify that a candidate binary actually executes `-version` with exit code 0."""
    if not exe_path:
        return False
    try:
        res = subprocess.run(
            [str(exe_path), "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_ffmpeg_executable(force_refresh: bool = False) -> str:
    """
    Resolve and verify a working FFmpeg executable path.

    Priority order:
    1. FFMPEG_BINARY environment variable (if execution-verified)
    2. imageio_ffmpeg.get_ffmpeg_exe() (if execution-verified)
    3. System PATH via shutil.which("ffmpeg") (ONLY if execution-verified with rc == 0)
    4. Common OS installation locations (if execution-verified)
    """
    global _VERIFIED_FFMPEG_EXE
    if _VERIFIED_FFMPEG_EXE and not force_refresh:
        return _VERIFIED_FFMPEG_EXE

    # 1. Explicit environment override
    env_bin = os.environ.get("FFMPEG_BINARY")
    if env_bin and Path(env_bin).is_file() and _verify_binary(env_bin):
        _VERIFIED_FFMPEG_EXE = str(Path(env_bin).resolve())
        logger.debug(f"[FFmpegResolver] Using verified FFMPEG_BINARY: {_VERIFIED_FFMPEG_EXE}")
        return _VERIFIED_FFMPEG_EXE

    # 2. Bundled imageio_ffmpeg binary (preferred on Windows)
    try:
        import imageio_ffmpeg
        iio_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if iio_exe and Path(iio_exe).is_file() and _verify_binary(iio_exe):
            _VERIFIED_FFMPEG_EXE = str(Path(iio_exe).resolve())
            logger.debug(f"[FFmpegResolver] Using verified imageio_ffmpeg binary: {_VERIFIED_FFMPEG_EXE}")
            return _VERIFIED_FFMPEG_EXE
    except Exception as exc:
        logger.debug(f"[FFmpegResolver] imageio_ffmpeg lookup failed: {exc}")

    # 3. System PATH (must pass execution verification to reject broken shims)
    which_bin = shutil.which("ffmpeg")
    if which_bin and _verify_binary(which_bin):
        _VERIFIED_FFMPEG_EXE = str(Path(which_bin).resolve())
        logger.debug(f"[FFmpegResolver] Using verified PATH ffmpeg: {_VERIFIED_FFMPEG_EXE}")
        return _VERIFIED_FFMPEG_EXE
    elif which_bin:
        logger.warning(
            f"[FFmpegResolver] Rejected broken PATH ffmpeg shim at '{which_bin}' (non-zero exit code)."
        )

    # 4. Standard platform locations
    common_paths = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ]
    for candidate in common_paths:
        if Path(candidate).is_file() and _verify_binary(candidate):
            _VERIFIED_FFMPEG_EXE = str(Path(candidate).resolve())
            logger.debug(f"[FFmpegResolver] Using verified fallback ffmpeg: {_VERIFIED_FFMPEG_EXE}")
            return _VERIFIED_FFMPEG_EXE

    raise RuntimeError(
        "No working FFmpeg executable found. Checked FFMPEG_BINARY, imageio_ffmpeg, system PATH, and common directories."
    )


def get_ffprobe_executable(force_refresh: bool = False) -> Optional[str]:
    """
    Resolve and verify a working FFprobe executable path.
    Returns None if no working ffprobe binary is available (e.g., when only imageio_ffmpeg
    is installed or when system PATH points to a broken shim).
    """
    global _VERIFIED_FFPROBE_CHECKED, _VERIFIED_FFPROBE_EXE
    if _VERIFIED_FFPROBE_CHECKED and not force_refresh:
        return _VERIFIED_FFPROBE_EXE

    _VERIFIED_FFPROBE_CHECKED = True
    _VERIFIED_FFPROBE_EXE = None

    # 1. Explicit environment override
    env_bin = os.environ.get("FFPROBE_BINARY")
    if env_bin and Path(env_bin).is_file() and _verify_binary(env_bin):
        _VERIFIED_FFPROBE_EXE = str(Path(env_bin).resolve())
        return _VERIFIED_FFPROBE_EXE

    # 2. Sibling of verified FFmpeg binary
    try:
        ffmpeg_exe = get_ffmpeg_executable()
        ffmpeg_dir = Path(ffmpeg_exe).parent
        sibling_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        sibling_path = ffmpeg_dir / sibling_name
        if sibling_path.is_file() and _verify_binary(sibling_path):
            _VERIFIED_FFPROBE_EXE = str(sibling_path.resolve())
            return _VERIFIED_FFPROBE_EXE
    except Exception:
        pass

    # 3. System PATH (strictly verified with rc == 0)
    which_probe = shutil.which("ffprobe")
    if which_probe and _verify_binary(which_probe):
        _VERIFIED_FFPROBE_EXE = str(Path(which_probe).resolve())
        return _VERIFIED_FFPROBE_EXE
    elif which_probe:
        logger.debug(
            f"[FFmpegResolver] Ignoring non-functional PATH ffprobe shim at '{which_probe}'."
        )

    # 4. Standard platform locations
    common_paths = [
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
        "/usr/bin/ffprobe",
        "/usr/local/bin/ffprobe",
    ]
    for candidate in common_paths:
        if Path(candidate).is_file() and _verify_binary(candidate):
            _VERIFIED_FFPROBE_EXE = str(Path(candidate).resolve())
            return _VERIFIED_FFPROBE_EXE

    return None


def _parse_ffmpeg_stderr_info(stderr_text: str) -> Dict[str, Any]:
    """Parse `ffmpeg -hide_banner -i <file>` stderr output into stream and format metadata."""
    info: Dict[str, Any] = {
        "duration": 0.0,
        "has_video": False,
        "has_audio": False,
        "video": {},
        "audio": {},
    }

    # Parse Duration: HH:MM:SS.xx
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if dur_match:
        hours = int(dur_match.group(1))
        minutes = int(dur_match.group(2))
        seconds = float(dur_match.group(3))
        info["duration"] = round(hours * 3600 + minutes * 60 + seconds, 4)

    # Parse Video stream line
    for line in stderr_text.splitlines():
        if "Stream #" in line and "Video:" in line and not info["has_video"]:
            info["has_video"] = True
            codec_match = re.search(r"Video:\s*([a-zA-Z0-9_]+)", line)
            codec_name = codec_match.group(1).lower() if codec_match else "unknown"

            res_match = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])", line)
            width = int(res_match.group(1)) if res_match else 0
            height = int(res_match.group(2)) if res_match else 0

            fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", line)
            if not fps_match:
                fps_match = re.search(r"(\d+(?:\.\d+)?)\s*tb[rn]?", line)
            fps = float(fps_match.group(1)) if fps_match else 0.0

            info["video"] = {
                "codec_name": codec_name,
                "width": width,
                "height": height,
                "fps": fps,
                "r_frame_rate": f"{fps}/1" if fps > 0 else "0/0",
                "duration": info["duration"],
            }

        elif "Stream #" in line and "Audio:" in line and not info["has_audio"]:
            info["has_audio"] = True
            codec_match = re.search(r"Audio:\s*([a-zA-Z0-9_]+)", line)
            codec_name = codec_match.group(1).lower() if codec_match else "unknown"

            sr_match = re.search(r"(\d+)\s*Hz", line)
            sample_rate = int(sr_match.group(1)) if sr_match else 0

            channels = 0
            if re.search(r"\bmono\b", line, re.IGNORECASE):
                channels = 1
            elif re.search(r"\bstereo\b", line, re.IGNORECASE):
                channels = 2
            elif re.search(r"\b5\.1\b", line):
                channels = 6
            else:
                ch_match = re.search(r"(\d+)\s*channels?", line, re.IGNORECASE)
                if ch_match:
                    channels = int(ch_match.group(1))

            info["audio"] = {
                "codec_name": codec_name,
                "sample_rate": sample_rate,
                "channels": channels,
                "duration": info["duration"],
            }

    return info


def probe_media_info(media_path: Union[str, Path], timeout: int = 20) -> Dict[str, Any]:
    """
    Probe media file metadata reliably with or without ffprobe.

    Returns a dictionary containing:
    - 'duration': float (seconds)
    - 'has_video': bool
    - 'has_audio': bool
    - 'video': dict (codec_name, width, height, fps, r_frame_rate, duration)
    - 'audio': dict (codec_name, sample_rate, channels, duration)
    - 'streams': list of ffprobe-compatible stream dicts
    - 'format': ffprobe-compatible format dict
    - 'probe_backend': str ('ffprobe' or 'ffmpeg_inspect')
    """
    path = Path(media_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Media file does not exist: {path}")

    # 1. Try verified ffprobe first if available
    ffprobe_exe = get_ffprobe_executable()
    if ffprobe_exe:
        try:
            cmd = [
                ffprobe_exe,
                "-v", "error",
                "-show_entries",
                "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels,duration:format=duration,size,bit_rate",
                "-of", "json",
                str(path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if res.returncode == 0 and res.stdout.strip():
                raw = json.loads(res.stdout)
                streams = raw.get("streams", [])
                fmt = raw.get("format", {})
                fmt_dur = float(fmt.get("duration") or 0.0)

                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

                video_info: Dict[str, Any] = {}
                if v_stream:
                    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/1"
                    try:
                        num, den = fps_str.split("/")
                        fps = float(num) / float(den) if float(den) > 0 else 0.0
                    except Exception:
                        fps = 0.0
                    v_dur = float(v_stream.get("duration") or fmt_dur or 0.0)
                    video_info = {
                        "codec_name": str(v_stream.get("codec_name") or "unknown").lower(),
                        "width": int(v_stream.get("width") or 0),
                        "height": int(v_stream.get("height") or 0),
                        "fps": round(fps, 3),
                        "r_frame_rate": v_stream.get("r_frame_rate") or f"{fps}/1",
                        "duration": v_dur,
                    }

                audio_info: Dict[str, Any] = {}
                if a_stream:
                    a_dur = float(a_stream.get("duration") or fmt_dur or 0.0)
                    audio_info = {
                        "codec_name": str(a_stream.get("codec_name") or "unknown").lower(),
                        "sample_rate": int(a_stream.get("sample_rate") or 0),
                        "channels": int(a_stream.get("channels") or 0),
                        "duration": a_dur,
                    }

                duration = fmt_dur or video_info.get("duration", 0.0) or audio_info.get("duration", 0.0)
                return {
                    "duration": float(duration),
                    "has_video": bool(v_stream),
                    "has_audio": bool(a_stream),
                    "video": video_info,
                    "audio": audio_info,
                    "streams": streams,
                    "format": fmt,
                    "probe_backend": "ffprobe",
                }
        except Exception as exc:
            logger.debug(f"[FFmpegResolver] ffprobe execution failed, falling back to ffmpeg inspect: {exc}")

    # 2. Fallback: Use verified FFmpeg `-i` header inspection + soundfile/cv2 enrichment
    ffmpeg_exe = get_ffmpeg_executable()
    res = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    stderr_text = (res.stderr or "") + "\n" + (res.stdout or "")
    parsed = _parse_ffmpeg_stderr_info(stderr_text)

    # Enrich audio info with soundfile / wave if audio stream detected or audio file extension
    suffix = path.suffix.lower()
    if parsed["has_audio"] or suffix in {".wav", ".flac", ".ogg", ".mp3"}:
        try:
            import soundfile as sf
            sf_info = sf.info(str(path))
            if sf_info.frames > 0 and sf_info.samplerate > 0:
                sf_dur = float(sf_info.frames) / float(sf_info.samplerate)
                parsed["has_audio"] = True
                parsed["duration"] = sf_dur if parsed["duration"] <= 0 else parsed["duration"]
                parsed["audio"]["sample_rate"] = int(sf_info.samplerate)
                parsed["audio"]["channels"] = int(sf_info.channels)
                parsed["audio"]["duration"] = sf_dur
                if not parsed["audio"].get("codec_name") or parsed["audio"].get("codec_name") == "unknown":
                    parsed["audio"]["codec_name"] = str(sf_info.subtype or sf_info.format).lower()
        except Exception:
            if suffix == ".wav":
                try:
                    with wave.open(str(path), "rb") as wf:
                        sr = wf.getframerate()
                        frames = wf.getnframes()
                        ch = wf.getnchannels()
                        w_dur = float(frames) / float(sr) if sr > 0 else 0.0
                        parsed["has_audio"] = True
                        parsed["duration"] = w_dur if parsed["duration"] <= 0 else parsed["duration"]
                        parsed["audio"] = {
                            "codec_name": "pcm_s16le",
                            "sample_rate": int(sr),
                            "channels": int(ch),
                            "duration": w_dur,
                        }
                except Exception:
                    pass

    # Enrich video info with OpenCV if video stream detected or video extension
    if parsed["has_video"] or suffix in {".mp4", ".mkv", ".avi", ".mov", ".webm"}:
        try:
            import cv2
            cap = cv2.VideoCapture(str(path))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                fc = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                cv_dur = (fc / fps) if (fps > 0 and fc > 0) else 0.0
                if w > 0 and h > 0:
                    parsed["has_video"] = True
                    v = parsed.get("video", {})
                    v["width"] = v.get("width") or w
                    v["height"] = v.get("height") or h
                    v["fps"] = v.get("fps") or round(fps, 3)
                    v["r_frame_rate"] = v.get("r_frame_rate") if v.get("fps") else f"{round(fps, 3)}/1"
                    v["codec_name"] = v.get("codec_name") or "h264"
                    v["duration"] = v.get("duration") or cv_dur or parsed["duration"]
                    parsed["video"] = v
                    if parsed["duration"] <= 0 and cv_dur > 0:
                        parsed["duration"] = round(cv_dur, 4)
            cap.release()
        except Exception:
            pass

    # Build ffprobe-compatible streams & format structures
    streams: List[Dict[str, Any]] = []
    idx = 0
    if parsed["has_video"]:
        v = parsed["video"]
        streams.append({
            "index": idx,
            "codec_type": "video",
            "codec_name": v.get("codec_name", "unknown"),
            "width": v.get("width", 0),
            "height": v.get("height", 0),
            "r_frame_rate": v.get("r_frame_rate", "0/0"),
            "duration": str(v.get("duration", parsed["duration"])),
        })
        idx += 1
    if parsed["has_audio"]:
        a = parsed["audio"]
        streams.append({
            "index": idx,
            "codec_type": "audio",
            "codec_name": a.get("codec_name", "unknown"),
            "sample_rate": str(a.get("sample_rate", 0)),
            "channels": int(a.get("channels", 0)),
            "duration": str(a.get("duration", parsed["duration"])),
        })

    return {
        "duration": float(parsed["duration"]),
        "has_video": bool(parsed["has_video"]),
        "has_audio": bool(parsed["has_audio"]),
        "video": parsed["video"],
        "audio": parsed["audio"],
        "streams": streams,
        "format": {"duration": str(parsed["duration"])},
        "probe_backend": "ffmpeg_inspect",
    }


def verify_media_decodable(media_path: Union[str, Path], timeout: int = 60) -> Tuple[bool, str]:
    """
    Verify that a media file can be cleanly decoded from start to finish by FFmpeg.
    Returns (is_valid, error_message).
    """
    path = Path(media_path)
    if not path.exists() or not path.is_file():
        return False, f"File not found: {path}"
    if path.stat().st_size == 0:
        return False, f"File is empty (0 bytes): {path}"

    try:
        ffmpeg_exe = get_ffmpeg_executable()
        cmd = [
            ffmpeg_exe,
            "-v", "error",
            "-i", str(path),
            "-f", "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode != 0:
            return False, (res.stderr or "FFmpeg decode returned non-zero exit code").strip()[:300]
        if res.stderr and res.stderr.strip():
            return False, res.stderr.strip()[:300]
        return True, ""
    except Exception as exc:
        return False, str(exc)

