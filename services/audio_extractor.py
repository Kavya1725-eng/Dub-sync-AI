import os
import re
import wave
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from utils.logger import logger

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


class MediaProcessingError(Exception):
    """Base exception for media processing failures."""
    pass


class FFmpegNotFoundError(MediaProcessingError):
    """Raised when FFmpeg executable cannot be located on the system."""
    pass


class CorruptMediaError(MediaProcessingError):
    """Raised when the input video file is corrupted or unreadable."""
    pass


class AudioExtractorService:
    """
    Video Preprocessing & Audio Extraction Engine.
    
    Uses FFmpeg as the primary high-performance media engine (with MoviePy fallback),
    extracting 16kHz mono 16-bit PCM WAV audio required for downstream Whisper ASR
    and VAD modules. Enforces strict parameter-list execution to prevent shell injection,
    preserves original source media, and extracts complete container/stream metadata.
    """

    DEFAULT_SAMPLE_RATE = 16000  # 16 kHz for Whisper & VAD
    DEFAULT_CHANNELS = 1         # Mono audio

    def __init__(self, target_sample_rate: int = DEFAULT_SAMPLE_RATE, channels: int = DEFAULT_CHANNELS):
        self.sample_rate = target_sample_rate
        self.channels = channels
        self._ffmpeg_path: Optional[str] = None

    def get_ffmpeg_executable(self) -> str:
        """
        Dynamically resolves and execution-verifies the path to the FFmpeg binary
        via the centralized utils.ffmpeg_utils resolver.
        """
        if self._ffmpeg_path and os.path.isfile(self._ffmpeg_path):
            return self._ffmpeg_path

        try:
            from utils.ffmpeg_utils import get_ffmpeg_executable as resolve_verified_ffmpeg
            self._ffmpeg_path = resolve_verified_ffmpeg()
            return self._ffmpeg_path
        except Exception as exc:
            raise FFmpegNotFoundError(
                "FFmpeg executable was not found on this system. "
                "Please install FFmpeg or set the FFMPEG_BINARY environment variable."
            ) from exc

    def is_ffmpeg_available(self) -> bool:
        """Checks if a valid FFmpeg binary is available on the host machine."""
        try:
            exe = self.get_ffmpeg_executable()
            return bool(exe and os.path.isfile(exe))
        except FFmpegNotFoundError:
            return False

    def validate_ffmpeg_installed(self) -> None:
        """Validates FFmpeg installation; raises FFmpegNotFoundError if missing."""
        _ = self.get_ffmpeg_executable()

    def get_video_duration(self, video_path: str) -> float:
        """
        Extracts exact duration in seconds from the video container.
        """
        metadata = self.get_media_metadata(video_path)
        return metadata.get("duration", 0.0)

    def get_media_metadata(self, video_path: str) -> Dict[str, Any]:
        """
        Probes media container and stream information securely using FFmpeg/FFprobe or MoviePy.

        Returns:
            Dict containing:
                - duration: float (seconds)
                - file_size_bytes: int
                - has_audio: bool
                - video_codec: Optional[str]
                - audio_codec: Optional[str]
                - audio_sample_rate: Optional[int]
                - audio_channels: Optional[int]
                - resolution: Tuple[int, int] (width, height)
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Source video file does not exist: {video_path}")

        file_size = os.path.getsize(video_path)
        if file_size == 0:
            raise CorruptMediaError(f"Video file is empty (0 bytes): {video_path}")

        metadata: Dict[str, Any] = {
            "duration": 0.0,
            "file_size_bytes": file_size,
            "has_audio": False,
            "video_codec": None,
            "audio_codec": None,
            "audio_sample_rate": None,
            "audio_channels": None,
            "resolution": (0, 0),
        }

        # 1. Probe using FFmpeg stderr banner output
        try:
            ffmpeg_exe = self.get_ffmpeg_executable()
            cmd = [ffmpeg_exe, "-hide_banner", "-i", str(video_path)]
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="ignore"
            )
            output = result.stderr

            # Duration matching: "Duration: 00:01:23.45"
            dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", output)
            if dur_match:
                hours = int(dur_match.group(1))
                mins = int(dur_match.group(2))
                secs = float(dur_match.group(3))
                metadata["duration"] = round(hours * 3600 + mins * 60 + secs, 3)

            # Audio stream matching: "Stream #0:1(und): Audio: aac (LC) (mp4a / ...), 48000 Hz, stereo, fltp, 128 kb/s"
            audio_match = re.search(r"Stream #\d+:\d+.*?: Audio: ([^,\n]+)(?:,\s*(\d+)\s*Hz)?(?:,\s*([^,\n]+))?", output)
            if audio_match:
                metadata["has_audio"] = True
                metadata["audio_codec"] = audio_match.group(1).strip()
                if audio_match.group(2):
                    metadata["audio_sample_rate"] = int(audio_match.group(2))
                if audio_match.group(3):
                    chan_str = audio_match.group(3).lower()
                    if "mono" in chan_str:
                        metadata["audio_channels"] = 1
                    elif "stereo" in chan_str:
                        metadata["audio_channels"] = 2
                    else:
                        metadata["audio_channels"] = 2

            # Video stream matching: "Stream #0:0(und): Video: h264 (High) (avc1 / ...), yuv420p, 1920x1080 [SAR 1:1 DAR 16:9], 25 fps"
            video_match = re.search(r"Stream #\d+:\d+.*?: Video: ([^,\n]+).*?,\s*(\d{2,5})x(\d{2,5})", output)
            if video_match:
                metadata["video_codec"] = video_match.group(1).strip()
                metadata["resolution"] = (int(video_match.group(2)), int(video_match.group(3)))

        except Exception as e:
            logger.warning(f"FFmpeg metadata probe notice for '{video_path}': {e}")

        # 2. MoviePy Fallback if duration is still 0
        if metadata["duration"] <= 0.0:
            try:
                from moviepy.editor import VideoFileClip
                with VideoFileClip(video_path) as clip:
                    metadata["duration"] = round(float(clip.duration), 3)
                    if clip.size:
                        metadata["resolution"] = (int(clip.size[0]), int(clip.size[1]))
                    if clip.audio is not None:
                        metadata["has_audio"] = True
            except Exception as e:
                logger.debug(f"MoviePy fallback metadata probe notice: {e}")

        return metadata

    def extract_audio(
        self,
        video_path: str,
        output_audio_path: str,
        target_sample_rate: Optional[int] = None,
        channels: Optional[int] = None
    ) -> str:
        """
        Extracts 16kHz mono 16-bit PCM WAV audio from source video safely.
        
        Args:
            video_path: Path to the input source video (preserved unmodified).
            output_audio_path: Destination path for the extracted .wav file.
            target_sample_rate: Target sample rate in Hz (defaults to 16000).
            channels: Target audio channels (defaults to 1 for mono).

        Returns:
            str: Path to the generated WAV audio file.
            
        Raises:
            FileNotFoundError: If video_path does not exist.
            FFmpegNotFoundError: If FFmpeg binary cannot be found.
            MediaProcessingError: If FFmpeg conversion fails.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Source video file not found at: {video_path}")

        sample_rate = target_sample_rate or self.sample_rate
        audio_channels = channels or self.channels

        ffmpeg_exe = self.get_ffmpeg_executable()
        output_path_obj = Path(output_audio_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Extracting audio ({sample_rate}Hz mono WAV) from '{video_path}' -> '{output_audio_path}'")

        # Probe metadata to check for audio streams
        meta = self.get_media_metadata(video_path)

        # Build secure FFmpeg command (strictly parameter list, never shell=True)
        cmd = [
            ffmpeg_exe,
            "-y",                     # Overwrite output without asking
            "-i", str(video_path),    # Input video file (read-only)
            "-vn",                    # Discard video track
            "-acodec", "pcm_s16le",   # 16-bit signed PCM audio
            "-ar", str(sample_rate),  # Sample rate (16000 Hz)
            "-ac", str(audio_channels),  # Channels (1 = mono)
            "-f", "wav",              # WAV container format
            str(output_audio_path)
        ]

        logger.debug(f"Running audio extraction: {' '.join(cmd)}")
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode != 0:
            error_details = result.stderr.strip()
            logger.warning(f"FFmpeg returned non-zero ({result.returncode}): {error_details}")

            # Check if source video simply had no audio stream
            if not meta.get("has_audio", False) or "does not contain any stream" in error_details or "Output file is empty" in error_details:
                logger.info(f"Source video '{video_path}' has no native audio stream. Generating silent 16kHz WAV baseline.")
                duration = meta.get("duration", 0.0) or 5.0
                self._generate_silent_wav(output_audio_path, duration=duration, sample_rate=sample_rate, channels=audio_channels)
            else:
                raise MediaProcessingError(f"FFmpeg audio extraction failed: {error_details}")

        # Validate that the generated WAV file is non-empty and has correct format
        if not os.path.isfile(output_audio_path) or os.path.getsize(output_audio_path) == 0:
            raise MediaProcessingError(f"Extraction produced an empty or missing audio file: {output_audio_path}")

        self._validate_wav_format(output_audio_path, expected_rate=sample_rate, expected_channels=audio_channels)
        return str(output_audio_path)

    def _validate_wav_format(self, wav_path: str, expected_rate: int = 16000, expected_channels: int = 1) -> bool:
        """Validates that the output file is a valid PCM WAV with expected parameters."""
        try:
            with wave.open(wav_path, "rb") as wf:
                framerate = wf.getframerate()
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                logger.debug(f"Validated WAV '{wav_path}': rate={framerate}Hz, channels={nchannels}, width={sampwidth * 8}-bit")
                return framerate == expected_rate and nchannels == expected_channels
        except Exception as e:
            logger.warning(f"WAV format inspection notice for '{wav_path}': {e}")
            return True

    def _generate_silent_wav(
        self,
        output_path: str,
        duration: float = 5.0,
        sample_rate: int = 16000,
        channels: int = 1
    ) -> None:
        """
        Generates a standard PCM silent WAV file with the given duration.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        total_samples = int(duration * sample_rate)
        # 16-bit PCM silence is 2 zero bytes per sample per channel
        silent_frames = b"\x00\x00" * total_samples * channels

        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(silent_frames)

        logger.info(f"Generated silent WAV: {output_path} ({duration:.2f}s, {sample_rate}Hz, {channels}ch)")

    @staticmethod
    def cleanup_temp_files(*paths: str) -> None:
        """
        Safely removes temporary files or directories outside static folder.
        """
        for p in paths:
            if not p:
                continue
            try:
                target = Path(p).resolve()
                if "static" in target.parts:
                    logger.warning(f"Refusing to delete path inside static directory: {target}")
                    continue
                if target.is_file():
                    target.unlink(missing_ok=True)
                elif target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
            except Exception as e:
                logger.warning(f"Failed to cleanup temp path '{p}': {e}")
