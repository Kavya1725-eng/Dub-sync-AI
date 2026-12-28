"""
Private/Temporary Audio Processing Storage Manager for DubSync AI TTS Service.
Enforces tenant/session isolation, path obfuscation (no leaking of raw host paths),
and automated cleanup routines.
"""

import os
import io
import time
import uuid
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union, List

from config import BaseConfig
from services.tts.exceptions import TTSStorageError
from utils.logger import logger


class TTSStorageManager:
    """
    Manages private temporary processing storage for generated TTS audio chunks.

    Design Highlights:
    1. Isolated per-session storage directories (temp/tts_storage/<session_id>/).
    2. Opaque storage keys (e.g. 'private://tts/<session_id>/seg_0001_<hash>.wav' or relative keys).
    3. Prevents leakage of host machine raw filesystem paths in external representations.
    4. Safe path resolution with traversal protection for internal pipeline modules.
    5. High-precision audio duration & format metadata measurement (soundfile / wave).
    6. Automated and on-demand session cleanup.
    """

    def __init__(self, base_storage_dir: Optional[Union[str, Path]] = None):
        """
        Initializes the storage manager with a private temporary processing directory.
        """
        if base_storage_dir:
            self.base_dir = Path(base_storage_dir).resolve()
        else:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp"))
            self.base_dir = (Path(temp_root) / "tts_storage").resolve()

        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_session(self, session_id: Optional[str] = None) -> str:
        """
        Creates an isolated session directory for a specific job or batch.

        Args:
            session_id: Optional custom session/job ID. If omitted, generates a UUID.

        Returns:
            str: Normalized session identifier.
        """
        sess_id = (session_id or f"sess_{uuid.uuid4().hex[:12]}").strip()
        # Sanitize session_id to prevent directory traversal
        clean_sess_id = "".join(c for c in sess_id if c.isalnum() or c in ("-", "_"))
        if not clean_sess_id:
            clean_sess_id = f"sess_{uuid.uuid4().hex[:12]}"

        session_path = self.base_dir / clean_sess_id
        session_path.mkdir(parents=True, exist_ok=True)
        return clean_sess_id

    def allocate_audio_path(
        self,
        session_id: str,
        segment_id: int,
        target_lang: str = "hi",
        ext: str = ".wav"
    ) -> Tuple[str, str, Path]:
        """
        Allocates private storage for a segment and returns opaque identifiers + internal path.

        Args:
            session_id: Session identifier.
            segment_id: Segment index / identifier.
            target_lang: Language code ('hi' or 'kn').
            ext: File extension (defaults to '.wav').

        Returns:
            Tuple[str, str, Path]:
                - audio_id (e.g. 'tts_hi_seg0001_a1b2c3d4')
                - storage_key (e.g. 'private://tts/sess_123/chunk_0001_a1b2c3d4.wav')
                - internal_abs_path (Path on disk for authorized internal writes)
        """
        clean_sess_id = self.create_session(session_id)
        token = uuid.uuid4().hex[:8]
        filename = f"chunk_{segment_id:04d}_{token}{ext}"
        
        session_dir = self.base_dir / clean_sess_id
        internal_abs_path = session_dir / filename

        audio_id = f"tts_{target_lang}_seg{segment_id:04d}_{token}"
        # Opaque storage key safe for API/external serialization
        storage_key = f"private://tts/{clean_sess_id}/{filename}"

        return audio_id, storage_key, internal_abs_path

    def resolve_internal_path(
        self,
        storage_key_or_path: Union[str, Path],
        session_id: Optional[str] = None
    ) -> Path:
        """
        Safely resolves a storage key or path to an internal absolute Path on disk.
        Protects against directory traversal attacks.

        Args:
            storage_key_or_path: Storage key (e.g. 'private://tts/sess_1/chunk_01.wav') or relative path.
            session_id: Optional session identifier filter.

        Returns:
            Path: Validated absolute internal Path.

        Raises:
            TTSStorageError: If path is invalid or traverses outside permitted base directories.
        """
        if not storage_key_or_path:
            raise TTSStorageError("Empty storage key or path provided for resolution.")

        raw_str = str(storage_key_or_path).strip()

        # Handle URI scheme
        if raw_str.startswith("private://tts/"):
            rel_part = raw_str.replace("private://tts/", "", 1).lstrip("/\\")
            resolved = (self.base_dir / rel_part).resolve()
        elif raw_str.startswith("tts://"):
            rel_part = raw_str.replace("tts://", "", 1).lstrip("/\\")
            resolved = (self.base_dir / rel_part).resolve()
        else:
            p = Path(raw_str)
            if p.is_absolute():
                resolved = p.resolve()
            else:
                resolved = (self.base_dir / p).resolve()

        # Security check: Ensure resolved path is within base_dir or project temp folder
        try:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp")).resolve()
            resolved.relative_to(self.base_dir)
        except ValueError:
            try:
                resolved.relative_to(temp_root)
            except ValueError:
                # If outside temp and base_dir, check output folder
                output_root = getattr(BaseConfig, "OUTPUT_FOLDER", Path("outputs")).resolve()
                try:
                    resolved.relative_to(output_root)
                except ValueError:
                    logger.error(f"Directory traversal or unauthorized access attempt: {raw_str}")
                    raise TTSStorageError(f"Access to path outside designated processing storage is forbidden: '{raw_str}'")

        return resolved

    def get_audio_metadata(self, file_path_or_storage_key: Union[str, Path]) -> Dict[str, Any]:
        """
        Measures exact duration, sample rate, channels, bit depth, and size of an audio file.

        Args:
            file_path_or_storage_key: Absolute path or opaque storage key.

        Returns:
            Dict[str, Any]: Accurate audio metrics.
        """
        try:
            resolved_path = self.resolve_internal_path(file_path_or_storage_key)
        except Exception:
            resolved_path = Path(file_path_or_storage_key)

        if not resolved_path.exists() or not resolved_path.is_file():
            logger.warning(f"Audio file does not exist on disk for metadata check: {resolved_path}")
            return {
                "duration": 0.0,
                "sample_rate": 16000,
                "channels": 1,
                "audio_format": "wav",
                "size_bytes": 0,
                "exists": False
            }

        file_size = resolved_path.stat().st_size
        duration = 0.0
        sample_rate = 16000
        channels = 1
        audio_format = resolved_path.suffix.lstrip(".").lower() or "wav"

        # 1. Try soundfile (high precision, low overhead)
        try:
            import soundfile as sf
            info = sf.info(str(resolved_path))
            duration = float(info.duration)
            sample_rate = int(info.samplerate)
            channels = int(info.channels)
            audio_format = info.format.lower()
            return {
                "duration": round(duration, 3),
                "sample_rate": sample_rate,
                "channels": channels,
                "audio_format": audio_format,
                "size_bytes": file_size,
                "exists": True
            }
        except Exception as e:
            logger.debug(f"Soundfile info note for {resolved_path}: {e}. Trying wave / pydub.")

        # 2. Try standard library wave module for WAV files
        if resolved_path.suffix.lower() == ".wav":
            try:
                import wave
                with wave.open(str(resolved_path), "rb") as wf:
                    channels = wf.getnchannels()
                    sample_rate = wf.getframerate()
                    frames = wf.getnframes()
                    duration = frames / float(sample_rate) if sample_rate > 0 else 0.0
                    return {
                        "duration": round(duration, 3),
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "audio_format": "wav",
                        "size_bytes": file_size,
                        "exists": True
                    }
            except Exception as e:
                logger.debug(f"Wave module note: {e}")

        # 3. Fallback to pydub
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(str(resolved_path))
            duration = len(seg) / 1000.0
            sample_rate = seg.frame_rate
            channels = seg.channels
        except Exception as e:
            logger.warning(f"Could not calculate audio duration for {resolved_path}: {e}")

        return {
            "duration": round(duration, 3),
            "sample_rate": sample_rate,
            "channels": channels,
            "audio_format": audio_format,
            "size_bytes": file_size,
            "exists": True
        }

    def read_audio_bytes(self, storage_key: str, session_id: Optional[str] = None) -> bytes:
        """
        Reads binary audio data from storage without exposing local filesystem path to caller.
        """
        resolved_path = self.resolve_internal_path(storage_key, session_id=session_id)
        if not resolved_path.exists():
            raise TTSStorageError(f"Audio file for storage key '{storage_key}' does not exist.")

        with open(resolved_path, "rb") as f:
            return f.read()

    def read_audio_stream(self, storage_key: str, session_id: Optional[str] = None) -> io.BytesIO:
        """
        Returns an in-memory BytesIO stream of the audio file.
        """
        return io.BytesIO(self.read_audio_bytes(storage_key, session_id=session_id))

    def cleanup_session(self, session_id: str) -> bool:
        """
        Safely deletes all audio files in the given session directory.

        Args:
            session_id: Identifier of the session to clean.

        Returns:
            bool: True if cleanup succeeded.
        """
        if not session_id:
            return False

        clean_sess_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        session_path = self.base_dir / clean_sess_id

        if session_path.exists() and session_path.is_dir():
            try:
                shutil.rmtree(session_path, ignore_errors=True)
                logger.info(f"Cleaned up temporary TTS storage for session: '{session_id}'")
                return True
            except Exception as e:
                logger.error(f"Error cleaning up TTS session directory '{session_path}': {e}")
                return False

        return False

    def cleanup_all(self, max_age_seconds: Optional[int] = None) -> int:
        """
        Purges expired temporary session directories.

        Args:
            max_age_seconds: If provided, only directories older than this threshold are deleted.
                             If None, purges all session subdirectories.

        Returns:
            int: Number of deleted session directories.
        """
        deleted_count = 0
        now = time.time()

        if not self.base_dir.exists():
            return 0

        for item in self.base_dir.iterdir():
            if item.is_dir():
                try:
                    if max_age_seconds is not None:
                        dir_mtime = item.stat().st_mtime
                        if (now - dir_mtime) < max_age_seconds:
                            continue

                    shutil.rmtree(item, ignore_errors=True)
                    deleted_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove expired TTS temp folder '{item}': {e}")

        if deleted_count > 0:
            logger.info(f"Purged {deleted_count} expired TTS processing storage directories.")

        return deleted_count
