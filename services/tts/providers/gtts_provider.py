"""
Google Translate Text-to-Speech (gTTS) Provider for DubSync AI.
Synthesizes natural speech for Hindi ('hi') and Kannada ('kn') and converts to
standardized 16kHz mono PCM WAV format for downstream synchronization.
"""

import os
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSLanguageError, TTSSynthesisError
from utils.logger import logger


class GTTSProvider(BaseTTSProvider):
    """
    gTTS Implementation of BaseTTSProvider.

    Translates input text into speech for Hindi and Kannada with explicit network
    timeouts, bounded retries, partial-file cleanup, and WAV integrity verification.
    """

    DEFAULT_CONNECT_TIMEOUT = 10.0
    DEFAULT_GENERATION_TIMEOUT = 25.0
    DEFAULT_MAX_RETRIES = 1

    def __init__(
        self,
        target_sample_rate: int = 16000,
        connect_timeout: Optional[float] = None,
        generation_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.connect_timeout = float(
            connect_timeout if connect_timeout is not None else os.getenv("TTS_CONNECT_TIMEOUT", self.DEFAULT_CONNECT_TIMEOUT)
        )
        self.generation_timeout = float(
            generation_timeout if generation_timeout is not None else os.getenv("TTS_GENERATION_TIMEOUT", self.DEFAULT_GENERATION_TIMEOUT)
        )
        raw_retries = int(
            max_retries if max_retries is not None else os.getenv("TTS_GTTS_MAX_RETRIES", self.DEFAULT_MAX_RETRIES)
        )
        self.max_retries = max(0, min(2, raw_retries))

    @property
    def provider_name(self) -> str:
        return "gtts"

    def is_available(self) -> bool:
        """gTTS is available when the library is installed."""
        try:
            import gtts
            return True
        except ImportError:
            return False

    def _cleanup_file(self, path: Path) -> None:
        try:
            if path.exists():
                path.unlink(missing_ok=True)
        except Exception:
            pass

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text using gTTS and converts output to 16kHz mono WAV.
        Raises TTSSynthesisError if gTTS fails or produces empty output.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not text or not text.strip():
            logger.warning(f"Empty or whitespace text provided for TTS [{canonical_lang}]. Generating silence fallback.")
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3 = output_p.with_suffix(".temp_gtts.mp3")

        logger.info(f"gTTS synthesizing [{canonical_lang}] ({len(cleaned_text)} chars): '{cleaned_text[:40]}...'")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._cleanup_file(temp_mp3)
            try:
                from gtts import gTTS
                try:
                    tts = gTTS(
                        text=cleaned_text,
                        lang=canonical_lang,
                        slow=slow,
                        timeout=(self.connect_timeout, self.generation_timeout)
                    )
                except TypeError:
                    tts = gTTS(text=cleaned_text, lang=canonical_lang, slow=slow)

                tts.save(str(temp_mp3))
                if not temp_mp3.exists() or temp_mp3.stat().st_size == 0:
                    raise TTSSynthesisError("gTTS generated an empty MP3 file.")

                # Convert MP3 to 16kHz mono 16-bit PCM WAV using verified FFmpeg
                ffmpeg_converted = False
                try:
                    from utils.ffmpeg_utils import get_ffmpeg_executable
                    ffmpeg_exe = get_ffmpeg_executable()
                    cmd = [
                        ffmpeg_exe, "-y",
                        "-i", str(temp_mp3),
                        "-acodec", "pcm_s16le",
                        "-ar", str(self.sample_rate),
                        "-ac", "1",
                        str(output_p)
                    ]
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
                    if res.returncode == 0 and output_p.exists() and output_p.stat().st_size > 44:
                        ffmpeg_converted = True
                except Exception as fe:
                    logger.debug(f"FFmpeg conversion note: {fe}. Trying PyDub fallback.")

                if not ffmpeg_converted:
                    from pydub import AudioSegment
                    audio = AudioSegment.from_file(str(temp_mp3), format="mp3")
                    audio = audio.set_frame_rate(self.sample_rate).set_channels(1).set_sample_width(2)
                    audio.export(str(output_p), format="wav")

                if not output_p.exists() or output_p.stat().st_size <= 44:
                    raise TTSSynthesisError("gTTS WAV conversion resulted in an empty/corrupt file.")

                from services.tts.storage import TTSStorageManager
                storage_mgr = TTSStorageManager()
                meta = storage_mgr.get_audio_metadata(output_p)
                if float(meta.get("duration", 0.0)) <= 0.0:
                    raise TTSSynthesisError("gTTS produced 0.0s duration audio.")

                meta["status"] = "completed"
                meta["success"] = True
                logger.info(
                    f"gTTS synthesis completed for [{canonical_lang}]: duration={meta['duration']:.2f}s, "
                    f"size={meta['size_bytes']} bytes."
                )
                return meta

            except Exception as e:
                last_err = e
                logger.warning(
                    f"gTTS attempt {attempt + 1}/{self.max_retries + 1} failed for '{cleaned_text[:30]}...': {e}"
                )
                self._cleanup_file(temp_mp3)
                self._cleanup_file(output_p)
                if attempt < self.max_retries:
                    time.sleep(min(2.0, 0.5 * (2 ** attempt)))
            finally:
                self._cleanup_file(temp_mp3)

        self._cleanup_file(output_p)
        raise TTSSynthesisError(f"gTTS synthesis failed after {self.max_retries + 1} attempt(s): {last_err}")
