"""
Abstract Base Class and interface definitions for Text-to-Speech (TTS) providers.
Ensures provider independence and seamless enterprise commercial provider swap-out.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Set
from pathlib import Path

from services.tts.exceptions import TTSLanguageError, TTSSynthesisError
from utils.logger import logger


class BaseTTSProvider(ABC):
    """
    Abstract Base Class for all Text-to-Speech (TTS) providers in DubSync AI.

    Key Requirements:
    1. Input: Translated segment text + Target language ('hi' or 'kn').
    2. Output: Standardized 16kHz mono PCM WAV written to requested destination.
    3. Accurate audio metadata and duration measurement.
    4. Explicit target language allow-list enforcement.
    5. Clean error handling and graceful degradation.
    6. Commercial isolation for enterprise licensing and compliance.
    """

    SUPPORTED_TARGET_LANGUAGES: Dict[str, Dict[str, Any]] = {
        "hi": {
            "name": "Hindi",
            "locale": "hi-IN",
            "script": "Devanagari",
            "description": "Standard Hindi (Modern Standard Hindi)"
        },
        "kn": {
            "name": "Kannada",
            "locale": "kn-IN",
            "script": "Kannada",
            "description": "Standard Kannada (Karnataka)"
        }
    }

    LANGUAGE_ALIASES: Dict[str, str] = {
        "hi": "hi",
        "hin": "hi",
        "hindi": "hi",
        "hi-in": "hi",
        "hin_deva": "hi",
        "kn": "kn",
        "kan": "kn",
        "kannada": "kn",
        "kn-in": "kn",
        "kan_knda": "kn"
    }

    def __init__(self, target_sample_rate: int = 16000, **kwargs):
        self.sample_rate = target_sample_rate

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique identifier string for the provider (e.g. 'gtts', 'azure', 'elevenlabs', 'mock')."""
        pass

    @classmethod
    def validate_target_language(cls, target_lang: str) -> str:
        """
        Validates target language against explicit allow-list.

        Returns:
            str: Normalized canonical language code ('hi' or 'kn').

        Raises:
            TTSLanguageError: If the target language is not supported.
        """
        if not target_lang or not isinstance(target_lang, str):
            logger.error(f"TTS target language is missing or invalid: {target_lang}")
            raise TTSLanguageError(
                f"Invalid TTS target language '{target_lang}'. Must be one of: {list(cls.SUPPORTED_TARGET_LANGUAGES.keys())}."
            )

        cleaned_lang = target_lang.strip().lower()
        canonical = cls.LANGUAGE_ALIASES.get(cleaned_lang)

        if not canonical or canonical not in cls.SUPPORTED_TARGET_LANGUAGES:
            allowed = [f"'{k}' ({v['name']})" for k, v in cls.SUPPORTED_TARGET_LANGUAGES.items()]
            logger.error(f"Rejected unsupported TTS target language: '{target_lang}'. Supported: {allowed}")
            raise TTSLanguageError(
                f"TTS Target language '{target_lang}' is not supported. "
                f"DubSync AI TTS currently supports: {', '.join(allowed)}."
            )

        return canonical

    @abstractmethod
    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text into speech and exports audio to 16kHz mono WAV at output_path.

        Args:
            text: Translated text string.
            target_lang: Validated target language ('hi' or 'kn').
            output_path: Destination filesystem path for generated WAV audio.
            slow: Flag for slower speech cadence if supported.
            voice_config: Optional provider-specific voice options (voice_id, gender, pitch, rate).

        Returns:
            Dict[str, Any]: Audio metadata dict containing:
                - "duration": float (exact duration in seconds)
                - "sample_rate": int (e.g. 16000)
                - "channels": int (1 for mono)
                - "audio_format": str ("wav")
                - "size_bytes": int
                - "status": str ("completed" or "fallback_silence")
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if provider dependencies and credentials are valid and ready."""
        pass

    def health_check(self) -> Dict[str, Any]:
        """Provides runtime health status and diagnostic metadata for the provider."""
        return {
            "provider_name": self.provider_name,
            "available": self.is_available(),
            "supported_languages": list(self.SUPPORTED_TARGET_LANGUAGES.keys()),
            "sample_rate": self.sample_rate
        }

    def generate_silence(self, output_path: str, duration: float = 1.0) -> Dict[str, Any]:
        """
        Generates clean silent 16kHz mono PCM WAV audio as fallback or placeholder.
        """
        duration = max(0.1, float(duration))
        output_p = Path(output_path)
        output_p.parent.mkdir(parents=True, exist_ok=True)

        try:
            from pydub import AudioSegment
            silence = AudioSegment.silent(duration=int(duration * 1000), frame_rate=self.sample_rate)
            silence.set_channels(1).export(str(output_p), format="wav")
            file_size = output_p.stat().st_size if output_p.exists() else 0
            return {
                "duration": round(duration, 3),
                "sample_rate": self.sample_rate,
                "channels": 1,
                "audio_format": "wav",
                "size_bytes": file_size,
                "status": "fallback_silence"
            }
        except Exception as e:
            logger.error(f"Failed to generate silence WAV via PyDub: {e}. Writing minimal raw WAV header.")
            self._write_raw_silent_wav(str(output_p), duration, self.sample_rate)
            file_size = output_p.stat().st_size if output_p.exists() else 0
            return {
                "duration": round(duration, 3),
                "sample_rate": self.sample_rate,
                "channels": 1,
                "audio_format": "wav",
                "size_bytes": file_size,
                "status": "fallback_silence"
            }

    @staticmethod
    def _write_raw_silent_wav(output_path: str, duration: float, sample_rate: int) -> None:
        """Pure-Python raw WAV header writer if external audio libraries fail."""
        import wave
        import struct
        num_frames = int(duration * sample_rate)
        with wave.open(output_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            raw_silence = struct.pack("<h", 0) * num_frames
            wav_file.writeframes(raw_silence)
