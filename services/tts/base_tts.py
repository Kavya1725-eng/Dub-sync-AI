"""
DubSync AI - Base Text-to-Speech (TTS) Abstract Interface
Module: services/tts/base_tts.py

Defines the standard abstract contract for all TTS backends in DubSync AI.
Supports gender-aware, speaker-profile-aware, duration-constrained synthesis.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path

from services.tts.base import BaseTTSProvider
from services.tts.voice_registry import VoiceProfile
from services.tts.exceptions import TTSSynthesisError, TTSLanguageError
from utils.logger import logger


class BaseTTS(BaseTTSProvider):
    """
    Extended Base TTS Provider with multi-speaker voice profile and gender support.
    """

    @abstractmethod
    def synthesize_speech(
        self,
        text: str,
        target_language: str,
        output_path: str,
        voice_profile: Optional[VoiceProfile] = None,
        speaker_id: str = "SPEAKER_00",
        gender: str = "unknown",
        target_duration: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text into standardized 16kHz mono WAV audio.

        Args:
            text: Translated text string to synthesize.
            target_language: 'hi' or 'kn'.
            output_path: Path to save the synthesized WAV file.
            voice_profile: Optional VoiceProfile object containing preset params.
            speaker_id: ID of the speaker.
            gender: 'male', 'female', or 'unknown'.
            target_duration: Target speaking interval in seconds for duration control.

        Returns:
            Dict containing synthesis metadata (duration, sample_rate, voice_id, etc.).
        """
        pass

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Backward-compatible implementation of BaseTTSProvider.synthesize."""
        cfg = voice_config or {}
        spk_id = cfg.get("speaker_id", "SPEAKER_00")
        gender = cfg.get("gender") or cfg.get("speaker_gender", "unknown")
        target_dur = cfg.get("target_duration") or cfg.get("duration")
        return self.synthesize_speech(
            text=text,
            target_language=target_lang,
            output_path=output_path,
            voice_profile=None,
            speaker_id=spk_id,
            gender=gender,
            target_duration=target_dur
        )
