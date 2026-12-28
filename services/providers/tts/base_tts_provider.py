"""
DubSync AI - TTS Provider Interface
Module: services/providers/tts/base_tts_provider.py
"""

from abc import abstractmethod
from typing import Dict, Any, List, Optional
from services.providers.base_provider import BaseAIProvider
from services.tts.voice_registry import VoiceProfile


class BaseTTSProvider(BaseAIProvider):
    """Abstract interface for Text-to-Speech (TTS) synthesis providers."""

    SUPPORTED_TARGET_LANGUAGES = {"hi": "Hindi", "kn": "Kannada"}

    def __init__(
        self,
        name: str,
        model_key: str,
        is_commercial_cleared: bool = True,
        license_name: str = "MIT License / CC-BY-4.0"
    ):
        super().__init__(
            name=name,
            component="tts",
            model_key=model_key,
            is_commercial_cleared=is_commercial_cleared,
            license_name=license_name
        )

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
        """Synthesizes text into standardized 16kHz mono WAV audio."""
        pass
