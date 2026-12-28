"""
DubSync AI - Indic-TTS Provider (Commercially Permitted)
Module: services/providers/tts/indic_tts_provider.py
"""

from typing import Dict, Any, Optional
from services.providers.tts.base_tts_provider import BaseTTSProvider
from services.indic_tts_service import IndicTTSService
from services.tts.voice_registry import VoiceProfile


class IndicTTSProvider(BaseTTSProvider):
    """
    AI4Bharat Indic-TTS / FastPitch Multi-Speaker Synthesis Provider.
    Commercially Cleared (MIT License / CC-BY 4.0).
    """

    def __init__(self, target_sample_rate: int = 16000):
        super().__init__(
            name="indic_tts",
            model_key="indic_tts_fastpitch",
            is_commercial_cleared=True,
            license_name="MIT License / CC-BY-4.0"
        )
        self.target_sample_rate = target_sample_rate
        self._service: Optional[IndicTTSService] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._service = IndicTTSService(target_sample_rate=self.target_sample_rate)
        self.is_initialized = True
        return True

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
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.synthesize_speech(
            text=text,
            target_language=target_language,
            output_path=output_path,
            voice_profile=voice_profile,
            speaker_id=speaker_id,
            gender=gender,
            target_duration=target_duration
        )

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "AI4Bharat Indic-TTS FastPitch / HiFi-GAN",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": True,
            "deployment_mode_allowed": ["commercial", "academic"]
        }
