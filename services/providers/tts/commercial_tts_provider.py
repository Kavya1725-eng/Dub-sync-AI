"""
DubSync AI - Commercial Cloud / Neural TTS Provider
Module: services/providers/tts/commercial_tts_provider.py
"""

from typing import Dict, Any, Optional
from services.providers.tts.base_tts_provider import BaseTTSProvider
from services.providers.tts.indic_tts_provider import IndicTTSProvider
from services.tts.voice_registry import VoiceProfile


class CommercialTTSProvider(BaseTTSProvider):
    """
    Commercial-Safe Production TTS Provider.
    Enforces commercial-safe synthesis using Indic-TTS (MIT / CC-BY 4.0) or Cloud TTS API.
    """

    def __init__(self, target_sample_rate: int = 16000):
        super().__init__(
            name="commercial_tts",
            model_key="indic_tts_fastpitch",
            is_commercial_cleared=True,
            license_name="MIT License / Commercial Cloud TTS"
        )
        self._delegate = IndicTTSProvider(target_sample_rate=target_sample_rate)

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        return self._delegate.initialize()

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
        return self._delegate.synthesize_speech(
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
            "name": "Commercial Indic / Cloud TTS",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": True,
            "deployment_mode_allowed": ["commercial", "academic"]
        }
