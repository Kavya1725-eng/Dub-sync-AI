"""
DubSync AI - Faster-Whisper ASR Provider
Module: services/providers/asr/faster_whisper_provider.py
"""

from typing import Dict, Any, Optional
from services.providers.asr.base_asr_provider import BaseASRProvider
from services.asr_service import ASRService
from utils.logger import logger


class FasterWhisperASRProvider(BaseASRProvider):
    """
    Faster-Whisper Speech Recognition Provider.
    Commercially Cleared (MIT License code and weights).
    """

    def __init__(
        self,
        model_size: str = "base",
        device: Optional[str] = None,
        compute_type: Optional[str] = None
    ):
        super().__init__(
            name="faster_whisper",
            model_key="faster_whisper_base",
            is_commercial_cleared=True,
            license_name="MIT License (OpenAI & Systran)"
        )
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._service: Optional[ASRService] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._service = ASRService(
            model_size=self.model_size,
            device=self.device,
            compute_type=self.compute_type
        )
        self.is_initialized = True
        return True

    def transcribe(self, audio_path: str, **kwargs) -> Any:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.transcribe(audio_path, **kwargs)

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "component": self.component,
            "model_size": self.model_size,
            "license": self.license_name,
            "commercial_use_allowed": self.is_commercial_cleared,
            "status": "ACTIVE_PRIMARY"
        }
