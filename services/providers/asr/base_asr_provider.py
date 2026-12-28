"""
DubSync AI - ASR Provider Interface
Module: services/providers/asr/base_asr_provider.py
"""

from abc import abstractmethod
from typing import Dict, Any, List, Optional
from services.providers.base_provider import BaseAIProvider


class BaseASRProvider(BaseAIProvider):
    """Abstract interface for Speech Recognition (ASR) providers."""

    def __init__(
        self,
        name: str,
        model_key: str = "faster_whisper_base",
        is_commercial_cleared: bool = True,
        license_name: str = "MIT License"
    ):
        super().__init__(
            name=name,
            component="asr",
            model_key=model_key,
            is_commercial_cleared=is_commercial_cleared,
            license_name=license_name
        )

    @abstractmethod
    def transcribe(self, audio_path: str, **kwargs) -> Any:
        """Transcribes audio file to timestamped segments."""
        pass
