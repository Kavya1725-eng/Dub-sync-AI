"""
TTS Provider Factory and Registry for DubSync AI.
Enables pluggable, runtime provider selection (gTTS, Azure, ElevenLabs, Google Cloud, Mock).
"""

import os
from typing import Dict, Type, Optional, Any, List

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSProviderError
from services.tts.providers.gtts_provider import GTTSProvider
from services.tts.providers.mock_provider import MockTTSProvider
from services.tts.providers.azure_provider import AzureTTSProvider
from services.tts.providers.elevenlabs_provider import ElevenLabsTTSProvider
from services.tts.providers.indicf5_provider import IndicF5TTSProvider
from services.tts.providers.google_cloud_provider import GoogleCloudTTSProvider
from services.tts.providers.edge_provider import EdgeTTSProvider
from services.tts.indic_tts_service import IndicTTSService
from services.tts.xtts_service import XTTSService
from utils.logger import logger


class TTSProviderFactory:
    """
    Factory for instantiating and configuring TTS providers.
    """

    _REGISTRY: Dict[str, Type[BaseTTSProvider]] = {
        "indicf5": IndicF5TTSProvider,
        "gtts": GTTSProvider,
        "mock": MockTTSProvider,
        "azure": AzureTTSProvider,
        "edge": EdgeTTSProvider,
        "edge_tts": EdgeTTSProvider,
        "elevenlabs": ElevenLabsTTSProvider,
        "google": GoogleCloudTTSProvider,
        "indic_tts": IndicTTSService,
        "xtts": XTTSService
    }

    @classmethod
    def register_provider(cls, name: str, provider_cls: Type[BaseTTSProvider]) -> None:
        """
        Registers a new custom or third-party TTS provider class.
        """
        if not issubclass(provider_cls, BaseTTSProvider):
            raise TypeError(f"Provider class '{provider_cls}' must inherit from BaseTTSProvider.")
        cls._REGISTRY[name.strip().lower()] = provider_cls
        logger.info(f"Registered new TTS provider: '{name.lower()}' ({provider_cls.__name__})")

    @classmethod
    def get_registered_providers(cls) -> List[str]:
        """Returns list of registered provider names."""
        return list(cls._REGISTRY.keys())

    @classmethod
    def create_provider(
        cls,
        provider_type: Optional[str] = None,
        target_sample_rate: int = 16000,
        **kwargs
    ) -> BaseTTSProvider:
        """
        Creates and returns a TTS provider instance.

        Args:
            provider_type: Provider identifier ('gtts', 'azure', 'elevenlabs', 'google', 'mock').
                           If None, reads 'TTS_PROVIDER' from environment (defaults to 'gtts').
            target_sample_rate: Target sample rate in Hz (default 16000).
            **kwargs: Additional provider-specific configuration arguments.

        Returns:
            BaseTTSProvider: Configured provider instance.

        Raises:
            TTSProviderError: If the requested provider is unknown or invalid.
        """
        resolved_type = (provider_type or os.getenv("TTS_PROVIDER", "indic_tts")).strip().lower()

        provider_cls = cls._REGISTRY.get(resolved_type)
        if not provider_cls:
            available = list(cls._REGISTRY.keys())
            raise TTSProviderError(
                f"Unknown TTS provider '{resolved_type}'. Available registered providers: {available}."
            )

        logger.info(f"Instantiating TTS provider: '{resolved_type}' (sample_rate={target_sample_rate}Hz)")
        return provider_cls(target_sample_rate=target_sample_rate, **kwargs)
