"""
DubSync AI Text-to-Speech (TTS) Service Package.
Provides provider-agnostic neural and synthetic speech synthesis for Hindi ('hi') and Kannada ('kn').
"""

from .base import BaseTTSProvider
from .base_tts import BaseTTS
from .storage import TTSStorageManager
from .factory import TTSProviderFactory
from .voice_registry import VoiceRegistry, VoiceProfile, voice_registry
from .duration_controller import DurationController
from .indic_tts_service import IndicTTSService
from .xtts_service import XTTSService
from .exceptions import (
    TTSError,
    TTSLanguageError,
    TTSSynthesisError,
    TTSProviderError,
    TTSProviderNotConfiguredError,
    TTSStorageError,
    TTSValidationError
)
from .providers import (
    GTTSProvider,
    MockTTSProvider,
    AzureTTSProvider,
    ElevenLabsTTSProvider,
    GoogleCloudTTSProvider
)

__all__ = [
    "BaseTTSProvider",
    "BaseTTS",
    "TTSStorageManager",
    "TTSProviderFactory",
    "VoiceRegistry",
    "VoiceProfile",
    "voice_registry",
    "DurationController",
    "IndicTTSService",
    "XTTSService",
    "GTTSProvider",
    "MockTTSProvider",
    "AzureTTSProvider",
    "ElevenLabsTTSProvider",
    "GoogleCloudTTSProvider",
    "TTSError",
    "TTSLanguageError",
    "TTSSynthesisError",
    "TTSProviderError",
    "TTSProviderNotConfiguredError",
    "TTSStorageError",
    "TTSValidationError"
]
