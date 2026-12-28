"""Isolated Phase 2G IndicF5 Voice Engine Adapter Package (DubSync AI).

Supports Hindi ('hi') and Kannada ('kn') ONLY.
Does NOT integrate with Flask, PostgreSQL, or Parler-TTS.
"""

from voice_engine.phase2g.adapter import (
    IndicF5Adapter,
    generate_speech,
    get_default_adapter,
    query_gpu_telemetry,
    shutdown_default_adapter,
)
from voice_engine.phase2g.config import (
    APPROVED_PROFILES,
    SUPPORTED_LANGUAGES,
    InferenceProfile,
    resolve_profile,
    validate_language,
)
from voice_engine.phase2g.exceptions import (
    AudioValidationError,
    CheckpointIntegrityError,
    InvalidInputTextError,
    ModelFilesMissingError,
    Phase2GError,
    ReferenceAudioError,
    SpeakerIsolationError,
    ThermalSafetyError,
    UnsupportedConfigurationError,
    UnsupportedLanguageError,
)

__all__ = [
    "APPROVED_PROFILES",
    "AudioValidationError",
    "CheckpointIntegrityError",
    "IndicF5Adapter",
    "InferenceProfile",
    "InvalidInputTextError",
    "ModelFilesMissingError",
    "Phase2GError",
    "ReferenceAudioError",
    "SUPPORTED_LANGUAGES",
    "SpeakerIsolationError",
    "ThermalSafetyError",
    "UnsupportedConfigurationError",
    "UnsupportedLanguageError",
    "generate_speech",
    "get_default_adapter",
    "query_gpu_telemetry",
    "resolve_profile",
    "shutdown_default_adapter",
    "validate_language",
]
