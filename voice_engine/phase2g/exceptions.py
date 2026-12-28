"""Custom typed exceptions for the isolated Phase 2G IndicF5 voice engine adapter."""

from __future__ import annotations


class Phase2GError(Exception):
    """Base error for all Phase 2G isolated adapter failures."""


class UnsupportedLanguageError(Phase2GError):
    """Raised when a language outside Hindi ('hi') and Kannada ('kn') is requested."""


class InvalidInputTextError(Phase2GError):
    """Raised when target or reference text is empty, non-string, or invalid."""


class SpeakerIsolationError(Phase2GError):
    """Raised on invalid speaker ID, missing reference, or cross-speaker substitution."""


class ReferenceAudioError(Phase2GError):
    """Raised when a speaker reference audio file is missing, unreadable, or invalid."""


class ModelFilesMissingError(Phase2GError):
    """Raised when required IndicF5 checkpoint or Vocos cache files are missing."""


class CheckpointIntegrityError(Phase2GError):
    """Raised when strict=True 447/447 safetensors reload or max_abs_diff == 0.0 fails."""


class UnsupportedConfigurationError(Phase2GError):
    """Raised when a forbidden or unsupported config/precision (e.g. C5 FP16, C6/C7) is requested."""


class AudioValidationError(Phase2GError):
    """Raised when generated audio fails NaN/Inf, emptiness, SR, channel, peak, or duration checks."""


class ThermalSafetyError(Phase2GError):
    """Raised immediately when GPU temperature reaches or exceeds the 85°C hard safety limit."""


class DurationOverflowWarningError(Phase2GError):
    """Optional exception type used if strict-fail-on-overflow mode is explicitly requested."""
