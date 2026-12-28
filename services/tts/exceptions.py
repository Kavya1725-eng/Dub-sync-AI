"""
Custom exceptions for the DubSync AI Text-to-Speech (TTS) Service subsystem.
"""


class TTSError(Exception):
    """Base exception for all Text-to-Speech service errors."""
    pass


class TTSLanguageError(TTSError, ValueError):
    """Raised when an unsupported or invalid target language is requested."""
    pass


class TTSSynthesisError(TTSError, RuntimeError):
    """Raised when audio synthesis fails during execution."""
    pass


class TTSProviderError(TTSError, RuntimeError):
    """Raised when a TTS provider is unavailable, invalid, or encounters an internal failure."""
    pass


class TTSProviderNotConfiguredError(TTSProviderError):
    """Raised when a commercial provider is requested without required credentials/configuration."""
    pass


class TTSStorageError(TTSError, IOError):
    """Raised when temporary/private audio storage operations fail."""
    pass


class TTSValidationError(TTSError, ValueError):
    """Raised when segment input or result validation fails."""
    pass
