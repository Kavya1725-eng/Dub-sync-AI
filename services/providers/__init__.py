"""
DubSync AI - Provider Subsystem
Provides modular, decoupled AI engine interfaces for:
- ASR (Speech Recognition)
- Translation (Neural Machine Translation)
- TTS (Text-to-Speech Synthesis)
- Diarization (Speaker Diarization)
- Lip-Sync (Audio-Visual Lip Synchronization)
Enforces license clearance and dual academic vs commercial mode operation.
"""

from services.providers.base_provider import BaseAIProvider, CommercialLicenseViolationError
from services.providers.asr import BaseASRProvider, FasterWhisperASRProvider
from services.providers.translation import (
    BaseTranslationProvider,
    NLLBTranslationProvider,
    CommercialTranslationProvider
)
from services.providers.tts import (
    BaseTTSProvider,
    IndicTTSProvider,
    CommercialTTSProvider
)
from services.providers.diarization import (
    BaseDiarizationProvider,
    AcousticClusteringDiarizationProvider,
    PyAnnoteDiarizationProvider
)
from services.providers.lipsync import (
    BaseLipSyncProvider,
    Wav2LipProvider,
    CommercialLipSyncProvider
)

__all__ = [
    "BaseAIProvider",
    "CommercialLicenseViolationError",
    "BaseASRProvider",
    "FasterWhisperASRProvider",
    "BaseTranslationProvider",
    "NLLBTranslationProvider",
    "CommercialTranslationProvider",
    "BaseTTSProvider",
    "IndicTTSProvider",
    "CommercialTTSProvider",
    "BaseDiarizationProvider",
    "AcousticClusteringDiarizationProvider",
    "PyAnnoteDiarizationProvider",
    "BaseLipSyncProvider",
    "Wav2LipProvider",
    "CommercialLipSyncProvider"
]
