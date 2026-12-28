"""
DubSync AI - Speaker Diarization Service
Module: services/speaker_diarization_service.py

Exposes standardized speaker diarization with GPU-first scheduling,
pyannote/speaker-diarization-community-1 integration, and acoustic clustering fallback.
Preserves speaker identity, timestamps, and confidence scores across video audio tracks.
"""

from typing import List, Dict, Any, Optional
from services.diarization_service import (
    SpeakerDiarizationService,
    SpeakerSegment,
    DiarizationError
)

__all__ = [
    "SpeakerDiarizationService",
    "SpeakerSegment",
    "DiarizationError"
]
