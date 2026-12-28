"""
DubSync AI - Diarization Provider Interface
Module: services/providers/diarization/base_diarization_provider.py
"""

from abc import abstractmethod
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from services.providers.base_provider import BaseAIProvider
from services.diarization_service import SpeakerSegment


class BaseDiarizationProvider(BaseAIProvider):
    """Abstract interface for Speaker Diarization providers."""

    def __init__(
        self,
        name: str,
        model_key: str,
        is_commercial_cleared: bool = True,
        license_name: str = "BSD-3-Clause"
    ):
        super().__init__(
            name=name,
            component="diarization",
            model_key=model_key,
            is_commercial_cleared=is_commercial_cleared,
            license_name=license_name
        )

    @abstractmethod
    def diarize(
        self,
        audio_path: Union[str, Path],
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        """Performs speaker diarization on audio."""
        pass

    @abstractmethod
    def diarize_and_align_asr(
        self,
        audio_path: Union[str, Path],
        asr_segments: List[Dict[str, Any]],
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Diarizes audio and aligns speaker labels to ASR segments."""
        pass
