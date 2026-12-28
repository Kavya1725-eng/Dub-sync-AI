"""
DubSync AI - PyAnnote Diarization Provider (Academic / Review Required)
Module: services/providers/diarization/pyannote_provider.py
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from services.providers.diarization.base_diarization_provider import BaseDiarizationProvider
from services.diarization_service import SpeakerDiarizationService, SpeakerSegment
from utils.logger import logger


class PyAnnoteDiarizationProvider(BaseDiarizationProvider):
    """
    PyAnnote Neural Speaker Diarization Provider.
    Requires Hugging Face token and terms agreement.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        model_name: str = "pyannote/speaker-diarization-community-1",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ):
        super().__init__(
            name="pyannote",
            model_key="pyannote_diarization",
            is_commercial_cleared=False,
            license_name="MIT License (Code) / Gated Model Terms"
        )
        self.hf_token = hf_token
        self.model_name = model_name
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self._service: Optional[SpeakerDiarizationService] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._service = SpeakerDiarizationService(
            hf_token=self.hf_token,
            model_name=self.model_name,
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers
        )
        self.is_initialized = True
        return True

    def diarize(
        self,
        audio_path: Union[str, Path],
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.diarize(audio_path, asr_segments)

    def diarize_and_align_asr(
        self,
        audio_path: Union[str, Path],
        asr_segments: List[Dict[str, Any]],
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.diarize_and_align_asr(audio_path, asr_segments, output_json_path)

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "PyAnnote Speaker Diarization",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": False,
            "deployment_mode_allowed": ["academic", "research"]
        }
