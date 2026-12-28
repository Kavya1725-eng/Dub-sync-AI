"""
DubSync AI - Commercial Acoustic Diarization Provider
Module: services/providers/diarization/acoustic_clustering_provider.py
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from services.providers.diarization.base_diarization_provider import BaseDiarizationProvider
from services.diarization_service import SpeakerDiarizationService, SpeakerSegment
from utils.logger import logger


class AcousticClusteringDiarizationProvider(BaseDiarizationProvider):
    """
    Commercially Cleared Acoustic Speaker Diarization Provider.
    Extracts MFCCs, Spectral Centroid, and Cosine Distance Clusters without gated models.
    """

    def __init__(self, min_speakers: Optional[int] = None, max_speakers: Optional[int] = None):
        super().__init__(
            name="acoustic_clustering",
            model_key="acoustic_diarization",
            is_commercial_cleared=True,
            license_name="BSD-3-Clause (Permissive Algorithmic)"
        )
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self._service: Optional[SpeakerDiarizationService] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        # Initialized without hf_token to force pure acoustic clustering
        self._service = SpeakerDiarizationService(
            hf_token=None,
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
        return self._service._diarize_acoustic_clustering(str(audio_path), asr_segments)

    def diarize_and_align_asr(
        self,
        audio_path: Union[str, Path],
        asr_segments: List[Dict[str, Any]],
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        diar_segments = self.diarize(audio_path, asr_segments)
        return self._service.assign_speakers_to_asr_segments(asr_segments, diar_segments)

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "Local Acoustic Clustering Diarizer",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": True,
            "deployment_mode_allowed": ["commercial", "academic"]
        }
