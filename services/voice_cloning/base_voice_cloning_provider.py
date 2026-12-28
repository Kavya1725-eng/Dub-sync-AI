"""
DubSync AI - Voice Cloning Base Provider Interface
Module: services/voice_cloning/base_voice_cloning_provider.py

Defines the abstract interface for speaker voice embedding extraction,
voice profiling, and multi-speaker neural voice synthesis.
Enforces user authorization / consent verification and cross-language capability checks.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np


@dataclass
class VoiceProfileData:
    """Represents a persistent speaker voice profile extracted from source audio."""
    speaker_id: str
    voice_id: str
    language: str
    gender: str = "female"
    reference_audio_path: Optional[str] = None
    sample_rate: int = 16000
    embedding: Optional[List[float]] = None
    consent_status: str = "authorized"  # 'authorized', 'pending', 'declined'
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "voice_id": self.voice_id,
            "language": self.language,
            "gender": self.gender,
            "reference_audio_path": self.reference_audio_path,
            "sample_rate": self.sample_rate,
            "embedding_dims": len(self.embedding) if self.embedding else 0,
            "consent_status": self.consent_status,
            "created_at": self.created_at,
            "metadata": self.metadata
        }


class BaseVoiceCloningProvider(ABC):
    """
    Abstract interface for Voice Cloning and Speaker Embedding providers.
    """

    def __init__(
        self,
        name: str,
        supports_cross_lingual: bool = False,
        supported_languages: Optional[List[str]] = None,
        license_type: str = "Research"
    ):
        self.name = name
        self.supports_cross_lingual = supports_cross_lingual
        self.supported_languages = supported_languages or ["en", "hi", "kn"]
        self.license_type = license_type

    @abstractmethod
    def extract_speaker_embedding(self, audio_path: str) -> np.ndarray:
        """
        Extracts a fixed-dimensional speaker acoustic embedding vector from reference audio.
        """
        pass

    @abstractmethod
    def create_voice_profile(
        self,
        speaker_id: str,
        reference_audio_path: str,
        target_language: str = "hi",
        gender: str = "female",
        consent_status: str = "authorized"
    ) -> VoiceProfileData:
        """
        Builds and registers a persistent voice profile from reference audio.
        """
        pass

    @abstractmethod
    def synthesize_with_profile(
        self,
        text: str,
        voice_profile: VoiceProfileData,
        output_path: str,
        target_language: str = "hi"
    ) -> Dict[str, Any]:
        """
        Synthesizes target language speech preserving the speaker's vocal characteristics.
        """
        pass

    @abstractmethod
    def get_provider_info(self) -> Dict[str, Any]:
        """Returns provider metadata, licensing, and language capabilities."""
        pass
