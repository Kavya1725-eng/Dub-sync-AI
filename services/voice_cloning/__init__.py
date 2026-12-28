"""
DubSync AI - Voice Cloning & Speaker Identity Package
Module: services/voice_cloning/__init__.py
"""

from services.voice_cloning.base_voice_cloning_provider import (
    BaseVoiceCloningProvider,
    VoiceProfileData
)
from services.voice_cloning.voice_profile_service import (
    VoiceProfileService,
    voice_profile_service
)
from services.voice_cloning.voice_clone_registry import (
    VoiceCloneRegistry,
    voice_clone_registry
)
from services.voice_cloning.speaker_voice_registry import (
    SpeakerVoiceRegistry,
    SpeakerVoiceRecord,
    speaker_voice_registry
)

__all__ = [
    "BaseVoiceCloningProvider",
    "VoiceProfileData",
    "VoiceProfileService",
    "voice_profile_service",
    "VoiceCloneRegistry",
    "voice_clone_registry",
    "SpeakerVoiceRegistry",
    "SpeakerVoiceRecord",
    "speaker_voice_registry"
]

