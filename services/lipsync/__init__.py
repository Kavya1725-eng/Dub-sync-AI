"""
DubSync AI - Lip Synchronization Provider Package
Module: services/lipsync/__init__.py
"""

from services.lipsync.base_lipsync_provider import (
    BaseLipSyncProvider,
    LipSyncLicenseViolationError,
    LipSyncProviderError
)
from services.lipsync.wav2lip_provider import Wav2LipProvider
from services.lipsync.advanced_lipsync_provider import AdvancedLipSyncProvider
from services.lipsync.musetalk_provider import MuseTalkLipSyncProvider


def get_lipsync_provider(
    provider_name: str = "wav2lip",
    checkpoint_path: str = None,
    device: str = None,
    deployment_mode: str = "research"
) -> BaseLipSyncProvider:
    """
    Factory function returning the configured LipSync provider instance.
    """
    p_name = (provider_name or "wav2lip").lower().strip()
    if p_name == "wav2lip":
        return Wav2LipProvider(checkpoint_path=checkpoint_path, device=device)
    elif p_name in ("musetalk", "muse-talk", "muse_talk"):
        return MuseTalkLipSyncProvider(
            checkpoint_path=checkpoint_path,
            device=device,
            deployment_mode=deployment_mode
        )
    elif p_name in ("sync3", "sync-3", "advanced", "omnihuman", "latentsync"):
        return AdvancedLipSyncProvider(
            provider_name=p_name,
            checkpoint_path=checkpoint_path,
            device=device,
            deployment_mode=deployment_mode
        )
    else:
        # Default fallback to Wav2Lip
        return Wav2LipProvider(checkpoint_path=checkpoint_path, device=device)


__all__ = [
    "BaseLipSyncProvider",
    "LipSyncLicenseViolationError",
    "LipSyncProviderError",
    "Wav2LipProvider",
    "MuseTalkLipSyncProvider",
    "AdvancedLipSyncProvider",
    "get_lipsync_provider"
]
