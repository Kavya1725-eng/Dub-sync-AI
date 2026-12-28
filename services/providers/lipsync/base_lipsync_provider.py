"""
DubSync AI - Lip Synchronization Provider Interface
Module: services/providers/lipsync/base_lipsync_provider.py
"""

from abc import abstractmethod
from typing import Dict, Any, Optional, Tuple, Callable
from services.providers.base_provider import BaseAIProvider


class BaseLipSyncProvider(BaseAIProvider):
    """Abstract interface for Lip-Sync providers."""

    def __init__(
        self,
        name: str,
        model_key: str,
        is_commercial_cleared: bool = False,
        license_name: str = "Research/Non-Commercial",
        modifies_mouth_pixels: bool = False
    ):
        super().__init__(
            name=name,
            component="lipsync",
            model_key=model_key,
            is_commercial_cleared=is_commercial_cleared,
            license_name=license_name
        )
        self.modifies_mouth_pixels = modifies_mouth_pixels


    @abstractmethod
    def synchronize(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generates lip-synchronized or audio-synchronized video."""
        pass
