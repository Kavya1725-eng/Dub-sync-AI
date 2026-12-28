"""
DubSync AI - Wav2Lip Provider (Academic / Research Mode)
Module: services/providers/lipsync/wav2lip_provider.py
"""

from typing import Dict, Any, Optional, Callable
from services.providers.lipsync.base_lipsync_provider import BaseLipSyncProvider
from services.lipsync.wav2lip_provider import Wav2LipProvider as InternalWav2LipProvider
from utils.logger import logger


class Wav2LipProvider(BaseLipSyncProvider):
    """
    Wav2Lip / Wav2Lip-GAN Neural Lip-Sync Provider.
    Licensed for Non-Commercial Academic Research (Oxford LRS2 Dataset Terms).
    Permitted in 'academic' deployment mode only.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 48
    ):
        super().__init__(
            name="wav2lip",
            model_key="wav2lip_sd_gan",
            is_commercial_cleared=False,
            license_name="Non-Commercial Academic Research (Oxford LRS2)",
            modifies_mouth_pixels=True
        )
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.batch_size = batch_size
        self._delegate: Optional[InternalWav2LipProvider] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._delegate = InternalWav2LipProvider(
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            batch_size=self.batch_size
        )
        self.is_initialized = self._delegate.initialize()
        return self.is_initialized

    def synchronize(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        self.enforce_license_compliance()
        if self._delegate is None:
            self.initialize()
        res = self._delegate.synchronize(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path,
            progress_callback=progress_callback,
            **kwargs
        )
        res["modifies_mouth_pixels"] = True
        return res

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "Wav2Lip-GAN",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": False,
            "deployment_mode_allowed": ["academic", "research"],
            "modifies_mouth_pixels": True,
            "neural_viseme_generation": True
        }

