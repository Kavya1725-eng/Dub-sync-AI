"""
DubSync AI - Wav2Lip Provider Implementation
Module: services/lipsync/wav2lip_provider.py

Encapsulates the Wav2Lip GAN / SD neural engine within the standard BaseLipSyncProvider interface.
Supports GPU acceleration (CUDA 12.4 + FP16 mixed precision), streaming frame extraction,
and robust verification fallbacks.
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Callable

from services.lipsync.base_lipsync_provider import BaseLipSyncProvider, LipSyncProviderError
from services.lipsync_service import LipSyncService, LipSyncResult, LipSyncProgress
from utils.logger import logger
from config import BaseConfig


class Wav2LipProvider(BaseLipSyncProvider):
    """
    Wav2Lip / Wav2Lip-GAN neural lip-synchronization provider.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 48
    ):
        ckpt = checkpoint_path or BaseConfig.WAV2LIP_CHECKPOINT_PATH
        dev = device or ("cuda" if BaseConfig.USE_CUDA else "cpu")
        super().__init__(
            name="wav2lip",
            checkpoint_path=ckpt,
            device=dev,
            is_commercial_cleared=False,  # Academic / Research license (LRS2 dataset restrictions)
            license_name="Academic/Non-Commercial (LRS2 Terms)"
        )
        self.batch_size = batch_size
        self._service: Optional[LipSyncService] = None

    def initialize(self) -> bool:
        """Initialize and warm up Wav2Lip model instance."""
        try:
            self._service = LipSyncService(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                batch_size=self.batch_size
            )
            # Check if model loaded
            if self._service.model is not None:
                self.is_initialized = True
                logger.info(f"Wav2LipProvider initialized on {self.device} with checkpoint {self.checkpoint_path}")
                return True
            else:
                logger.warning("Wav2Lip model weights not available; provider will operate in fallback mode.")
                self.is_initialized = False
                return False
        except Exception as e:
            logger.error(f"Failed to initialize Wav2LipProvider: {e}")
            self.is_initialized = False
            return False

    def validate(self) -> Tuple[bool, Optional[str]]:
        """Validate presence of checkpoint and PyTorch environment."""
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            return False, f"Wav2Lip checkpoint not found at: {self.checkpoint_path}"
        return True, None

    def synchronize(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Executes lip-sync synchronization."""
        if self._service is None:
            self.initialize()

        # Wrap progress callback
        cb = None
        if progress_callback:
            def _cb(p: LipSyncProgress):
                progress_callback(p.percentage, p.current_stage)
            cb = _cb

        quality_profile = kwargs.get("quality_profile", "standard")
        pad_bottom = kwargs.get("pad_bottom", 10)

        result: LipSyncResult = self._service.generate_lip_sync(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path,
            progress_callback=cb,
            quality_profile=quality_profile,
            pad_bottom=pad_bottom
        )

        return {
            "success": not result.is_fallback,
            "provider": self.name,
            "output_path": result.output_video_path,
            "duration": result.duration_seconds,
            "fps": result.fps,
            "resolution": f"{result.diagnostic_info.get('width', 848)}x{result.diagnostic_info.get('height', 392)}",
            "inference_time": result.processing_time_seconds,
            "sync_label": result.label,
            "is_fallback": result.is_fallback,
            "fallback_reason": result.fallback_reason,
            "frames_processed": result.processed_frames
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Returns Wav2Lip model metadata and license specifications."""
        return {
            "name": "Wav2Lip-GAN",
            "provider_key": "wav2lip",
            "repository": "https://github.com/Rudrabha/Wav2Lip",
            "architecture": "Expert Lip-Sync Discriminator + Generator",
            "license": "Non-Commercial Academic Research (Trained on LRS2)",
            "commercial_use_allowed": False,
            "supported_resolutions": ["96x96 face crop", "HD with streaming multiplexer"],
            "device": self.device,
            "recommended_gpu": "NVIDIA RTX 3050+ (4GB+ VRAM)",
            "cuda_supported": True,
            "windows_supported": True
        }
