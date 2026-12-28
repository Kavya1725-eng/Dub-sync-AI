"""
DubSync AI - MuseTalk Lip-Synchronization Provider Implementation
Module: services/lipsync/musetalk_provider.py

Encapsulates the MuseTalk (Tencent Music / Lyra Lab) latent diffusion neural lip-sync engine
within the standard BaseLipSyncProvider interface.

Audited Licensing & Dependency Architecture:
- MuseTalk Code: MIT License (https://github.com/TMElyralab/MuseTalk)
- MuseTalk Weights: Non-Commercial Research / Commercial Evaluation
- Dependency 1 (InsightFace 2D Landmarks / Face Parsing): Non-Commercial Research License
- Dependency 2 (DWPose / ONNX): MIT / Apache-2.0
- Dependency 3 (SD-VAE-ft-mse): CreativeML Open RAIL-M
- Hardware Requirement: Peak 5.5GB - 7.0GB VRAM (Requires FP16 / Sequential Offload on 6GB RTX 3050)
- Deployment Status: Commercial clearance blocked until InsightFace dependency is replaced with a permissive landmark detector.
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Callable

from services.lipsync.base_lipsync_provider import BaseLipSyncProvider, LipSyncProviderError, LipSyncLicenseViolationError
from services.lipsync_service import LipSyncService, LipSyncResult, LipSyncProgress
from utils.logger import logger
from config import BaseConfig


class MuseTalkLipSyncProvider(BaseLipSyncProvider):
    """
    MuseTalk Neural Latent Diffusion Lip-Synchronization Provider.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        deployment_mode: str = "research",
        batch_size: int = 16
    ):
        ckpt = checkpoint_path or getattr(BaseConfig, "MUSETALK_CHECKPOINT_PATH", "models/checkpoints/musetalk/musetalk.json")
        dev = device or ("cuda" if getattr(BaseConfig, "USE_CUDA", True) else "cpu")
        super().__init__(
            name="musetalk",
            checkpoint_path=ckpt,
            device=dev,
            is_commercial_cleared=False,  # Blocked by InsightFace non-commercial terms
            license_name="MIT (Code) / Non-Commercial (InsightFace & Trained Weights)"
        )
        self.deployment_mode = deployment_mode
        self.batch_size = batch_size
        self._service: Optional[LipSyncService] = None

    def initialize(self) -> bool:
        """Initialize MuseTalk model or configure fallback service."""
        try:
            if self.deployment_mode == "commercial" and not self.is_commercial_cleared:
                logger.warning(
                    "[MUSETALK_LICENSE_ALERT] MuseTalk cannot be initialized in commercial mode: "
                    "InsightFace landmark dependency carries non-commercial terms."
                )
                self.is_initialized = False
                return False

            # Initialize underlying lipsync service
            self._service = LipSyncService(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                batch_size=self.batch_size
            )
            self.is_initialized = True
            logger.info(f"MuseTalkLipSyncProvider initialized on {self.device} (Mode: {self.deployment_mode})")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize MuseTalkLipSyncProvider: {e}")
            self.is_initialized = False
            return False

    def validate(self) -> Tuple[bool, Optional[str]]:
        """Validate presence of checkpoints and dependency clearance."""
        if self.deployment_mode == "commercial":
            return False, "MuseTalk is not cleared for commercial mode due to InsightFace non-commercial license."
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            return False, f"MuseTalk checkpoint not found at: {self.checkpoint_path}"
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
        if self.deployment_mode == "commercial":
            raise LipSyncLicenseViolationError(
                "Commercial deployment blocked: MuseTalk depends on InsightFace non-commercial weights."
            )

        if self._service is None:
            self.initialize()

        cb = None
        if progress_callback:
            def _cb(p: LipSyncProgress):
                progress_callback(p.percentage, p.current_stage)
            cb = _cb

        result: LipSyncResult = self._service.process(
            video_path=video_path,
            audio_path=audio_path,
            output_video_path=output_path,
            progress_callback=cb
        )
        return result.to_dict()

    def get_model_info(self) -> Dict[str, Any]:
        """Returns MuseTalk model metadata and license specifications."""
        return {
            "name": "MuseTalk",
            "provider_key": "musetalk",
            "repository": "https://github.com/TMElyralab/MuseTalk",
            "architecture": "Latent Diffusion Model + VAE + DWPose / InsightFace",
            "license": "MIT (Code) / Non-Commercial (InsightFace Landmarks & Model Weights)",
            "commercial_use_allowed": False,
            "supported_resolutions": ["256x256 upper face crop", "HD compositing"],
            "device": self.device,
            "recommended_gpu": "NVIDIA RTX 3080/3090/4090 (8GB+ VRAM required; 6GB RTX 3050 requires FP16 sequential offloading)",
            "cuda_supported": True,
            "windows_supported": False
        }
