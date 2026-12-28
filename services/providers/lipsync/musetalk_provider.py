"""
DubSync AI - MuseTalk Lip-Synchronization Provider Implementation
Module: services/providers/lipsync/musetalk_provider.py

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

from typing import Dict, Any, Optional, Callable
from services.providers.lipsync.base_lipsync_provider import BaseLipSyncProvider
from services.lipsync.musetalk_provider import MuseTalkLipSyncProvider as InternalMuseTalkProvider
from utils.logger import logger


class MuseTalkProvider(BaseLipSyncProvider):
    """
    MuseTalk Neural Latent Diffusion Lip-Synchronization Provider.
    Encapsulates MuseTalk for academic / research workflows.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        deployment_mode: str = "research"
    ):
        super().__init__(
            name="musetalk",
            model_key="musetalk_v1_5",
            is_commercial_cleared=False,
            license_name="MIT (Code) / Non-Commercial (InsightFace & Trained Weights)",
            modifies_mouth_pixels=True
        )
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.batch_size = batch_size
        self.deployment_mode = deployment_mode
        self._delegate: Optional[InternalMuseTalkProvider] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._delegate = InternalMuseTalkProvider(
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            deployment_mode=self.deployment_mode,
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
            "name": "MuseTalk 1.5",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": False,
            "deployment_mode_allowed": ["academic", "research"],
            "modifies_mouth_pixels": True,
            "neural_viseme_generation": True
        }
