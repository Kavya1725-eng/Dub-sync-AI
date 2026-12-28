"""
DubSync AI - Lip Synchronization Provider Interface
Module: services/lipsync/base_lipsync_provider.py

Defines the abstract base class and contract for all neural lip-synchronization providers
(e.g. Wav2Lip, Sync-3, OmniHuman).
Enforces licensing compliance, commercial vs research mode checks, device allocation,
and unified input/output validation.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Callable
from pathlib import Path


class LipSyncLicenseViolationError(Exception):
    """Raised when a non-commercial model is invoked in commercial deployment mode."""
    pass


class LipSyncProviderError(Exception):
    """Raised when lip-sync initialization or inference encounters an unrecoverable failure."""
    pass


class BaseLipSyncProvider(ABC):
    """
    Abstract interface for all Lip-Sync neural engines in DubSync AI.
    """

    def __init__(
        self,
        name: str,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        is_commercial_cleared: bool = False,
        license_name: str = "Research/Non-Commercial"
    ):
        self.name = name
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.is_commercial_cleared = is_commercial_cleared
        self.license_name = license_name
        self.is_initialized = False

    @abstractmethod
    def initialize(self) -> bool:
        """
        Loads neural network weights, verifies CUDA availability, and warms up the model.
        Returns True if successfully initialized.
        """
        pass

    @abstractmethod
    def synchronize(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generates lip-synchronized video matching target audio.

        Args:
            video_path: Path to source video file.
            audio_path: Path to master aligned audio file (16kHz WAV).
            output_path: Destination path for lip-synced MP4.
            progress_callback: Optional progress reporter (pct: float, msg: str).

        Returns:
            Dict containing telemetry:
            {
                "success": bool,
                "provider": str,
                "output_path": str,
                "duration": float,
                "fps": float,
                "resolution": Tuple[int, int],
                "inference_time": float,
                "lse_score": float,
                "sync_label": str
            }
        """
        pass

    @abstractmethod
    def validate(self) -> Tuple[bool, Optional[str]]:
        """
        Verifies model checkpoints, dependencies, and environment compatibility.
        Returns (is_valid, error_reason).
        """
        pass

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        Returns model metadata, license terms, commercial status, and hardware requirements.
        """
        pass

    def check_license_compliance(self, deployment_mode: str = "research") -> None:
        """
        Enforces licensing boundaries. If running in commercial mode with a research-only
        model, raises LipSyncLicenseViolationError rather than silently running.
        """
        if deployment_mode.lower() == "commercial" and not self.is_commercial_cleared:
            raise LipSyncLicenseViolationError(
                f"Lip-sync provider '{self.name}' (License: {self.license_name}) is restricted to "
                "research and academic use only and cannot be executed in commercial mode. "
                "Please configure an authorized commercial provider or switch DEPLOYMENT_MODE to 'research'."
            )
