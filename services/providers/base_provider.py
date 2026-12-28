"""
DubSync AI - Base AI Provider Architecture & License Compliance Gating
Module: services/providers/base_provider.py

Enforces license validation, deployment mode checking ('academic' vs 'commercial'),
device resource verification, and telemetry logging across all AI subsystem providers.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple

from config import BaseConfig
from services.model_license_registry import model_license_registry
from utils.logger import logger


class CommercialLicenseViolationError(Exception):
    """Raised when a non-commercial or restricted model is invoked in commercial deployment mode."""
    pass


class BaseAIProvider(ABC):
    """
    Abstract base provider enforcing licensing constraints and lifecycle hooks.
    """

    def __init__(
        self,
        name: str,
        component: str,
        model_key: str,
        is_commercial_cleared: bool = False,
        license_name: str = "Research/Academic"
    ):
        self.name = name
        self.component = component
        self.model_key = model_key
        self.is_commercial_cleared = is_commercial_cleared
        self.license_name = license_name
        self.is_initialized = False

    def get_deployment_mode(self) -> str:
        """Resolves current active deployment mode."""
        return getattr(BaseConfig, "DEPLOYMENT_MODE", os.getenv("DEPLOYMENT_MODE", "academic")).lower().strip()

    def enforce_license_compliance(self) -> None:
        """
        Enforces license restrictions.
        In commercial mode, blocks non-commercial checkpoints and fails safely with clear error.
        """
        mode = self.get_deployment_mode()
        if mode == "commercial" and not self.is_commercial_cleared:
            msg = (
                f"Current {self.component} provider '{self.name}' (License: {self.license_name}) "
                f"is restricted for commercial use. "
                f"Please configure a commercially licensed {self.component} model or set DEPLOYMENT_MODE=academic."
            )
            logger.error(f"[LICENSE_BLOCK] {msg}")
            raise CommercialLicenseViolationError(msg)

    @abstractmethod
    def initialize(self) -> bool:
        """Initializes provider weights and devices."""
        pass

    @abstractmethod
    def get_provider_info(self) -> Dict[str, Any]:
        """Returns provider metadata, license info, and status."""
        pass
