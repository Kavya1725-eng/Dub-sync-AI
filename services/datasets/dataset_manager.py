"""
DubSync AI - Dataset Manager Subsystem
Module: services/datasets/dataset_manager.py

Orchestrates dataset downloading, caching, manifest creation, and integrity verification.
Maintains all local cache outside the Git repository in temp/datasets/.
"""

import os
import yaml
import json
from pathlib import Path
from typing import Dict, List, Optional, Any

from utils.logger import logger
from services.datasets.dataset_manifest import DatasetManifest, SampleItem
from services.datasets.kathbath_adapter import KathbathAdapter
from services.datasets.indic_tts_adapter import IndicTTSAdapter
from services.model_license_registry import model_license_registry


class DatasetManager:
    """
    Manages dataset lifecycles, configuration parsing, cache verification, and manifests.
    """

    DEFAULT_CONFIG_PATH = Path("config/datasets.yaml")
    BASE_STORAGE_DIR = Path("temp/datasets")
    MANIFESTS_DIR = BASE_STORAGE_DIR / "manifests"
    METADATA_DIR = BASE_STORAGE_DIR / "metadata"
    CACHE_DIR = BASE_STORAGE_DIR / "cache"

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or self.DEFAULT_CONFIG_PATH
        self.ensure_storage_directories()
        self.config: Dict[str, Any] = self.load_config()

        # Initialize adapters
        self.kathbath = KathbathAdapter(cache_dir=self.CACHE_DIR / "kathbath")
        self.indic_tts = IndicTTSAdapter(cache_dir=self.CACHE_DIR / "indic_tts")

    def ensure_storage_directories(self) -> None:
        """Ensures all storage and cache directories exist."""
        for p in (self.BASE_STORAGE_DIR, self.MANIFESTS_DIR, self.METADATA_DIR, self.CACHE_DIR):
            p.mkdir(parents=True, exist_ok=True)

    def load_config(self) -> Dict[str, Any]:
        """Loads dataset configurations from YAML."""
        if not self.config_path.exists():
            logger.warning(f"Dataset config YAML not found at {self.config_path}; using defaults.")
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"Error loading {self.config_path}: {e}")
            return {}

    def get_dataset_status(self, dataset_name: str) -> Dict[str, Any]:
        """Checks whether a dataset is enabled, cached, and licensed."""
        ds_cfg = self.config.get("datasets", {}).get(dataset_name, {})
        manifest_path = self.MANIFESTS_DIR / f"{dataset_name}_manifest.json"
        has_manifest = manifest_path.exists()

        return {
            "dataset_name": dataset_name,
            "enabled": ds_cfg.get("enabled", False),
            "license": ds_cfg.get("license", "unknown"),
            "commercial_status": ds_cfg.get("commercial_status", "UNKNOWN"),
            "manifest_exists": has_manifest,
            "manifest_path": str(manifest_path) if has_manifest else None,
            "requires_license_review": ds_cfg.get("requires_license_review", False)
        }

    def prepare_all_active_manifests(self) -> Dict[str, Path]:
        """Prepares and caches manifests for all enabled datasets without duplicates."""
        prepared: Dict[str, Path] = {}

        # 1. Kathbath
        if self.config.get("datasets", {}).get("kathbath", {}).get("enabled", True):
            kb_manifest = self.kathbath.prepare_subset()
            out_kb = self.MANIFESTS_DIR / "kathbath_manifest.json"
            kb_manifest.save(out_kb)
            prepared["kathbath"] = out_kb

        # 2. Indic-TTS
        if self.config.get("datasets", {}).get("indic_tts", {}).get("enabled", True):
            tts_manifest = self.indic_tts.prepare_voice_manifest()
            out_tts = self.MANIFESTS_DIR / "indic_tts_manifest.json"
            tts_manifest.save(out_tts)
            prepared["indic_tts"] = out_tts

        return prepared


# Global singleton instance
dataset_manager = DatasetManager()
