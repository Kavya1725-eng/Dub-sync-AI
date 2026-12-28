"""
DubSync AI - Dataset Ingestion & Storage Manager
Module: services/dataset_manager.py

Coordinates dataset directories, manifest serialization, and dataset validation.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

from utils.logger import logger
from services.dataset_registry import dataset_registry, DatasetEntry


class DatasetManager:
    """
    Manages local dataset storage, manifests, and sample partitions.
    """

    BASE_DATASETS_DIR = Path("datasets")
    MANIFESTS_DIR = BASE_DATASETS_DIR / "manifests"
    RAW_DIR = BASE_DATASETS_DIR / "raw"
    PROCESSED_DIR = BASE_DATASETS_DIR / "processed"
    SAMPLES_DIR = BASE_DATASETS_DIR / "samples"
    HELDOUT_DIR = BASE_DATASETS_DIR / "heldout"

    def __init__(self):
        self.ensure_directories()

    def ensure_directories(self) -> None:
        """Ensures all dataset subdirectories exist."""
        for d in (self.MANIFESTS_DIR, self.RAW_DIR, self.PROCESSED_DIR, self.SAMPLES_DIR, self.HELDOUT_DIR):
            d.mkdir(parents=True, exist_ok=True)

    def save_manifest(self, dataset_id: str, manifest_data: Dict[str, Any]) -> Path:
        """Saves a dataset manifest JSON file."""
        self.ensure_directories()
        out_path = self.MANIFESTS_DIR / f"{dataset_id}_manifest.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved dataset manifest -> {out_path}")
        return out_path

    def load_manifest(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Loads a dataset manifest JSON file."""
        manifest_path = self.MANIFESTS_DIR / f"{dataset_id}_manifest.json"
        if not manifest_path.exists():
            return None
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def verify_dataset_integrity(self, dataset_id: str) -> Dict[str, Any]:
        """Checks if manifest and sample data exist for the given dataset."""
        entry = dataset_registry.get_dataset(dataset_id)
        if not entry:
            return {"dataset_id": dataset_id, "status": "NOT_REGISTERED", "valid": False}

        manifest = self.load_manifest(dataset_id)
        return {
            "dataset_id": dataset_id,
            "dataset_name": entry.dataset_name,
            "license": entry.license,
            "manifest_exists": manifest is not None,
            "task": entry.task,
            "status": "READY" if manifest is not None else "NEEDS_INGESTION",
            "valid": True
        }


# Global singleton instance
dataset_manager = DatasetManager()
