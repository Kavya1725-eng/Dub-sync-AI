"""
DubSync AI - Dataset Registry & Governance Engine
Module: services/dataset_registry.py

Provides structured access to verified public datasets, licensing metadata,
and task-specific evaluation manifests.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from utils.logger import logger


@dataclass
class DatasetEntry:
    """Represents a validated public or evaluation dataset."""
    dataset_id: str
    dataset_name: str
    purpose: str
    languages: List[str]
    task: str
    official_source: str
    license: str
    commercial_use: str
    download_status: str
    evaluation_only: bool
    size_mb: float
    required_storage_mb: float
    preprocessing_requirements: str
    train_val_test_split: str
    citation: str
    speaker_coverage: str = "Not specified"
    speaker_labels_available: bool = False
    attribution_requirements: str = "Standard dataset citation"
    redistribution_restrictions: str = "Verify upstream license terms"
    suitability: str = "evaluation"
    storage_and_gpu_requirements: str = "CPU / Minimal storage"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "purpose": self.purpose,
            "languages": self.languages,
            "task": self.task,
            "official_source": self.official_source,
            "license": self.license,
            "commercial_use": self.commercial_use,
            "download_status": self.download_status,
            "evaluation_only": self.evaluation_only,
            "size_mb": self.size_mb,
            "required_storage_mb": self.required_storage_mb,
            "preprocessing_requirements": self.preprocessing_requirements,
            "train_val_test_split": self.train_val_test_split,
            "citation": self.citation,
            "speaker_coverage": self.speaker_coverage,
            "speaker_labels_available": self.speaker_labels_available,
            "attribution_requirements": self.attribution_requirements,
            "redistribution_restrictions": self.redistribution_restrictions,
            "suitability": self.suitability,
            "storage_and_gpu_requirements": self.storage_and_gpu_requirements,
        }


class DatasetRegistry:
    """
    Central registry for discovering, querying, and verifying ML datasets.
    """

    DEFAULT_REGISTRY_PATH = Path("datasets/dataset_registry.json")

    def __init__(self, registry_file: Optional[Path] = None):
        self.registry_file = registry_file or self.DEFAULT_REGISTRY_PATH
        self._entries: Dict[str, DatasetEntry] = {}
        self.load_registry()

    def load_registry(self) -> None:
        """Loads dataset definitions from JSON registry file."""
        if not self.registry_file.exists():
            logger.warning(f"Dataset registry file not found at {self.registry_file}")
            return

        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            datasets_raw = data.get("datasets", [])
            for item in datasets_raw:
                entry = DatasetEntry(
                    dataset_id=item["dataset_id"],
                    dataset_name=item["dataset_name"],
                    purpose=item["purpose"],
                    languages=item["languages"],
                    task=item["task"],
                    official_source=item["official_source"],
                    license=item["license"],
                    commercial_use=item.get("commercial_use", "Check license"),
                    download_status=item.get("download_status", "unknown"),
                    evaluation_only=item.get("evaluation_only", True),
                    size_mb=float(item.get("size_mb", 0.0)),
                    required_storage_mb=float(item.get("required_storage_mb", 0.0)),
                    preprocessing_requirements=item.get("preprocessing_requirements", ""),
                    train_val_test_split=item.get("train_val_test_split", ""),
                    citation=item.get("citation", ""),
                    speaker_coverage=item.get("speaker_coverage", "Not specified"),
                    speaker_labels_available=bool(item.get("speaker_labels_available", False)),
                    attribution_requirements=item.get("attribution_requirements", item.get("citation", "Standard attribution")),
                    redistribution_restrictions=item.get("redistribution_restrictions", "Preserve attribution notice"),
                    suitability=item.get("suitability", "evaluation"),
                    storage_and_gpu_requirements=item.get("storage_and_gpu_requirements", "CPU / Evaluation subset"),
                )
                self._entries[entry.dataset_id] = entry

            logger.info(f"Loaded {len(self._entries)} dataset entries into DatasetRegistry.")
        except Exception as e:
            logger.error(f"Failed to parse dataset registry: {e}")

    def get_dataset(self, dataset_id: str) -> Optional[DatasetEntry]:
        """Retrieves a single dataset entry by ID or alias/prefix."""
        if dataset_id in self._entries:
            return self._entries[dataset_id]
        
        # Check case-insensitive or prefix match
        target_lower = dataset_id.lower().replace("-", "_")
        for k, v in self._entries.items():
            k_lower = k.lower().replace("-", "_")
            if k_lower == target_lower or target_lower in k_lower:
                return v
        return None

    def list_datasets(
        self,
        task: Optional[str] = None,
        language: Optional[str] = None
    ) -> List[DatasetEntry]:
        """Filters datasets by task and/or language."""
        results = list(self._entries.values())
        if task:
            task_clean = task.lower().rstrip("_evaluation")
            results = [d for d in results if task_clean in d.task.lower()]
        if language:
            results = [d for d in results if language in d.languages]
        return results

    def get_total_storage_mb(self) -> float:
        """Computes total storage footprint of registered datasets."""
        return sum(d.required_storage_mb for d in self._entries.values())


# Global singleton instance
dataset_registry = DatasetRegistry()
