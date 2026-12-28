"""
DubSync AI - Dataset Manifest Schema & Split Engine
Module: services/datasets/dataset_manifest.py

Defines standard schemas for audio, text, and video evaluation manifests.
Enforces strict speaker-isolated train/validation/test partitions to prevent data leakage.
"""

import json
import random
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple, Union

from utils.logger import logger


@dataclass
class SampleItem:
    """Individual audio or video item within a dataset."""
    sample_id: str
    audio_path: str
    duration_seconds: float
    transcript: str
    language: str                  # 'en', 'hi', 'kn'
    speaker_id: str                # e.g., 'SPK_001'
    gender: str                    # 'male', 'female', 'unknown'
    accent: Optional[str] = None   # 'indian', 'american', 'british'
    video_path: Optional[str] = None
    sampling_rate: int = 16000
    snr_db: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SampleItem":
        return cls(**data)


@dataclass
class DatasetManifest:
    """Structured dataset manifest containing metadata and sample items."""
    dataset_name: str
    task: str
    source_url: str
    license: str
    total_samples: int
    total_duration_seconds: float
    languages: List[str]
    speakers: List[str]
    items: List[SampleItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "task": self.task,
            "source_url": self.source_url,
            "license": self.license,
            "total_samples": len(self.items),
            "total_duration_seconds": round(sum(it.duration_seconds for it in self.items), 2),
            "languages": sorted(list(set(it.language for it in self.items))),
            "speakers": sorted(list(set(it.speaker_id for it in self.items))),
            "items": [it.to_dict() for it in self.items]
        }

    def save(self, output_path: Union[str, Path]) -> None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Manifest saved to: {p} ({len(self.items)} samples)")

    @classmethod
    def load(cls, manifest_path: Union[str, Path]) -> "DatasetManifest":
        p = Path(manifest_path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = [SampleItem.from_dict(it) for it in data.get("items", [])]
        return cls(
            dataset_name=data.get("dataset_name", "unknown"),
            task=data.get("task", "general"),
            source_url=data.get("source_url", ""),
            license=data.get("license", "unknown"),
            total_samples=len(items),
            total_duration_seconds=data.get("total_duration_seconds", 0.0),
            languages=data.get("languages", []),
            speakers=data.get("speakers", []),
            items=items
        )

    def split_by_speaker(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ) -> Tuple["DatasetManifest", "DatasetManifest", "DatasetManifest"]:
        """
        Splits manifest into train, validation, and test sets guaranteeing ZERO speaker overlap.
        """
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-4, "Ratios must sum to 1.0"
        
        # Group items by speaker
        speaker_groups: Dict[str, List[SampleItem]] = {}
        for it in self.items:
            speaker_groups.setdefault(it.speaker_id, []).append(it)

        unique_speakers = sorted(list(speaker_groups.keys()))
        rng = random.Random(seed)
        rng.shuffle(unique_speakers)

        n_spk = len(unique_speakers)
        n_train = max(1, int(round(n_spk * train_ratio)))
        n_val = max(1, int(round(n_spk * val_ratio))) if n_spk >= 3 else 0
        
        train_spks = set(unique_speakers[:n_train])
        val_spks = set(unique_speakers[n_train:n_train + n_val])
        test_spks = set(unique_speakers[n_train + n_val:])
        if not test_spks and unique_speakers:
            test_spks = {unique_speakers[-1]}
            train_spks.discard(unique_speakers[-1])

        train_items = [it for spk in train_spks for it in speaker_groups[spk]]
        val_items = [it for spk in val_spks for it in speaker_groups[spk]]
        test_items = [it for spk in test_spks for it in speaker_groups[spk]]

        def _make_submanifest(name_suffix: str, sub_items: List[SampleItem]) -> "DatasetManifest":
            return DatasetManifest(
                dataset_name=f"{self.dataset_name}_{name_suffix}",
                task=self.task,
                source_url=self.source_url,
                license=self.license,
                total_samples=len(sub_items),
                total_duration_seconds=round(sum(it.duration_seconds for it in sub_items), 2),
                languages=sorted(list(set(it.language for it in sub_items))),
                speakers=sorted(list(set(it.speaker_id for it in sub_items))),
                items=sub_items
            )

        logger.info(
            f"Speaker-isolated split for '{self.dataset_name}': "
            f"Train: {len(train_spks)} spks ({len(train_items)} items), "
            f"Val: {len(val_spks)} spks ({len(val_items)} items), "
            f"Test: {len(test_spks)} spks ({len(test_items)} items)"
        )

        return (
            _make_submanifest("train", train_items),
            _make_submanifest("val", val_items),
            _make_submanifest("test", test_items)
        )
