"""
DubSync AI - Dataset Adapters & Ingestion Architecture
Package: services.datasets
"""

from services.datasets.dataset_manifest import SampleItem, DatasetManifest
from services.datasets.kathbath_adapter import KathbathAdapter
from services.datasets.indic_tts_adapter import IndicTTSAdapter
from services.datasets.dataset_manager import DatasetManager, dataset_manager

__all__ = [
    "SampleItem",
    "DatasetManifest",
    "KathbathAdapter",
    "IndicTTSAdapter",
    "DatasetManager",
    "dataset_manager"
]
