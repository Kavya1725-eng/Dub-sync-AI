"""
DubSync AI - Dataset Services & Quality Auditing Unit Test Suite
Module: tests/test_dataset_services.py
"""

import unittest
import numpy as np
import soundfile as sf
from pathlib import Path

from services.dataset_registry import dataset_registry, DatasetEntry
from services.dataset_manager import dataset_manager
from services.dataset_quality_service import dataset_quality_service
from services.datasets.dataset_manifest import DatasetManifest, SampleItem
from services.datasets.kathbath_adapter import KathbathAdapter
from services.datasets.indic_tts_adapter import IndicTTSAdapter
from services.speaker_classifier import speaker_classifier_service, SpeakerProfile
from services.tts.voice_registry import voice_registry


class TestDatasetRegistryAndManager(unittest.TestCase):
    """Tests registry queries, licensing checks, and storage manager."""

    def test_registry_loaded_entries(self):
        kathbath = dataset_registry.get_dataset("kathbath")
        self.assertIsNotNone(kathbath)
        self.assertEqual(kathbath.license, "CC-BY-4.0")
        self.assertIn("hi", kathbath.languages)
        self.assertIn("kn", kathbath.languages)

    def test_registry_filtering_by_task(self):
        asr_datasets = dataset_registry.list_datasets(task="asr")
        self.assertGreater(len(asr_datasets), 0)
        self.assertTrue(all("asr" in d.task.lower() for d in asr_datasets))

    def test_dataset_manager_manifest_serialization(self):
        test_manifest = {
            "dataset_id": "test_dataset_01",
            "samples_count": 2,
            "languages": ["hi", "kn"]
        }
        saved_p = dataset_manager.save_manifest("test_dataset_01", test_manifest)
        self.assertTrue(saved_p.exists())

        loaded = dataset_manager.load_manifest("test_dataset_01")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["dataset_id"], "test_dataset_01")


class TestDatasetQualityService(unittest.TestCase):
    """Tests sample quality verification, silence percentage, and clipping."""

    def setUp(self):
        self.temp_dir = Path("temp/test_quality_audits")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.sr = 16000

    def test_valid_audio_sample(self):
        # Generate 1.0s clean sine wave
        t = np.linspace(0, 1.0, self.sr, endpoint=False)
        wave = 0.5 * np.sin(2 * np.pi * 440 * t)
        p = self.temp_dir / "valid_sample.wav"
        sf.write(str(p), wave, self.sr, subtype="PCM_16")

        report = dataset_quality_service.verify_sample(str(p), transcript="Sample transcript", language="hi")
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.rejection_reasons), 0)
        self.assertAlmostEqual(report.duration_sec, 1.0, places=2)

    def test_silence_rejection(self):
        # Generate pure silence
        silent_wave = np.zeros(self.sr, dtype=np.float32)
        p = self.temp_dir / "silent_sample.wav"
        sf.write(str(p), silent_wave, self.sr, subtype="PCM_16")

        report = dataset_quality_service.verify_sample(str(p), transcript="Sample transcript")
        self.assertFalse(report.is_valid)
        self.assertTrue(any("silence" in r.lower() for r in report.rejection_reasons))

    def test_clipping_rejection(self):
        # Generate hard-clipped audio
        t = np.linspace(0, 1.0, self.sr, endpoint=False)
        clipped_wave = np.clip(2.0 * np.sin(2 * np.pi * 440 * t), -0.999, 0.999)
        p = self.temp_dir / "clipped_sample.wav"
        sf.write(str(p), clipped_wave, self.sr, subtype="PCM_16")

        report = dataset_quality_service.verify_sample(str(p), transcript="Sample transcript")
        self.assertFalse(report.is_valid)
        self.assertTrue(any("clipping" in r.lower() for r in report.rejection_reasons))


class TestSpeakerClassificationAndVoiceRegistry(unittest.TestCase):
    """Tests acoustic embedding extraction and persistent target voice mapping."""

    def test_extract_64d_speaker_embedding(self):
        sr = 16000
        t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
        wave = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
        emb = speaker_classifier_service.extract_speaker_embedding(wave, sr=sr)
        self.assertEqual(emb.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=3)

    def test_persistent_voice_mapping_hindi(self):
        v1 = voice_registry.get_voice_for_speaker("SPEAKER_00", "hi", "male")
        v2 = voice_registry.get_voice_for_speaker("SPEAKER_00", "hi", "male")
        self.assertEqual(v1, v2)  # Strictly persistent for same speaker

        v3 = voice_registry.get_voice_for_speaker("SPEAKER_01", "hi", "female")
        self.assertNotEqual(v1, v3)  # Distinct voice for different speaker

    def test_persistent_voice_mapping_kannada(self):
        v_male = voice_registry.get_voice_for_speaker("SPEAKER_00", "kn", "male")
        v_fem = voice_registry.get_voice_for_speaker("SPEAKER_01", "kn", "female")
        self.assertIn("kn", v_male.voice_id)
        self.assertIn("kn", v_fem.voice_id)
        self.assertNotEqual(v_male.voice_id, v_fem.voice_id)


if __name__ == "__main__":
    unittest.main()
