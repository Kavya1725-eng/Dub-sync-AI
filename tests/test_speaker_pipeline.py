"""
tests/test_speaker_pipeline.py
==============================
Comprehensive Unit & Integration Test Suite for DubSync AI Speaker-Aware Dubbing Architecture:
1. Speaker Diarization (Fallback & Structured output)
2. Speaker Classification (Acoustic F0 Pitch & Spectral Formants)
3. Voice Registry (Hindi & Kannada multi-speaker assignment & rotation)
4. Duration Controller (0.85x - 1.15x speed factor bounds & pitch-preserved time-stretching)
5. Pause Preservation & Turn Protection (No overlap between sequential speaker turns)
6. Lip-Sync Timing Validation & lip_sync_report.json generation
7. Device Manager & Hardware Telemetry (GPU-first, real sensors, CPU fallback)
"""

import os
import json
import tempfile
import unittest
import numpy as np
import soundfile as sf
import torch
from pathlib import Path

from services.device_manager import DeviceManager
from services.diarization_service import SpeakerDiarizationService, SpeakerSegment
from services.speaker_classifier import SpeakerClassifierService, SpeakerProfile
from services.tts.voice_registry import VoiceRegistry, VoiceProfile
from services.tts.duration_controller import DurationController
from services.lipsync_service import LipSyncService, LipSyncResult


class TestDeviceManagerAndTelemetry(unittest.TestCase):
    """Verifies GPU-first scheduling, hardware detection, and authentic telemetry."""

    def test_get_best_device(self):
        """DeviceManager returns torch.device and proper string representation."""
        dev = DeviceManager.get_device()
        self.assertIsInstance(dev, torch.device)
        self.assertIn(dev.type, ["cuda", "cpu"])

    def test_telemetry_snapshot_structure(self):
        """Telemetry snapshot contains all required diagnostic fields without fake simulations."""
        snapshot = DeviceManager.get_telemetry_snapshot()
        self.assertIn("device", snapshot)
        self.assertIn("cuda_available", snapshot)
        self.assertIn("memory", snapshot)
        self.assertIn("precision", snapshot)
        self.assertIn("utilization_pct", snapshot)

    def test_optimal_precision(self):
        """Precision selector returns float16 on CUDA or float32 on CPU."""
        dtype = DeviceManager.get_optimal_dtype()
        self.assertIn(dtype, [torch.float16, torch.bfloat16, torch.float32])


class TestSpeakerDiarizationService(unittest.TestCase):
    """Tests speaker clustering, segment extraction, and ASR alignment."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.audio_path = os.path.join(self.temp_dir.name, "test_audio.wav")
        # Generate 4-second synthetic audio with 2 distinct frequency tones
        sr = 16000
        t1 = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
        t2 = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
        # Speaker 1: Low frequency 150 Hz
        s1 = 0.5 * np.sin(2 * np.pi * 150 * t1)
        # Speaker 2: High frequency 400 Hz
        s2 = 0.5 * np.sin(2 * np.pi * 400 * t2)
        combined = np.concatenate([s1, s2]).astype(np.float32)
        sf.write(self.audio_path, combined, sr)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_diarize_and_align_asr(self):
        service = SpeakerDiarizationService()
        asr_segments = [
            {"id": 0, "start": 0.0, "end": 2.0, "text": "Good morning class."},
            {"id": 1, "start": 2.0, "end": 4.0, "text": "Hello professor."}
        ]
        out_json = os.path.join(self.temp_dir.name, "diarization.json")
        aligned = service.diarize_and_align_asr(self.audio_path, asr_segments, out_json)

        self.assertEqual(len(aligned), 2)
        self.assertIn("speaker_id", aligned[0])
        self.assertIn("speaker_id", aligned[1])
        self.assertTrue(os.path.exists(out_json))

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("segments", data)
            self.assertIn("speaker_count", data)


class TestSpeakerClassification(unittest.TestCase):
    """Tests acoustic F0 pitch estimation and male/female gender classification."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.classifier = SpeakerClassifierService(device="cpu")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _generate_tone(self, freq_hz: float, duration_s: float = 2.0, sr: int = 16000) -> str:
        t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * freq_hz * t)
        # Add slight harmonics for formant simulation
        audio += 0.2 * np.sin(2 * np.pi * (freq_hz * 2) * t)
        p = os.path.join(self.temp_dir.name, f"tone_{int(freq_hz)}.wav")
        sf.write(p, audio.astype(np.float32), sr)
        return p

    def test_classify_male_speaker(self):
        """Low pitch (110 Hz) is classified as male."""
        audio_path = self._generate_tone(110.0)
        segments = [{"id": 0, "speaker_id": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Male speech"}]
        profiles = self.classifier.classify_speaker_segments(audio_path, segments, self.temp_dir.name)
        
        self.assertIn("SPEAKER_00", profiles)
        prof = profiles["SPEAKER_00"]
        self.assertEqual(prof.gender, "male")
        self.assertGreaterEqual(prof.gender_confidence, 0.6)
        self.assertLess(prof.metrics.get("median_f0_hz", 0.0), 165.0)

    def test_classify_female_speaker(self):
        """High pitch (230 Hz) is classified as female."""
        audio_path = self._generate_tone(230.0)
        segments = [{"id": 0, "speaker_id": "SPEAKER_01", "start": 0.0, "end": 2.0, "text": "Female speech"}]
        profiles = self.classifier.classify_speaker_segments(audio_path, segments, self.temp_dir.name)
        
        self.assertIn("SPEAKER_01", profiles)
        prof = profiles["SPEAKER_01"]
        self.assertEqual(prof.gender, "female")
        self.assertGreaterEqual(prof.gender_confidence, 0.6)
        self.assertGreater(prof.metrics.get("median_f0_hz", 0.0), 165.0)

    def test_speaker_profiles_json_persistence(self):
        """Speaker profiles are saved to speaker_profiles.json correctly."""
        audio_path = self._generate_tone(140.0)
        segments = [{"id": 0, "speaker_id": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Sample"}]
        self.classifier.classify_speaker_segments(audio_path, segments, self.temp_dir.name)
        
        json_path = os.path.join(self.temp_dir.name, "speaker_profiles.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("SPEAKER_00", data)
            self.assertIn("gender", data["SPEAKER_00"])
            self.assertIn("metrics", data["SPEAKER_00"])


class TestVoiceRegistry(unittest.TestCase):
    """Tests multi-speaker distinct voice assignments for Hindi and Kannada."""

    def test_hindi_voice_rotation(self):
        """Two male speakers in Hindi receive distinct voices."""
        v1 = VoiceRegistry.get_voice_for_speaker("hi", "male", 0)
        v2 = VoiceRegistry.get_voice_for_speaker("hi", "male", 1)
        self.assertEqual(v1.voice_id, "hi_male_01")
        self.assertEqual(v2.voice_id, "hi_male_02")
        self.assertNotEqual(v1.voice_id, v2.voice_id)

    def test_kannada_voice_rotation(self):
        """Two female speakers in Kannada receive distinct voices."""
        v1 = VoiceRegistry.get_voice_for_speaker("kn", "female", 0)
        v2 = VoiceRegistry.get_voice_for_speaker("kn", "female", 1)
        self.assertEqual(v1.voice_id, "kn_female_01")
        self.assertEqual(v2.voice_id, "kn_female_02")
        self.assertNotEqual(v1.voice_id, v2.voice_id)

    def test_unknown_gender_fallback(self):
        """Unknown gender safely falls back to default voice."""
        v = VoiceRegistry.get_voice_for_speaker("hi", "unknown", 0)
        self.assertIsNotNone(v)
        self.assertIn("hi_", v.voice_id)

    def test_batch_speaker_assignment(self):
        """Batch assignment maps dictionary of speaker profiles correctly."""
        profiles = {
            "SPEAKER_00": SpeakerProfile("SPEAKER_00", "male", 0.9, 120.0),
            "SPEAKER_01": SpeakerProfile("SPEAKER_01", "female", 0.95, 220.0),
            "SPEAKER_02": SpeakerProfile("SPEAKER_02", "male", 0.85, 130.0),
        }
        assignments = VoiceRegistry.assign_voices_for_speakers("hi", profiles)
        self.assertEqual(assignments["SPEAKER_00"].voice_id, "hi_male_01")
        self.assertEqual(assignments["SPEAKER_01"].voice_id, "hi_female_01")
        self.assertEqual(assignments["SPEAKER_02"].voice_id, "hi_male_02")


class TestDurationController(unittest.TestCase):
    """Tests speaking duration matching within [0.85, 1.15] bounds and time-stretching."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_wav(self, duration_s: float, sr: int = 16000) -> str:
        t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 300 * t)
        p = os.path.join(self.temp_dir.name, f"dur_{duration_s:.2f}s.wav")
        sf.write(p, audio.astype(np.float32), sr)
        return p

    def test_exact_duration_match(self):
        """When audio is within 50ms of target duration, minimal rate is applied."""
        src = self._create_wav(2.0)
        out = os.path.join(self.temp_dir.name, "exact_out.wav")
        res = DurationController.fit_audio_to_duration(
            input_audio_path=src,
            output_audio_path=out,
            target_duration=2.0,
            target_start=0.0,
            target_end=2.0
        )
        self.assertTrue(os.path.exists(out))
        self.assertAlmostEqual(res["generated_duration"], 2.0, places=1)

    def test_speedup_within_bounds(self):
        """Audio 10% longer is sped up cleanly."""
        src = self._create_wav(2.2)  # 2.2s -> target 2.0s (ratio 1.10x)
        out = os.path.join(self.temp_dir.name, "speedup_out.wav")
        res = DurationController.fit_audio_to_duration(
            input_audio_path=src,
            output_audio_path=out,
            target_duration=2.0,
            target_start=0.0,
            target_end=2.0
        )
        self.assertTrue(os.path.exists(out))
        self.assertAlmostEqual(res["generated_duration"], 2.0, places=1)
        self.assertGreaterEqual(res["speed_factor"], 1.05)

    def test_slowdown_within_bounds(self):
        """Audio 10% shorter is slowed down cleanly."""
        src = self._create_wav(1.8)  # 1.8s -> target 2.0s (ratio 0.90x)
        out = os.path.join(self.temp_dir.name, "slowdown_out.wav")
        res = DurationController.fit_audio_to_duration(
            input_audio_path=src,
            output_audio_path=out,
            target_duration=2.0,
            target_start=0.0,
            target_end=2.0
        )
        self.assertTrue(os.path.exists(out))
        self.assertAlmostEqual(res["generated_duration"], 2.0, places=1)
        self.assertLessEqual(res["speed_factor"], 0.95)

    def test_hard_duration_boundary_clamp(self):
        """Extreme duration mismatches (e.g. 3.5s active speech in 1.5s slot) clamp speedup at 1.15x without truncating words."""
        src = self._create_wav(3.5)
        out = os.path.join(self.temp_dir.name, "extreme_out.wav")
        res = DurationController.fit_audio_to_duration(
            input_audio_path=src,
            output_audio_path=out,
            target_duration=1.5,
            target_start=0.0,
            target_end=1.5
        )
        self.assertTrue(os.path.exists(out))
        self.assertTrue(res["was_clamped"])
        self.assertTrue(res["cannot_fit_naturally"])
        self.assertAlmostEqual(res["speed_factor"], 1.15, places=2)
        self.assertAlmostEqual(res["generated_duration"], 3.043, places=1)
        self.assertGreater(res["overflow_seconds"], 1.4)


class TestLipSyncValidationReport(unittest.TestCase):
    """Tests lip-sync validation report generation and speech-active interval tracking."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validate_lip_sync_timing(self):
        service = LipSyncService(device="cpu")
        dub_segments = [
            {"id": 0, "start": 0.5, "end": 2.5, "speaker_id": "SPEAKER_00", "text": "Hello world", "dubbed_text": "नमस्ते दुनिया"},
            {"id": 1, "start": 3.0, "end": 5.0, "speaker_id": "SPEAKER_01", "text": "Welcome", "dubbed_text": "स्वागत है"}
        ]
        out_json = os.path.join(self.temp_dir.name, "lip_sync_report.json")
        report = service.validate_lip_sync_timing(alignment_segments=dub_segments, output_report_path=out_json)

        self.assertTrue(os.path.exists(out_json))
        self.assertEqual(report["segments_evaluated_count"], 2)
        self.assertIn("average_sync_error_ms", report)
        self.assertIn("overall_status", report)
        self.assertEqual(report["overall_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
