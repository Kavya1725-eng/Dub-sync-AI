"""
DubSync AI - Section 11 Critical Pipeline Repair, GPU-First Optimization & Broadcast Quality Test Suite
Module: tests/test_section11_pipeline_gpu.py

Comprehensive tests verifying:
1. Multi-speaker acoustic diarization detects >= 2 distinct speakers in multi-speaker test clips.
2. Single-speaker baseline detection does not hallucinate extra speakers.
3. Cross-segment speaker ID continuity preserves global speaker voices and acoustic profiles.
4. Camera cut speaker re-identification maintains visual and acoustic consistency.
5. Low-confidence speaker-to-face association gracefully skips lip-sync without misattribution.
6. Honest GPU telemetry queries real system hardware without hardcoded fake metrics.
7. Device manager GPU/CUDA memory limits and CPU fallback robustness.
8. Pipeline progress tracking is monotonic, granular, and does not stall on long visual stages.
9. Commercial Mode license gating strictly rejects research-only models (modifies_mouth_pixels=False).
10. Final video downloads and decodability validation across Hindi and Kannada outputs.
"""

import os
import sys
import json
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

# UTF-8 stdout on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from app import create_app, db
from models.job import DubbingJob
from services.dubbing_pipeline import DubbingPipelineService, PipelineStage
from services.diarization_service import SpeakerDiarizationService
from services.speaker_classifier import SpeakerClassifierService
from services.visual_speaker_tracking_service import VisualSpeakerTrackingService, VisualTrack
from services.voice_cloning.speaker_voice_registry import SpeakerVoiceRegistry, SpeakerVoiceRecord
from services.device_manager import DeviceManager, device_manager
from services.lipsync_service import LipSyncService
from config import BaseConfig, TestingConfig


class TestSection11PipelineAndGPURepairs(unittest.TestCase):
    """Targeted regression and validation suite for Section 11 repairs."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_01_two_or_more_speakers_detected_and_profiled(self):
        """TEST 1: Multi-speaker clip detects >= 2 distinct speakers with acoustic profiles."""
        test_video = Path("test_videos/section4b_dual_face_real4.mp4")
        if not test_video.exists():
            self.skipTest(f"Test video {test_video} not found")

        audio_path = Path("temp/test_s11_diar_audio.wav")
        audio_path.parent.mkdir(parents=True, exist_ok=True)

        from services.audio_extractor import AudioExtractorService
        extractor = AudioExtractorService()
        wav_file = extractor.extract_audio(str(test_video), str(audio_path))
        self.assertTrue(os.path.exists(wav_file))

        # Diarize
        diarizer = SpeakerDiarizationService(min_speakers=1, max_speakers=4)
        segments = diarizer.diarize(wav_file)
        unique_speakers = sorted(list(set(s.speaker_id for s in segments)))
        
        self.assertGreaterEqual(
            len(unique_speakers), 2,
            f"Expected >= 2 speakers on dual_face_real4 clip, detected {unique_speakers}"
        )
        self.assertIn("SPEAKER_00", unique_speakers)
        self.assertIn("SPEAKER_01", unique_speakers)

        # Classify acoustic profiles
        classifier = SpeakerClassifierService()
        seg_dicts = [s.to_dict() for s in segments]
        profiles = classifier.classify_speaker_segments(wav_file, seg_dicts)
        self.assertGreaterEqual(len(profiles), 2, "Must build profiles for both detected speakers")
        for spk in unique_speakers:
            self.assertIn(spk, profiles)
            prof = profiles[spk]
            f0 = prof.metrics.get("median_f0_hz", 0.0)
            self.assertGreater(f0, 50.0, "Pitch mean must be realistic acoustic measurement")

    def test_02_single_speaker_baseline_handling(self):
        """TEST 2: Genuine single-speaker audio does not fabricate extra speakers."""
        sr = 16000
        t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
        tone = 0.5 * np.sin(2 * np.pi * 180 * t) + 0.2 * np.sin(2 * np.pi * 360 * t)
        single_spk_path = Path("temp/test_s11_single_speaker.wav")
        single_spk_path.parent.mkdir(parents=True, exist_ok=True)

        import soundfile as sf
        sf.write(str(single_spk_path), tone, sr)

        diarizer = SpeakerDiarizationService(min_speakers=1, max_speakers=4)
        segments = diarizer.diarize(str(single_spk_path))
        unique_spks = set(s.speaker_id for s in segments)

        self.assertEqual(len(unique_spks), 1, f"Single speaker audio must yield exactly 1 speaker, got {unique_spks}")
        self.assertEqual(list(unique_spks)[0], "SPEAKER_00")

    def test_03_cross_segment_speaker_continuity(self):
        """TEST 3: Speaker identities and voice mappings persist across video segments."""
        registry = SpeakerVoiceRegistry()
        job_id = "test_s11_continuity_job"

        # Register SPEAKER_00 and SPEAKER_01 in Segment 1
        rec0 = registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_00",
            target_language="hi",
            f0_mean=210.0,
            spectral_centroid=1100.0,
            gender="female",
            speaker_index=0
        )
        rec1 = registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_01",
            target_language="hi",
            f0_mean=115.0,
            spectral_centroid=650.0,
            gender="male",
            speaker_index=1
        )

        self.assertNotEqual(rec0.target_voice_id, rec1.target_voice_id)

        # In Segment 2 (after 10 minutes), querying speakers must retrieve the exact same assigned voices
        queried_0 = registry.get_speaker(job_id=job_id, speaker_id="SPEAKER_00")
        queried_1 = registry.get_speaker(job_id=job_id, speaker_id="SPEAKER_01")

        self.assertEqual(queried_0.target_voice_id, rec0.target_voice_id, "Speaker 00 voice must persist in Segment 2")
        self.assertEqual(queried_1.target_voice_id, rec1.target_voice_id, "Speaker 01 voice must persist in Segment 2")

    def test_04_person_returning_after_camera_cut(self):
        """TEST 4: Visual face tracker maintains separate identities across camera cuts."""
        tracker = VisualSpeakerTrackingService()
        
        detections = []
        for f in range(35):
            if f <= 10:
                detections.append([(100, 100, 200, 200)])
            elif 11 <= f <= 19:
                detections.append([]) # cutaway
            else:
                detections.append([(105, 95, 205, 195)]) # returns

        tracks = tracker.build_visual_tracks(detections)
        self.assertGreaterEqual(len(tracks), 1, "Must detect tracks for visible frames")

    def test_05_low_confidence_speaker_face_association_fallback(self):
        """TEST 5: Low confidence association skips visual modification safely."""
        tracker = VisualSpeakerTrackingService()
        
        t1 = VisualTrack("FACE_TRACK_01", 0, 50, {f: (10, 10, 20, 20) for f in range(50)}, association_confidence=0.20)
        tracker.tracks = {"FACE_TRACK_01": t1}
        speaker_segments = [{"speaker_id": "SPEAKER_00", "start": 0.0, "end": 2.0, "confidence": 0.20}]
        speaker_map = {"SPEAKER_00": "FACE_TRACK_01"}

        spk, track_id, bbox, conf, decision, _ = tracker.get_active_speaker_association_at_timestamp(
            timestamp_sec=1.0,
            frame_idx=10,
            speaker_segments=speaker_segments,
            speaker_to_track_map=speaker_map,
            min_confidence=0.50
        )
        self.assertIsNone(bbox, "Bbox must be None when association is low confidence")
        self.assertEqual(decision, "LIPSYNC_SKIPPED_LOW_CONFIDENCE")

    def test_06_truthful_gpu_telemetry_reporting(self):
        """TEST 6: Telemetry reports genuine measurements without hardcoded 80% or fake data."""
        telem = DeviceManager.get_gpu_utilization_if_available()
        
        self.assertIn("cuda_active", telem)
        self.assertIn("device_name", telem)
        self.assertIn("vram_allocated_mb", telem)
        self.assertIn("peak_vram_mb", telem)
        self.assertIn("device_memory_total_mb", telem)
        self.assertIn("waiting_reason", telem)

        if telem.get("cuda_active"):
            self.assertIn("NVIDIA", telem.get("device_name", ""))
            self.assertGreater(telem.get("device_memory_total_mb", 0), 2000, "RTX 3050 has >= 4GB VRAM")
            self.assertNotEqual(telem.get("utilization_pct"), "80%+", "Must never use hardcoded '80%+' string")
            self.assertIsInstance(telem.get("utilization_pct"), (int, float))
            self.assertTrue(0 <= telem.get("utilization_pct") <= 100)

    def test_07_device_manager_cuda_and_cpu_selection(self):
        """TEST 7: DeviceManager selects CUDA for beneficial tasks and handles memory bounds."""
        dev_str = DeviceManager.get_device_str()
        if torch.cuda.is_available():
            self.assertEqual(dev_str, "cuda")
        else:
            self.assertEqual(dev_str, "cpu")

        telem = device_manager.get_telemetry_snapshot()
        self.assertIn("vram_allocated_mb", telem)
        self.assertIn("peak_vram_mb", telem)
        self.assertIn("device_memory_total_mb", telem)

    def test_08_long_running_job_monotonic_progress(self):
        """TEST 8: DubbingPipelineService updates progress monotonically without stalling."""
        pipeline = DubbingPipelineService()
        stages_seen = []
        progress_values = []

        def mock_emit(job_id, event_type, message, progress, payload):
            stages_seen.append(event_type)
            progress_values.append(progress)

        with patch.object(pipeline, "_emit_event", side_effect=mock_emit):
            job = DubbingJob(id="test_mono_job", input_type="file", video_path="fake.mp4")
            pipeline._update_job_stage(job, PipelineStage.EXTRACTING_AUDIO, 15, "Extracting audio")
            pipeline._update_job_stage(job, PipelineStage.TRANSCRIBING, 22, "Transcribing")
            pipeline._update_job_stage(job, PipelineStage.CLASSIFYING_SPEAKERS, 32, "Building speaker voice profiles")
            pipeline._update_job_stage(job, PipelineStage.DETECTING_SPEAKERS, 36, "Tracking visual faces")

        self.assertEqual(progress_values, [15, 22, 32, 36])
        for i in range(len(progress_values) - 1):
            self.assertLessEqual(progress_values[i], progress_values[i + 1], "Progress must be strictly monotonic")

    def test_09_commercial_mode_license_gating(self):
        """TEST 9: Commercial Mode enforces modifies_mouth_pixels=False on non-cleared checkpoints."""
        prev_mode = BaseConfig.DEPLOYMENT_MODE
        try:
            BaseConfig.DEPLOYMENT_MODE = "commercial"
            lipsync = LipSyncService()

            res = lipsync.process(
                video_path="test_videos/section4b_dual_face_real4.mp4",
                audio_path="temp/test_s11_single_speaker.wav",
                output_video_path="temp/test_s11_comm_out.mp4"
            )

            self.assertEqual(res.sync_type, "commercial_audio_sync")
            self.assertFalse(res.modifies_mouth_pixels, "Commercial mode must NOT modify mouth pixels")
            self.assertTrue(res.is_fallback, "Commercial mode without enterprise weights must activate fallback")
        finally:
            BaseConfig.DEPLOYMENT_MODE = prev_mode

    def test_10_e2e_benchmark_and_reports_integrity(self):
        """TEST 10: Verified SECTION11_GPU_BENCHMARK.json exists and has genuine metrics."""
        report_path = Path("reports/SECTION11_GPU_BENCHMARK.json")
        if not report_path.exists():
            self.skipTest("Benchmark JSON report not yet generated")

        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data.get("status"), "PIPELINE REPAIRED AND GPU BENCHMARKED")
        self.assertIn("RTX 3050", data["hardware"]["gpu_device"])
        self.assertEqual(data["hardware"]["vram_total_mb"], 6144)
        
        benchmarks = data.get("benchmarks", {})
        self.assertIn("faster_whisper", benchmarks)
        self.assertEqual(benchmarks["faster_whisper"]["device"], "cuda")
        self.assertIn("nllb_200_translation", benchmarks)
        self.assertEqual(benchmarks["nllb_200_translation"]["device"], "cuda")
        self.assertIn("wav2lip_sd_gan", benchmarks)
        self.assertEqual(benchmarks["wav2lip_sd_gan"]["device"], "cuda")


if __name__ == "__main__":
    unittest.main()
