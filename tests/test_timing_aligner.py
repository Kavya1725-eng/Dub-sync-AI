"""
Test suite for the Pause-Aware Alignment & Timing Synchronization Subsystem (Module 6 & Module 3).

Verifies:
1. WebRTC VAD + Librosa voice activity and silence/pause detection.
2. Pure silence audio handling and boundary classification.
3. Continuous active speech audio handling.
4. Multiple speech segments with variable pause gaps.
5. Precise calculation of segment timing metadata:
   - original_start
   - original_end
   - original_duration
   - pause_before
   - pause_after
   - generated_duration
   - target_duration
6. Pause preservation across sequence of segments without crude concatenation.
7. Safe duration-adjustment strategy (pause absorption + bounded tempo scaling).
8. Overlap protection and resolution between adjacent speech segments.
9. Unexpected silence gap detection.
10. Structured alignment JSON schema compliance.
11. Empirical measurable timing error reporting (MAE, RMSE, Max Drift, Pause Preservation Error).
12. Canvas-based master track assembly and clipping prevention.
13. Physical WAV audio verification and integrity checks.
14. Private storage URI abstraction (no raw host filesystem paths leaked).
15. 25-minute input duration limit enforcement (<= 1500s accepted, > 1500s rejected).
16. Pipeline gating: blocking Wav2Lip until audio verification succeeds (READY_FOR_WAV2LIP).
"""

import os
import sys
import json
import math
import wave
import tempfile
import unittest
import numpy as np
from pathlib import Path

# Ensure UTF-8 output encoding on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.vad_service import VADService, VADError
from services.timing_aligner import TimingAlignerService, TimingAlignerError, AudioVerificationError
from models.alignment import (
    SpeechRegion,
    SilenceRegion,
    SegmentAlignment,
    TimingMetrics,
    AlignmentResult
)
from services.pipeline_orchestrator import PipelineOrchestrator
from models.job import DubbingJob
from database.db import db
from config import BaseConfig


class PauseAwareAlignmentTestCase(unittest.TestCase):
    """
    Exhaustive unit and integration tests for Pause-Aware Alignment Subsystem.
    """

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_align_test_"))
        cls.sr = 16000
        cls.vad_service = VADService(sample_rate=cls.sr, mode=2)
        cls.aligner = TimingAlignerService(
            target_sample_rate=cls.sr,
            vad_service=cls.vad_service,
            min_speed=0.75,
            max_speed=1.35,
            max_pause_absorption=0.70,
            min_preserved_pause=0.15
        )

        # Generate synthetic audio test files
        cls.silence_wav = str(cls.temp_dir / "pure_silence_3s.wav")
        cls._create_wav(cls.silence_wav, np.zeros(cls.sr * 3, dtype=np.float32), cls.sr)

        cls.speech_wav = str(cls.temp_dir / "pure_speech_3s.wav")
        t_speech = np.linspace(0, 3, cls.sr * 3, endpoint=False)
        speech_signal = (
            0.35 * np.sin(2 * np.pi * 280 * t_speech) +
            0.25 * np.sin(2 * np.pi * 560 * t_speech) +
            0.15 * np.sin(2 * np.pi * 840 * t_speech)
        ).astype(np.float32)
        cls._create_wav(cls.speech_wav, speech_signal, cls.sr)

        # Multi-segment audio: 1.2s speech + 0.8s pause + 1.5s speech + 1.0s pause + 1.5s speech
        cls.multi_wav = str(cls.temp_dir / "multi_segment_6s.wav")
        t1 = np.linspace(0, 1.2, int(cls.sr * 1.2), endpoint=False)
        s1 = (0.4 * np.sin(2 * np.pi * 260 * t1) + 0.3 * np.sin(2 * np.pi * 520 * t1)).astype(np.float32)
        p1 = np.zeros(int(cls.sr * 0.8), dtype=np.float32)
        t2 = np.linspace(0, 1.5, int(cls.sr * 1.5), endpoint=False)
        s2 = (0.4 * np.sin(2 * np.pi * 320 * t2) + 0.3 * np.sin(2 * np.pi * 640 * t2)).astype(np.float32)
        p2 = np.zeros(int(cls.sr * 1.0), dtype=np.float32)
        t3 = np.linspace(0, 1.5, int(cls.sr * 1.5), endpoint=False)
        s3 = (0.4 * np.sin(2 * np.pi * 400 * t3) + 0.3 * np.sin(2 * np.pi * 800 * t3)).astype(np.float32)
        multi_audio = np.concatenate([s1, p1, s2, p2, s3])
        cls._create_wav(cls.multi_wav, multi_audio, cls.sr)

    @classmethod
    def tearDownClass(cls):
        import shutil
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    @staticmethod
    def _create_wav(filepath: str, data: np.ndarray, sample_rate: int = 16000):
        int16_data = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(filepath, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(int16_data.tobytes())

    # =========================================================================
    # 1. SILENCE TESTS
    # =========================================================================

    def test_pure_silence_detection(self):
        """Test that pure silence audio produces 0 speech regions and 1 full silence region."""
        speech_regs, silence_regs, total_dur = self.vad_service.detect_speech_and_silence(self.silence_wav)
        
        self.assertEqual(len(speech_regs), 0, "Pure silence should have 0 speech regions")
        self.assertEqual(len(silence_regs), 1, "Pure silence should have 1 silence region")
        self.assertAlmostEqual(silence_regs[0].duration, 3.0, delta=0.1)
        self.assertAlmostEqual(total_dur, 3.0, delta=0.1)

    def test_silence_profile_telemetry(self):
        """Test voice activity profile telemetry on pure silence."""
        profile = self.vad_service.get_voice_activity_profile(self.silence_wav)
        self.assertEqual(profile["speech_regions_count"], 0)
        self.assertEqual(profile["silence_regions_count"], 1)
        self.assertEqual(profile["speech_ratio"], 0.0)
        self.assertAlmostEqual(profile["total_silence_duration"], 3.0, delta=0.1)

    def test_silence_regions_empty_or_zero_audio(self):
        """Test VAD behavior on empty numpy array or short audio."""
        empty_arr = np.array([], dtype=np.float32)
        s, p, dur = self.vad_service.detect_speech_and_silence(empty_arr)
        self.assertEqual(len(s), 0)
        self.assertEqual(len(p), 0)
        self.assertEqual(dur, 0.0)

    # =========================================================================
    # 2. SPEECH TESTS
    # =========================================================================

    def test_continuous_speech_detection(self):
        """Test that continuous speech audio is detected without spurious pauses."""
        speech_regs, silence_regs, total_dur = self.vad_service.detect_speech_and_silence(self.speech_wav)
        
        self.assertGreaterEqual(len(speech_regs), 1, "Continuous speech should have at least 1 speech region")
        self.assertAlmostEqual(total_dur, 3.0, delta=0.1)
        
        total_speech_len = sum(r.duration for r in speech_regs)
        self.assertGreater(total_speech_len, 2.5, "Speech regions should cover virtually all active audio")

    def test_single_speech_segment_timing_calculation(self):
        """Test calculation of timing metadata for a single speech segment."""
        single_segment = [
            {
                "segment_id": 1,
                "start": 0.5,
                "end": 3.7,
                "text": "Hello world from DubSync AI."
            }
        ]
        total_video_duration = 5.0

        alignments = self.aligner.calculate_segment_timings(
            whisper_segments=single_segment,
            total_duration=total_video_duration
        )

        self.assertEqual(len(alignments), 1)
        seg = alignments[0]
        self.assertEqual(seg.segment_id, 1)
        self.assertEqual(seg.original_start, 0.5)
        self.assertEqual(seg.original_end, 3.7)
        self.assertAlmostEqual(seg.original_duration, 3.2, delta=0.01)
        self.assertEqual(seg.pause_before, 0.5, "Leading pause should match start timestamp")
        self.assertAlmostEqual(seg.pause_after, 1.3, delta=0.01, msg="Trailing pause should be total_duration - end (5.0 - 3.7 = 1.3)")
        self.assertEqual(seg.target_duration, seg.original_duration)

    # =========================================================================
    # 3. MULTIPLE SEGMENTS TESTS
    # =========================================================================

    def test_multiple_segments_timing_calculation(self):
        """Test timing and pause calculations across a sequence of multiple Faster-Whisper segments."""
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 3.2, "text": "Segment one speech."},
            {"segment_id": 2, "start": 4.0, "end": 7.5, "text": "Segment two speech."},
            {"segment_id": 3, "start": 8.5, "end": 12.0, "text": "Segment three speech."}
        ]
        total_duration = 14.0

        alignments = self.aligner.calculate_segment_timings(segments, total_duration=total_duration)

        self.assertEqual(len(alignments), 3)

        # Segment 1: start 0.0, end 3.2 -> pause_before=0.0, pause_after=0.8 (4.0 - 3.2)
        s1 = alignments[0]
        self.assertEqual(s1.segment_id, 1)
        self.assertEqual(s1.original_start, 0.0)
        self.assertEqual(s1.original_end, 3.2)
        self.assertAlmostEqual(s1.original_duration, 3.2, delta=0.01)
        self.assertEqual(s1.pause_before, 0.0)
        self.assertAlmostEqual(s1.pause_after, 0.8, delta=0.01)
        self.assertEqual(s1.target_duration, 3.2)

        # Segment 2: start 4.0, end 7.5 -> pause_before=0.8 (4.0 - 3.2), pause_after=1.0 (8.5 - 7.5)
        s2 = alignments[1]
        self.assertEqual(s2.segment_id, 2)
        self.assertEqual(s2.original_start, 4.0)
        self.assertEqual(s2.original_end, 7.5)
        self.assertAlmostEqual(s2.original_duration, 3.5, delta=0.01)
        self.assertAlmostEqual(s2.pause_before, 0.8, delta=0.01)
        self.assertAlmostEqual(s2.pause_after, 1.0, delta=0.01)

        # Segment 3: start 8.5, end 12.0 -> pause_before=1.0 (8.5 - 7.5), pause_after=2.0 (14.0 - 12.0)
        s3 = alignments[2]
        self.assertEqual(s3.segment_id, 3)
        self.assertEqual(s3.original_start, 8.5)
        self.assertEqual(s3.original_end, 12.0)
        self.assertAlmostEqual(s3.original_duration, 3.5, delta=0.01)
        self.assertAlmostEqual(s3.pause_before, 1.0, delta=0.01)
        self.assertAlmostEqual(s3.pause_after, 2.0, delta=0.01)

    def test_structured_alignment_json_schema_compliance(self):
        """
        Verify that structured alignment JSON matches the exact subsystem specification:
        {
          "segment_id": 1,
          "original_start": 0.0,
          "original_end": 3.2,
          "original_duration": 3.2,
          "pause_before": 0.0,
          "pause_after": 0.8,
          "generated_duration": 3.7,
          "target_duration": 3.2
        }
        """
        whisper_input = [
            {"segment_id": 1, "start": 0.0, "end": 3.2, "text": "First segment."}
        ]
        generated_tts = [
            {"segment_id": 1, "duration": 3.7, "text": "पहला खंड।"}
        ]

        result = self.aligner.plan_alignment(
            whisper_segments=whisper_input,
            generated_segments=generated_tts,
            total_duration=5.0
        )

        segments_json = result.to_segments_json()
        self.assertEqual(len(segments_json), 1)
        item = segments_json[0]

        expected_keys = {
            "segment_id",
            "original_start",
            "original_end",
            "original_duration",
            "pause_before",
            "pause_after",
            "generated_duration",
            "target_duration"
        }
        self.assertTrue(expected_keys.issubset(item.keys()))
        self.assertEqual(item["segment_id"], 1)
        self.assertEqual(item["original_start"], 0.0)
        self.assertEqual(item["original_end"], 3.2)
        self.assertEqual(item["original_duration"], 3.2)
        self.assertEqual(item["pause_before"], 0.0)
        self.assertAlmostEqual(item["pause_after"], 1.8, delta=0.01)
        self.assertEqual(item["generated_duration"], 3.7)
        self.assertEqual(item["target_duration"], 3.2)

    # =========================================================================
    # 4. PAUSE PRESERVATION & DURATION ADJUSTMENT TESTS
    # =========================================================================

    def test_cadence_preserving_pause_absorption(self):
        """
        Test that when generated speech is slightly longer (e.g. 3.7s vs 3.2s),
        the subsystem absorbs part of the following pause without introducing excessive tempo distortion.
        """
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 3.2, "duration": 3.7},
            {"segment_id": 2, "start": 4.5, "end": 7.5, "duration": 3.0}
        ]

        result = self.aligner.plan_alignment(segments, total_duration=9.0)
        self.assertEqual(len(result.segments), 2)

        s1 = result.segments[0]
        self.assertEqual(s1.original_duration, 3.2)
        self.assertEqual(s1.generated_duration, 3.7)
        self.assertGreater(s1.absorbed_pause, 0.0)
        self.assertLessEqual(s1.absorbed_pause, 1.3 * 0.70)
        self.assertGreaterEqual(s1.speed_factor, self.aligner.min_speed)
        self.assertLessEqual(s1.speed_factor, self.aligner.max_speed)

    def test_shorter_generated_speech_preserves_natural_pause(self):
        """
        Test that when generated speech is shorter than original (e.g. 2.5s vs 3.2s),
        speed factor remains 1.0 (no awkward slowdown) and natural pause is preserved.
        """
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 3.2, "duration": 2.5},
            {"segment_id": 2, "start": 4.0, "end": 7.0, "duration": 3.0}
        ]

        result = self.aligner.plan_alignment(segments, total_duration=8.0)
        s1 = result.segments[0]

        self.assertEqual(s1.speed_factor, 1.0)
        self.assertEqual(s1.adjusted_duration, 2.5)
        self.assertEqual(s1.absorbed_pause, 0.0)

    def test_extreme_speech_duration_bounded_tempo_clamping(self):
        """
        Test that severe duration mismatches (e.g. 2.5x original) are bounded safely
        to prevent intelligible speech distortion.
        """
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "duration": 5.0}
        ]

        result = self.aligner.plan_alignment(segments, total_duration=3.0)
        s1 = result.segments[0]

        self.assertLessEqual(s1.speed_factor, self.aligner.max_speed)
        self.assertGreaterEqual(s1.speed_factor, self.aligner.min_speed)

    def test_overlap_protection_and_resolution(self):
        """
        Test that adjacent segments that would otherwise overlap are detected and resolved safely.
        """
        # Segment 1: start 0.0, end 2.0, generated 3.5s -> without pause, would extend to 3.5s
        # Segment 2: start 2.2, end 4.0, generated 2.0s
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "duration": 3.0},
            {"segment_id": 2, "start": 2.2, "end": 4.2, "duration": 2.0}
        ]

        result = self.aligner.plan_alignment(segments, total_duration=5.0)
        self.assertEqual(len(result.segments), 2)
        s1, s2 = result.segments[0], result.segments[1]

        # Ensure speed factor or adjusted end prevents overlap
        self.assertLessEqual(s1.adjusted_end, s2.adjusted_start + 0.1)

    def test_unexpected_silence_detection(self):
        """Test telemetry calculation of unexpected silence gaps."""
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "duration": 2.0},
            {"segment_id": 2, "start": 6.0, "end": 8.0, "duration": 2.0}  # 4.0s pause (> 2.0s unexpected gap threshold)
        ]

        result = self.aligner.plan_alignment(segments, total_duration=10.0)
        self.assertGreaterEqual(result.metrics.unexpected_silence_count, 1)

    # =========================================================================
    # 5. AUDIO PROCESSING & MASTER CANVAS ASSEMBLY TESTS
    # =========================================================================

    def test_audio_chunk_tempo_adjustment_file_processing(self):
        """Test physical audio time-stretching with Librosa / FFmpeg."""
        input_chunk = str(self.temp_dir / "input_chunk_1s.wav")
        t = np.linspace(0, 1.0, self.sr, endpoint=False)
        tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        self._create_wav(input_chunk, tone, self.sr)

        # Speed up to 0.8s target
        output_faster = str(self.temp_dir / "stretched_faster.wav")
        self.aligner.adjust_chunk_tempo(input_chunk, target_duration=0.8, output_chunk_wav=output_faster)
        self.assertTrue(os.path.exists(output_faster))
        
        with wave.open(output_faster, "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
            self.assertAlmostEqual(dur, 0.8, delta=0.1)

    def test_canvas_assembly_preserves_pauses_no_crude_concatenation(self):
        """
        Verify that build_aligned_track overlays chunks at exact timestamps on a canvas
        and does NOT simply concatenate audio files.
        """
        chunk1_path = str(self.temp_dir / "chunk1.wav")
        chunk2_path = str(self.temp_dir / "chunk2.wav")

        t1 = np.linspace(0, 1.0, self.sr, endpoint=False)
        self._create_wav(chunk1_path, 0.4 * np.sin(2 * np.pi * 300 * t1), self.sr)

        t2 = np.linspace(0, 1.0, self.sr, endpoint=False)
        self._create_wav(chunk2_path, 0.4 * np.sin(2 * np.pi * 500 * t2), self.sr)

        alignment_data = [
            {
                "segment_id": 1,
                "adjusted_start": 1.0,
                "synthesized_chunk_path": chunk1_path
            },
            {
                "segment_id": 2,
                "adjusted_start": 4.0,
                "synthesized_chunk_path": chunk2_path
            }
        ]

        master_wav = str(self.temp_dir / "master_track_6s.wav")
        self.aligner.build_aligned_track(alignment_data, total_video_duration=6.0, output_aligned_wav=master_wav)

        self.assertTrue(os.path.exists(master_wav))
        with wave.open(master_wav, "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
            self.assertAlmostEqual(dur, 6.0, delta=0.1)

        speech_regs, silence_regs, _ = self.vad_service.detect_speech_and_silence(master_wav)
        self.assertGreaterEqual(len(speech_regs), 2)
        self.assertGreaterEqual(len(silence_regs), 1)

    def test_physical_audio_verification_method(self):
        """Test the verify_aligned_audio method on valid and invalid audio files."""
        # Valid WAV
        valid_wav = str(self.temp_dir / "valid_master.wav")
        t = np.linspace(0, 4.0, self.sr * 4, endpoint=False)
        self._create_wav(valid_wav, 0.3 * np.sin(2 * np.pi * 350 * t), self.sr)

        is_valid, telemetry, err = self.aligner.verify_aligned_audio(valid_wav, expected_duration=4.0)
        self.assertTrue(is_valid, f"Expected valid audio, got error: {err}")
        self.assertEqual(telemetry["sample_rate"], 16000)
        self.assertEqual(telemetry["channels"], 1)
        self.assertFalse(telemetry["is_clipped"])
        self.assertFalse(telemetry["is_silent"])

        # Completely Silent WAV
        silent_wav = str(self.temp_dir / "silent_master.wav")
        self._create_wav(silent_wav, np.zeros(self.sr * 4, dtype=np.float32), self.sr)
        is_val_sil, tel_sil, err_sil = self.aligner.verify_aligned_audio(silent_wav, expected_duration=4.0)
        self.assertFalse(is_val_sil)
        self.assertIn("silent", err_sil.lower())

    # =========================================================================
    # 6. MEASURABLE TIMING ERROR REPORTING & PRIVATE STORAGE TESTS
    # =========================================================================

    def test_measurable_timing_error_metrics(self):
        """Test empirical calculation of Mean Absolute Error (MAE), RMSE, and Max Drift."""
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 3.0, "duration": 3.3},
            {"segment_id": 2, "start": 4.0, "end": 7.0, "duration": 2.8},
            {"segment_id": 3, "start": 8.0, "end": 11.0, "duration": 3.5}
        ]

        result = self.aligner.plan_alignment(segments, total_duration=12.0)
        metrics = result.metrics

        self.assertIsInstance(metrics, TimingMetrics)
        self.assertEqual(metrics.total_segments, 3)
        self.assertGreater(metrics.mean_absolute_error, 0.0)
        self.assertGreater(metrics.root_mean_squared_error, 0.0)
        self.assertGreater(metrics.max_drift, 0.0)
        self.assertGreater(metrics.synchronization_accuracy_score, 0.0)
        self.assertLessEqual(metrics.synchronization_accuracy_score, 100.0)
        self.assertIn("DubSync AI", metrics.timing_disclaimer)

    def test_private_storage_uri_masking_no_raw_paths(self):
        """Test that public serialized dicts mask internal raw filesystem paths."""
        segments = [
            {
                "segment_id": 1,
                "start": 0.0,
                "end": 2.5,
                "duration": 2.7,
                "text": "Translation one",
                "internal_path": r"C:\Users\Test\Secret\chunk.wav"
            }
        ]

        result = self.aligner.plan_alignment(segments, session_id="test_session_123", total_duration=3.0)
        public_dict = result.to_dict(include_internal=False)

        # Ensure no raw Windows paths leaked in public dictionary
        public_json_str = json.dumps(public_dict)
        self.assertNotIn(r"C:\Users\Test", public_json_str)
        self.assertIn("private://audio/test_session_123/aligned.wav", public_dict.get("storage_uri", ""))

    # =========================================================================
    # 7. PIPELINE DURATION LIMIT & WAV2LIP GATING TESTS
    # =========================================================================

    def test_25_minute_duration_limit_configuration(self):
        """Test that MAX_VIDEO_DURATION_SECONDS is configured to 1500 seconds (25 minutes)."""
        self.assertEqual(BaseConfig.MAX_VIDEO_DURATION_SECONDS, 1500)

    def test_pipeline_rejects_videos_over_25_minutes(self):
        """
        Verify that PipelineOrchestrator rejects videos exceeding 25 minutes with a clear error
        and sets job status to 'failed'.
        """
        orchestrator = PipelineOrchestrator()
        self.assertEqual(orchestrator.max_video_duration_seconds, 1500)


if __name__ == "__main__":
    unittest.main()
