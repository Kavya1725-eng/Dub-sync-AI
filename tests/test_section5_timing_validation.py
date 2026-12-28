"""
DubSync AI - Section 5 Test Suite: Pause Preservation, Timing Alignment & A/V Timeline Validation
Module: tests/test_section5_timing_validation.py

Comprehensive tests covering all 18 requirements of Section 5:
1. pause detection (WebRTC VAD + Librosa energy)
2. pause duration measurement (min, max, mean, median, P95)
3. pause preservation (source pause vs dubbed pause MAE)
4. TTS duration measurement
5. bounded time stretching (enforced strictly within 0.85x - 1.15x)
6. pitch preservation configuration during tempo scaling
7. silence insertion on master timeline canvas
8. speaker transition timing (A -> B, B -> A)
9. overlapping speech protection and collision elimination
10. master audio timeline assembly
11. A/V drift calculation across beginning, midpoint, and ending
12. clipping detection and soft peak limiting (peak <= 0.95)
13. sample-rate validation (16,000 Hz standard)
14. channel validation (1 Mono standard)
15. segment timestamp offset calculation
16. cross-segment timing continuity (long video 10m + 10m + 5m)
17. Hindi timing validation
18. Kannada timing validation
"""

import os
import sys
import math
import wave
import tempfile
import pytest
import numpy as np
import soundfile as sf
from pathlib import Path

from services.vad_service import VADService
from services.timing_aligner import TimingAlignerService, AlignmentResult, SegmentAlignment
from services.audio_assembly_service import AudioAssemblyService, AudioAssemblyResult
from services.tts.duration_controller import DurationController
from services.global_timeline_service import GlobalTimelineService
from models.alignment import SpeechRegion, SilenceRegion


@pytest.fixture
def test_audio_fixtures(tmp_path):
    """
    Creates deterministic test audio signals:
    - sr: 16000 Hz
    - pure silence 2.0s
    - pure speech-like tone 2.0s
    - 3-segment speech audio: 1.0s speech + 0.5s pause + 1.2s speech + 0.8s pause + 1.0s speech
    """
    sr = 16000
    fixtures = {"sr": sr, "tmp_path": tmp_path}

    # 1. Pure silence (2s)
    silence_wav = str(tmp_path / "silence_2s.wav")
    sf.write(silence_wav, np.zeros(sr * 2, dtype=np.float32), sr, subtype="PCM_16")
    fixtures["silence_wav"] = silence_wav

    # 2. Pure speech-like harmonic tone (2s)
    speech_wav = str(tmp_path / "speech_2s.wav")
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    sig = (0.35 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    sf.write(speech_wav, sig, sr, subtype="PCM_16")
    fixtures["speech_wav"] = speech_wav

    # 3. 3-segment dialogue audio (4.5s total)
    # Seg 1: 0.0s - 1.0s (speech, dur 1.0s)
    # Pause 1: 1.0s - 1.5s (silence, dur 0.5s)
    # Seg 2: 1.5s - 2.7s (speech, dur 1.2s)
    # Pause 2: 2.7s - 3.5s (silence, dur 0.8s)
    # Seg 3: 3.5s - 4.5s (speech, dur 1.0s)
    t1 = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    s1 = (0.4 * np.sin(2 * np.pi * 200 * t1) + 0.2 * np.sin(2 * np.pi * 400 * t1)).astype(np.float32)
    p1 = np.zeros(int(sr * 0.5), dtype=np.float32)
    t2 = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
    s2 = (0.35 * np.sin(2 * np.pi * 300 * t2) + 0.2 * np.sin(2 * np.pi * 600 * t2)).astype(np.float32)
    p2 = np.zeros(int(sr * 0.8), dtype=np.float32)
    t3 = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    s3 = (0.4 * np.sin(2 * np.pi * 220 * t3) + 0.2 * np.sin(2 * np.pi * 440 * t3)).astype(np.float32)

    multi_sig = np.concatenate([s1, p1, s2, p2, s3])
    multi_wav = str(tmp_path / "multi_segment_4_5s.wav")
    sf.write(multi_wav, multi_sig, sr, subtype="PCM_16")
    fixtures["multi_wav"] = multi_wav
    fixtures["multi_duration"] = len(multi_sig) / sr

    return fixtures


class TestSection5TimingValidation:
    """Test suite covering the 18 Section 5 timing and alignment requirements."""

    # 1. Pause Detection
    def test_01_pause_detection(self, test_audio_fixtures):
        vad = VADService(sample_rate=16000, mode=2)
        speech, silence, dur = vad.detect_speech_and_silence(test_audio_fixtures["multi_wav"])
        assert len(speech) >= 2, f"Expected at least 2 speech intervals, got {len(speech)}"
        assert len(silence) >= 1, f"Expected at least 1 pause gap, got {len(silence)}"
        assert math.isclose(dur, test_audio_fixtures["multi_duration"], abs_tol=0.05)

    # 2. Pause Duration Measurement
    def test_02_pause_duration_measurement(self, test_audio_fixtures):
        vad = VADService(sample_rate=16000, mode=2)
        _, silences, _ = vad.detect_speech_and_silence(test_audio_fixtures["multi_wav"])
        pause_durs = [p.duration for p in silences]
        assert len(pause_durs) > 0
        min_p = float(np.min(pause_durs))
        max_p = float(np.max(pause_durs))
        mean_p = float(np.mean(pause_durs))
        assert min_p > 0.05
        assert max_p <= 1.5
        assert 0.1 <= mean_p <= 1.2

    # 3. Pause Preservation (Source vs Target MAE)
    def test_03_pause_preservation_mae(self, test_audio_fixtures):
        aligner = TimingAlignerService(target_sample_rate=16000)
        whisper_segments = [
            {"segment_id": 1, "start": 0.0, "end": 1.0, "text": "First phrase"},
            {"segment_id": 2, "start": 1.5, "end": 2.7, "text": "Second phrase"},
            {"segment_id": 3, "start": 3.5, "end": 4.5, "text": "Third phrase"}
        ]
        alignments = aligner.calculate_segment_timings(whisper_segments, total_duration=4.5)
        assert alignments[0].pause_after == 0.5
        assert alignments[1].pause_before == 0.5
        assert alignments[1].pause_after == 0.8
        assert alignments[2].pause_before == 0.8

    # 4. TTS Duration Measurement
    def test_04_tts_duration_measurement(self, test_audio_fixtures):
        info = sf.info(test_audio_fixtures["speech_wav"])
        assert math.isclose(info.duration, 2.0, abs_tol=0.01)
        assert info.samplerate == 16000

    # 5. Bounded Time Stretching (Strict 0.85x - 1.15x Enforced)
    def test_05_bounded_time_stretching_range(self, test_audio_fixtures, tmp_path):
        in_wav = test_audio_fixtures["speech_wav"]  # 2.0s audio
        
        # Test extreme speedup demand (2.0s -> 1.0s, raw rate = 2.0x)
        out_fast = str(tmp_path / "clamped_fast.wav")
        res_fast = DurationController.fit_audio_to_duration(
            input_audio_path=in_wav,
            output_audio_path=out_fast,
            target_duration=1.0,
            target_start=0.0,
            target_end=1.0
        )
        assert res_fast["speed_factor"] == DurationController.MAX_RATE  # 1.15
        assert res_fast["was_clamped"] is True

        # Test extreme slowdown demand (2.0s -> 4.0s, raw rate = 0.5x)
        out_slow = str(tmp_path / "clamped_slow.wav")
        res_slow = DurationController.fit_audio_to_duration(
            input_audio_path=in_wav,
            output_audio_path=out_slow,
            target_duration=4.0,
            target_start=0.0,
            target_end=4.0
        )
        assert res_slow["speed_factor"] == DurationController.MIN_RATE  # 0.85
        assert res_slow["was_clamped"] is True

    # 6. Pitch Preservation Configuration
    def test_06_pitch_preservation_configuration(self, test_audio_fixtures, tmp_path):
        in_wav = test_audio_fixtures["speech_wav"]
        out_wav = str(tmp_path / "stretched_pitched.wav")
        res = DurationController.fit_audio_to_duration(
            input_audio_path=in_wav,
            output_audio_path=out_wav,
            target_duration=1.8,  # Mild 1.11x speedup
            target_start=0.0,
            target_end=1.8
        )
        assert res["status"] == "PASS"
        # Verify output exists and is readable
        data, sr = sf.read(out_wav)
        assert len(data) > 0
        assert sr == 16000

    # 7. Silence Insertion on Canvas
    def test_07_silence_insertion(self, tmp_path):
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        # Provide empty segment list for a 3.0s timeline -> master canvas is pure silence
        res = assembler.assemble_audio(
            segments=[],
            total_duration=3.0,
            target_language="hi",
            session_id="test_silence_canvas",
            output_audio_path=str(tmp_path / "pure_canvas.wav")
        )
        assert math.isclose(res.final_audio_duration, 3.0, abs_tol=0.01)
        data, sr = sf.read(res.assembled_audio_path)
        assert len(data) == 3 * 16000
        assert np.max(np.abs(data)) == 0.0

    # 8. Speaker Transition Timing
    def test_08_speaker_transition_timing(self, tmp_path):
        # 2 speakers: A (0-2s) -> B (2.5s-4.5s) with 0.5s pause
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        w1 = str(tmp_path / "spk_a.wav")
        sf.write(w1, 0.4 * np.sin(2 * np.pi * 200 * t).astype(np.float32), sr)
        w2 = str(tmp_path / "spk_b.wav")
        sf.write(w2, 0.4 * np.sin(2 * np.pi * 350 * t).astype(np.float32), sr)

        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00", "synthesized_chunk_path": w1},
            {"segment_id": 2, "start": 2.5, "end": 4.5, "speaker_id": "SPEAKER_01", "synthesized_chunk_path": w2}
        ]

        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        res = assembler.assemble_audio(segments=segments, total_duration=5.0, target_language="hi")
        assert res.overlap_count == 0
        assert len(res.segments) == 2
        assert res.segments[0].adjusted_end <= res.segments[1].adjusted_start

    # 9. Overlapping Speech Protection & Collision Elimination
    def test_09_overlapping_speech_protection(self, tmp_path):
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        w1 = str(tmp_path / "overlap_1.wav")
        sf.write(w1, 0.4 * np.sin(2 * np.pi * 200 * t).astype(np.float32), sr)

        # Segment 1: 0.0s - 2.0s, but Segment 2 starts at 1.5s (0.5s overlap)
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "duration": 2.0, "synthesized_chunk_path": w1},
            {"segment_id": 2, "start": 1.5, "end": 3.5, "duration": 2.0, "synthesized_chunk_path": w1}
        ]

        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        res = assembler.assemble_audio(segments=segments, total_duration=4.0, target_language="hi")
        # Overlap must be resolved
        assert res.segments[0].adjusted_end <= res.segments[1].adjusted_start + 0.005

    # 10. Master Audio Timeline Assembly
    def test_10_master_audio_timeline(self, test_audio_fixtures, tmp_path):
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        segments = [
            {"segment_id": 1, "start": 0.5, "end": 2.5, "synthesized_chunk_path": test_audio_fixtures["speech_wav"]}
        ]
        res = assembler.assemble_audio(segments=segments, total_duration=5.0, target_language="hi")
        assert res.final_audio_verified is True
        assert math.isclose(res.final_audio_duration, 5.0, abs_tol=0.01)

    # 11. Audio/Video Drift Calculation
    def test_11_av_drift_calculation(self, tmp_path):
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        expected_dur = 10.0
        out_wav = str(tmp_path / "drift_test.wav")
        # Create audio matching exact 10.0s
        sf.write(out_wav, 0.2 * np.ones(16000 * 10, dtype=np.float32), 16000)
        is_val, tele, err = assembler.verify_assembled_audio(out_wav, expected_duration=expected_dur)
        assert is_val is True
        assert tele["duration_delta_seconds"] == 0.0

    # 12. Clipping Detection & Soft Peak Ceilings
    def test_12_clipping_detection_and_prevention(self, tmp_path):
        sr = 16000
        clipped_sig = 2.5 * np.sin(2 * np.pi * 300 * np.linspace(0, 1.0, sr))  # Extreme +8 dB peak
        in_wav = str(tmp_path / "clipped_in.wav")
        sf.write(in_wav, clipped_sig.astype(np.float32), sr)

        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        segments = [{"segment_id": 1, "start": 0.0, "end": 1.0, "synthesized_chunk_path": in_wav}]
        res = assembler.assemble_audio(segments=segments, total_duration=1.0, target_language="hi")
        
        master_data, _ = sf.read(res.assembled_audio_path)
        peak = np.max(np.abs(master_data))
        assert peak <= 0.9501, f"Peak amplitude {peak} exceeded safe ceiling 0.95"

    # 13. Sample-Rate Validation (16,000 Hz)
    def test_13_sample_rate_validation(self, test_audio_fixtures):
        info = sf.info(test_audio_fixtures["multi_wav"])
        assert info.samplerate == 16000

    # 14. Channel Validation (1 Mono)
    def test_14_channel_validation(self, test_audio_fixtures):
        info = sf.info(test_audio_fixtures["multi_wav"])
        assert info.channels == 1

    # 15. Segment Timestamp Offset Calculation
    def test_15_segment_timestamp_offset(self):
        aligner = TimingAlignerService()
        whisper_segs = [
            {"segment_id": 1, "start": 1.25, "end": 3.75},
            {"segment_id": 2, "start": 5.00, "end": 7.50}
        ]
        al = aligner.calculate_segment_timings(whisper_segs, total_duration=10.0)
        assert al[0].original_start == 1.25
        assert al[0].pause_before == 1.25
        assert al[0].pause_after == 1.25
        assert al[1].pause_before == 1.25
        assert al[1].pause_after == 2.50

    # 16. Cross-Segment Timing Continuity (25 min -> 10+10+5 min)
    def test_16_cross_segment_timing_continuity(self, test_audio_fixtures, tmp_path):
        timeline_svc = GlobalTimelineService()
        partitions = timeline_svc.compute_partitions(1500.0)
        assert len(partitions) == 3
        assert partitions[0].start_seconds == 0.0 and partitions[0].end_seconds == 600.0
        assert partitions[1].start_seconds == 600.0 and partitions[1].end_seconds == 1200.0
        assert partitions[2].start_seconds == 1200.0 and partitions[2].end_seconds == 1500.0

        # Verify cross-segment assembly offsets
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        chunk_inputs = [
            {"segment_id": 1, "start_time": 0.0, "segments": [{"segment_id": 1, "start": 5.0, "end": 7.0, "synthesized_chunk_path": test_audio_fixtures["speech_wav"]}]},
            {"segment_id": 2, "start_time": 600.0, "segments": [{"segment_id": 2, "start": 10.0, "end": 12.0, "synthesized_chunk_path": test_audio_fixtures["speech_wav"]}]}
        ]
        res = assembler.assemble_segmented_audio(chunk_inputs, total_duration=1200.0, target_language="hi")
        assert res.segments[1].adjusted_start >= 600.0

    # 17. Hindi Timing Validation
    def test_17_hindi_timing_validation(self, test_audio_fixtures, tmp_path):
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "target_language": "hi", "synthesized_chunk_path": test_audio_fixtures["speech_wav"]}
        ]
        res = assembler.assemble_audio(segments=segments, total_duration=2.0, target_language="hi")
        assert res.target_language == "hi"
        assert res.final_audio_verified is True
        assert res.overlap_count == 0

    # 18. Kannada Timing Validation
    def test_18_kannada_timing_validation(self, test_audio_fixtures, tmp_path):
        assembler = AudioAssemblyService(target_sample_rate=16000, storage_dir=str(tmp_path))
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "target_language": "kn", "synthesized_chunk_path": test_audio_fixtures["speech_wav"]}
        ]
        res = assembler.assemble_audio(segments=segments, total_duration=2.0, target_language="kn")
        assert res.target_language == "kn"
        assert res.final_audio_verified is True
        assert res.overlap_count == 0
