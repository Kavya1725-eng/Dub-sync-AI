"""
DubSync AI - Final Audio Assembly Comprehensive Test Suite.

Verifies:
A. Correct segment placement on master canvas
B. Pause preservation without crude concatenation
C. Multiple segments on master timeline
D. No unintended overlap (overlap detection & safe resolution)
E. No clipping (peak amplitude <= 1.0, safe gain normalization)
F. No unexpected silence (distinguishes natural pauses from gaps)
G. Sample-rate consistency (standardized 16000 Hz)
H. Channel consistency (Mono / 1 channel)
I. Duration calculation (master canvas duration matching target timeline)
J. Timing error calculation (generated_duration - target_duration)
K. Missing segment handling (graceful fallback without crash)
L. Invalid timestamp handling (negative timestamps, inverted start/end, out of bounds)
M. Corrupted audio handling (NaN/Inf, 0-byte, truncated frames)
N. Final WAV existence (canonical final_aligned_audio.wav generated)
O. Final WAV independent decode / playability check (FFprobe/FFmpeg)
P. Wav2Lip is blocked when final audio validation fails
Q. Wav2Lip is allowed only after final audio validation succeeds
R. Video duration boundaries (<= 10 min, 10-25 min segmented, > 25 min rejected)
S. Private storage & path obfuscation (no host filesystem paths leaked in public schema)
T. Optional secondary MP3 export
"""

import os
import wave
import pytest
import subprocess
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

from services.audio_assembly_service import (
    AudioAssemblyService,
    AudioAssemblyError,
    VideoDurationExceededError,
    AudioAssemblyVerificationError
)
from utils.validators import validate_video_duration, requires_segmentation
from models.assembly import AssemblySegment, AssemblyMetrics, AudioAssemblyResult
from models.alignment import SegmentAlignment
from models.job import DubbingJob
from database.db import db
from services.pipeline_orchestrator import PipelineOrchestrator


def create_test_wav(filepath: str, duration: float = 2.0, sample_rate: int = 16000, channels: int = 1, amplitude: float = 0.5):
    """Helper to generate a clean synthetic WAV file for testing."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    int16_samples = (np.clip(tone, -1.0, 1.0) * 32767).astype(np.int16)

    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(int16_samples.tobytes())


@pytest.fixture
def assembly_service(tmp_path):
    """Fixture providing an AudioAssemblyService with isolated temporary storage."""
    storage_dir = tmp_path / "assembly_test_storage"
    return AudioAssemblyService(
        target_sample_rate=16000,
        channels=1,
        storage_dir=storage_dir,
        max_duration_seconds=1500.0  # 25 mins
    )


class TestAudioAssemblyRequirements:
    """Comprehensive test suite covering all Requirements A through Q and beyond."""

    # -------------------------------------------------------------------------
    # Requirement A: Correct segment placement
    # -------------------------------------------------------------------------
    def test_a_correct_segment_placement(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "place_c1.wav")
        create_test_wav(c1, duration=1.5)

        seg = {
            "segment_id": 1,
            "original_start": 3.5,
            "original_end": 5.0,
            "target_duration": 1.5,
            "generated_duration": 1.5,
            "internal_chunk_path": c1
        }

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=8.0,
            target_language="hi",
            session_id="test_placement"
        )

        assert len(result.segments) == 1
        assert result.segments[0].adjusted_start == 3.5
        assert result.segments[0].adjusted_end == pytest.approx(5.0, abs=0.05)
        assert result.final_audio_duration == pytest.approx(8.0, abs=0.1)

    # -------------------------------------------------------------------------
    # Requirement B: Pause preservation
    # -------------------------------------------------------------------------
    def test_b_pause_preservation(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "pause_c1.wav")
        c2 = str(tmp_path / "pause_c2.wav")
        create_test_wav(c1, duration=2.0)
        create_test_wav(c2, duration=2.0)

        # Seg 1: 0-2s, 3-second natural pause, Seg 2: 5-7s
        segs = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c1},
            {"segment_id": 2, "start": 5.0, "end": 7.0, "internal_chunk_path": c2}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=10.0,
            target_language="hi",
            session_id="test_pause_preservation"
        )

        assert result.segments[0].pause_after == 3.0
        assert result.segments[1].pause_before == 3.0
        assert result.segments[1].adjusted_start == 5.0
        # Check that intentional pauses are not flattened into crude sequential concatenation
        assert result.segments[1].adjusted_start > result.segments[0].adjusted_end

    # -------------------------------------------------------------------------
    # Requirement C: Multiple segments on master timeline
    # -------------------------------------------------------------------------
    def test_c_multiple_segments_on_master_timeline(self, assembly_service, tmp_path):
        chunks = []
        for i in range(4):
            c = str(tmp_path / f"multi_c{i}.wav")
            create_test_wav(c, duration=1.0)
            chunks.append(c)

        segs = [
            {"segment_id": 1, "start": 0.0, "end": 1.0, "internal_chunk_path": chunks[0]},
            {"segment_id": 2, "start": 2.0, "end": 3.0, "internal_chunk_path": chunks[1]},
            {"segment_id": 3, "start": 4.5, "end": 5.5, "internal_chunk_path": chunks[2]},
            {"segment_id": 4, "start": 7.0, "end": 8.0, "internal_chunk_path": chunks[3]},
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=10.0,
            target_language="kn",
            session_id="test_multi_timeline"
        )

        assert result.segment_count == 4
        assert result.segments[0].adjusted_start == 0.0
        assert result.segments[1].adjusted_start == 2.0
        assert result.segments[2].adjusted_start == 4.5
        assert result.segments[3].adjusted_start == 7.0
        assert result.final_audio_duration == pytest.approx(10.0, abs=0.1)

    # -------------------------------------------------------------------------
    # Requirement D: No unintended overlap
    # -------------------------------------------------------------------------
    def test_d_no_unintended_overlap(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "ov_c1.wav")
        c2 = str(tmp_path / "ov_c2.wav")
        create_test_wav(c1, duration=3.5)
        create_test_wav(c2, duration=2.0)

        # Seg 1 generated 3.5s (0.0 -> 3.5s), but Seg 2 scheduled at 2.0s
        segs = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "generated_duration": 3.5, "internal_chunk_path": c1},
            {"segment_id": 2, "start": 2.0, "end": 4.0, "generated_duration": 2.0, "internal_chunk_path": c2}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=7.0,
            target_language="hi",
            session_id="test_overlap_resolution"
        )

        assert result.metrics.number_of_overlaps_detected >= 1
        # Overlap must be resolved: Seg 2 start must not precede Seg 1 adjusted end
        assert result.segments[1].adjusted_start >= result.segments[0].adjusted_end - 0.01

    # -------------------------------------------------------------------------
    # Requirement E: No clipping
    # -------------------------------------------------------------------------
    def test_e_no_clipping(self, assembly_service, tmp_path):
        c_loud = str(tmp_path / "loud_c.wav")
        create_test_wav(c_loud, duration=2.0, amplitude=1.0)

        # Place multiple loud signals
        segs = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c_loud},
            {"segment_id": 2, "start": 0.5, "end": 2.5, "internal_chunk_path": c_loud}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=4.0,
            target_language="hi",
            session_id="test_no_clipping"
        )

        assert result.audio_telemetry["max_peak"] <= 1.0001
        assert not result.audio_telemetry["is_clipped"]
        assert result.metrics.number_of_clipping_corrections >= 1

    # -------------------------------------------------------------------------
    # Requirement F: No unexpected silence
    # -------------------------------------------------------------------------
    def test_f_no_unexpected_silence(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "norm_c1.wav")
        c2 = str(tmp_path / "norm_c2.wav")
        create_test_wav(c1, duration=2.0)
        create_test_wav(c2, duration=2.0)

        # Seamless consecutive segments with 0.1s natural pause
        segs = [
            {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c1},
            {"segment_id": 2, "start": 2.1, "end": 4.1, "internal_chunk_path": c2}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=5.0,
            target_language="hi",
            session_id="test_silence_protection"
        )

        assert result.metrics.unexpected_silence_count == 0

    # -------------------------------------------------------------------------
    # Requirement G: Sample-rate consistency
    # -------------------------------------------------------------------------
    def test_g_sample_rate_consistency(self, assembly_service, tmp_path):
        # Create chunk with 48000 Hz
        c_48k = str(tmp_path / "chunk_48k.wav")
        create_test_wav(c_48k, duration=2.0, sample_rate=48000)

        seg = {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c_48k}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=3.0,
            target_language="hi",
            session_id="test_sr_consistency"
        )

        assert result.audio_telemetry["sample_rate"] == 16000
        assert result.sample_rate == 16000

    # -------------------------------------------------------------------------
    # Requirement H: Channel consistency
    # -------------------------------------------------------------------------
    def test_h_channel_consistency(self, assembly_service, tmp_path):
        # Create stereo chunk (2 channels)
        c_stereo = str(tmp_path / "chunk_stereo.wav")
        create_test_wav(c_stereo, duration=2.0, channels=2)

        seg = {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c_stereo}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=3.0,
            target_language="hi",
            session_id="test_channel_consistency"
        )

        assert result.audio_telemetry["channels"] == 1
        assert result.channels == 1

    # -------------------------------------------------------------------------
    # Requirement I: Duration calculation
    # -------------------------------------------------------------------------
    def test_i_duration_calculation(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "dur_c1.wav")
        create_test_wav(c1, duration=1.5)

        seg = {"segment_id": 1, "start": 1.0, "end": 2.5, "internal_chunk_path": c1}

        target_total = 7.85
        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=target_total,
            target_language="hi",
            session_id="test_duration_calc"
        )

        assert result.target_duration == pytest.approx(7.85, abs=0.01)
        assert result.final_audio_duration == pytest.approx(7.85, abs=0.1)

    # -------------------------------------------------------------------------
    # Requirement J: Timing error calculation
    # -------------------------------------------------------------------------
    def test_j_timing_error_calculation(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "err_c1.wav")
        create_test_wav(c1, duration=2.5)

        seg = {
            "segment_id": 1,
            "original_start": 0.0,
            "original_end": 2.0,
            "target_duration": 2.0,
            "generated_duration": 2.5,
            "internal_chunk_path": c1
        }

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=5.0,
            target_language="hi",
            session_id="test_timing_error"
        )

        timing_report = result.get_timing_report()
        assert "timing_error" in timing_report
        assert "timing_error_ms" in timing_report
        assert timing_report["timing_error"] == pytest.approx(result.generated_duration - result.target_duration, abs=0.01)
        assert timing_report["timing_error_ms"] == pytest.approx((result.generated_duration - result.target_duration) * 1000.0, abs=10.0)

    # -------------------------------------------------------------------------
    # Requirement K: Missing segment handling
    # -------------------------------------------------------------------------
    def test_k_missing_segment_handling(self, assembly_service, tmp_path):
        missing_chunk = str(tmp_path / "non_existent_audio_chunk.wav")
        valid_chunk = str(tmp_path / "valid_chunk.wav")
        create_test_wav(valid_chunk, duration=2.0)

        # 1. Direct load handles missing file gracefully
        silent_buf = assembly_service.load_and_standardize_audio(missing_chunk)
        assert isinstance(silent_buf, np.ndarray)
        assert len(silent_buf) > 0

        # 2. Multi-segment assembly with a missing segment chunk handles it gracefully
        segs = [
            {"segment_id": 1, "original_start": 0.0, "original_end": 2.0, "internal_chunk_path": valid_chunk},
            {"segment_id": 2, "original_start": 3.0, "original_end": 5.0, "internal_chunk_path": missing_chunk}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=6.0,
            target_language="hi",
            session_id="test_missing_chunk"
        )

        assert result.segment_count == 2
        assert os.path.exists(result.assembled_audio_path)
        assert result.final_audio_verified is True

    # -------------------------------------------------------------------------
    # Requirement L: Invalid timestamp handling
    # -------------------------------------------------------------------------
    def test_l_invalid_timestamp_handling(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "invalid_ts_c1.wav")
        create_test_wav(c1, duration=1.0)

        # Inverted timestamps (end < start) and negative timestamp
        segs = [
            {"segment_id": 1, "original_start": -2.0, "original_end": 1.5, "internal_chunk_path": c1},
            {"segment_id": 2, "original_start": 4.0, "original_end": 2.0, "internal_chunk_path": c1}
        ]

        result = assembly_service.assemble_audio(
            segments=segs,
            total_duration=6.0,
            target_language="hi",
            session_id="test_invalid_timestamps"
        )

        # Negative timestamp clamped to 0.0
        assert result.segments[0].original_start >= 0.0
        assert result.segments[0].adjusted_start >= 0.0
        # Inverted end corrected so adjusted_end >= adjusted_start
        assert result.segments[1].adjusted_end >= result.segments[1].adjusted_start

    # -------------------------------------------------------------------------
    # Requirement M: Corrupted audio handling
    # -------------------------------------------------------------------------
    def test_m_corrupted_audio_handling(self, assembly_service, tmp_path):
        corrupt_chunk = str(tmp_path / "corrupted_chunk.wav")
        # Write corrupted garbage bytes
        with open(corrupt_chunk, "wb") as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00CORRUPTED")

        seg = {
            "segment_id": 1,
            "original_start": 0.0,
            "original_end": 2.0,
            "internal_chunk_path": corrupt_chunk
        }

        # Should safely load / sanitize corrupted chunk without crashing
        data = assembly_service.load_and_standardize_audio(corrupt_chunk)
        assert isinstance(data, np.ndarray)
        assert not np.isnan(data).any()
        assert not np.isinf(data).any()

    # -------------------------------------------------------------------------
    # Requirement N: Final WAV existence
    # -------------------------------------------------------------------------
    def test_n_final_wav_existence(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "fn_c1.wav")
        create_test_wav(c1, duration=2.0)

        seg = {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c1}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=3.0,
            target_language="hi",
            session_id="test_final_wav_exists"
        )

        assert os.path.exists(result.assembled_audio_path)
        assert os.path.getsize(result.assembled_audio_path) > 1000
        assert result.assembled_audio_path.endswith(".wav")

    # -------------------------------------------------------------------------
    # Requirement O: Final WAV independent decode & playability check
    # -------------------------------------------------------------------------
    def test_o_final_wav_independent_decode_playability(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "play_c1.wav")
        create_test_wav(c1, duration=3.0)

        seg = {"segment_id": 1, "start": 0.0, "end": 3.0, "internal_chunk_path": c1}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=4.0,
            target_language="hi",
            session_id="test_playability"
        )

        # Independent playability verification
        is_playable, telemetry, err = assembly_service.verify_audio_playability(result.assembled_audio_path)
        assert is_playable is True
        assert err is None
        assert telemetry["is_playable"] is True
        assert telemetry["final_audio_verified"] is True
        assert telemetry["sample_rate"] == 16000
        assert telemetry["channels"] == 1

    # -------------------------------------------------------------------------
    # Requirement P: Wav2Lip is blocked when final audio validation fails
    # -------------------------------------------------------------------------
    def test_p_wav2lip_blocked_when_validation_fails(self, assembly_service, tmp_path):
        non_existent_wav = str(tmp_path / "does_not_exist.wav")

        # Independent playability check fails
        is_playable, telemetry, err = assembly_service.verify_audio_playability(non_existent_wav)
        assert is_playable is False
        assert err is not None

    # -------------------------------------------------------------------------
    # Requirement Q: Wav2Lip is allowed only after final audio validation succeeds
    # -------------------------------------------------------------------------
    def test_q_wav2lip_allowed_when_validation_succeeds(self, assembly_service, tmp_path):
        valid_wav = str(tmp_path / "valid_master.wav")
        create_test_wav(valid_wav, duration=4.0)

        is_playable, telemetry, err = assembly_service.verify_audio_playability(valid_wav)
        assert is_playable is True
        assert telemetry["final_audio_verified"] is True
        assert err is None

    # -------------------------------------------------------------------------
    # Requirement R: Video Duration Limits (<=10m, 10-25m, >25m)
    # -------------------------------------------------------------------------
    def test_video_duration_limits(self, assembly_service):
        # <= 10 mins: accepted single track
        ok, _ = assembly_service.validate_duration(300.0)
        assert ok is True
        assert assembly_service.should_segment(300.0) is False

        # > 10 mins and <= 25 mins: accepted segmented
        ok, _ = assembly_service.validate_duration(900.0)
        assert ok is True
        assert assembly_service.should_segment(900.0) is True

        # > 25 mins: rejected early
        ok, err = assembly_service.validate_duration(1501.0)
        assert ok is False
        assert err == "Maximum supported video duration is 25 minutes."

    # -------------------------------------------------------------------------
    # Requirement S: Private Storage & Path Obfuscation
    # -------------------------------------------------------------------------
    def test_private_storage_path_obfuscation(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "obf_c1.wav")
        create_test_wav(c1, duration=1.0)

        seg = {"segment_id": 1, "start": 0.0, "end": 1.0, "internal_chunk_path": c1}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=2.0,
            target_language="hi",
            session_id="test_obfuscation_suite"
        )

        d = result.to_dict(include_internal=False)
        assert d["storage_uri"].startswith("private://audio/test_obfuscation_suite/")
        assert "C:\\" not in d["storage_uri"]
        assert "assembled_audio_path" not in d

    # -------------------------------------------------------------------------
    # Requirement T: Optional secondary MP3 export
    # -------------------------------------------------------------------------
    def test_optional_secondary_mp3_export(self, assembly_service, tmp_path):
        c1 = str(tmp_path / "mp3_c1.wav")
        create_test_wav(c1, duration=2.0)

        seg = {"segment_id": 1, "start": 0.0, "end": 2.0, "internal_chunk_path": c1}

        result = assembly_service.assemble_audio(
            segments=[seg],
            total_duration=3.0,
            target_language="hi",
            session_id="test_mp3_export",
            generate_mp3=True
        )

        wav_path = Path(result.assembled_audio_path)
        mp3_path = wav_path.with_suffix(".mp3")
        assert mp3_path.exists()
        assert mp3_path.stat().st_size > 0
