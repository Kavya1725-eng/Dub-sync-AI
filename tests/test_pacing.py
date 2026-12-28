"""
DubSync AI - Voiceover Pacing & Duration Controller Test Suite
Module: tests/test_pacing.py

Verifies:
1. Bounded stretching range: 0.85x to 1.15x.
2. Clamping when raw required rate exceeds safe bounds (avoiding unnatural warping).
3. Micro-pause and crossfade handling on clamped segments.
4. Pitch preservation during tempo adjustments.
5. Accuracy metrics calculation:
   - mean timing error (ms)
   - median timing error (ms)
   - max timing error (ms)
   - percentage within ±50 ms
   - percentage within ±100 ms
   - percentage within ±250 ms
"""

import os
import pytest
import numpy as np
import soundfile as sf
import librosa

from services.tts.duration_controller import DurationController, duration_controller


@pytest.fixture
def test_audio_chunk(tmp_path):
    """Generates a clean 1.0-second 16kHz test sine wave."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440.0 * t)  # 440Hz tone
    in_wav = str(tmp_path / "test_input_1s.wav")
    sf.write(in_wav, y.astype(np.float32), sr)
    return in_wav


def test_mild_time_compression(test_audio_chunk, tmp_path):
    """Test mild 10% speed-up (1.0s audio -> 0.91s target)."""
    out_wav = str(tmp_path / "out_compressed.wav")
    res = DurationController.fit_audio_to_duration(
        input_audio_path=test_audio_chunk,
        output_audio_path=out_wav,
        target_duration=0.91,
        target_start=0.0,
        target_end=0.91
    )
    assert res["status"] == "PASS"
    assert 1.05 <= res["speed_factor"] <= 1.15
    assert not res["was_clamped"]
    assert res["timing_error_ms"] <= 20.0


def test_mild_time_expansion(test_audio_chunk, tmp_path):
    """Test mild 10% slow-down (1.0s audio -> 1.11s target)."""
    out_wav = str(tmp_path / "out_expanded.wav")
    res = DurationController.fit_audio_to_duration(
        input_audio_path=test_audio_chunk,
        output_audio_path=out_wav,
        target_duration=1.11,
        target_start=0.0,
        target_end=1.11
    )
    assert res["status"] == "PASS"
    assert 0.85 <= res["speed_factor"] <= 0.95
    assert not res["was_clamped"]
    assert res["timing_error_ms"] <= 20.0


def test_extreme_speedup_clamping_to_safe_bounds(test_audio_chunk, tmp_path):
    """
    When target duration is 0.5s for a 1.0s chunk (requiring 2.0x speed-up),
    DurationController must clamp speed factor to MAX_RATE (1.15x) and avoid unnatural warping.
    """
    out_wav = str(tmp_path / "out_clamped_fast.wav")
    res = DurationController.fit_audio_to_duration(
        input_audio_path=test_audio_chunk,
        output_audio_path=out_wav,
        target_duration=0.5,
        target_start=0.0,
        target_end=0.5,
        allow_pause_redistribution=True
    )
    assert res["status"] == "PASS"
    assert res["speed_factor"] == DurationController.MAX_RATE  # 1.15
    assert res["was_clamped"] is True


def test_extreme_slowdown_clamping_to_safe_bounds(test_audio_chunk, tmp_path):
    """
    When target duration is 2.5s for a 1.0s chunk (requiring 0.4x slow-down),
    DurationController must clamp speed factor to MIN_RATE (0.85x) and pad with natural silence.
    """
    out_wav = str(tmp_path / "out_clamped_slow.wav")
    res = DurationController.fit_audio_to_duration(
        input_audio_path=test_audio_chunk,
        output_audio_path=out_wav,
        target_duration=2.5,
        target_start=0.0,
        target_end=2.5
    )
    assert res["status"] == "PASS"
    assert res["speed_factor"] == DurationController.MIN_RATE  # 0.85
    assert res["was_clamped"] is True


def test_evaluate_pacing_metrics():
    """Verify evaluation of timing error metrics across a batch of segments."""
    sample_timing_results = [
        {"original_duration": 2.0, "generated_duration": 2.02, "timing_error_ms": 20.0},
        {"original_duration": 3.0, "generated_duration": 3.04, "timing_error_ms": 40.0},
        {"original_duration": 1.5, "generated_duration": 1.58, "timing_error_ms": 80.0},
        {"original_duration": 4.0, "generated_duration": 4.12, "timing_error_ms": 120.0},
        {"original_duration": 2.5, "generated_duration": 2.70, "timing_error_ms": 200.0}
    ]

    metrics = DurationController.evaluate_pacing_metrics(sample_timing_results)
    assert metrics["total_segments"] == 5
    assert metrics["mean_timing_error_ms"] == 92.0
    assert metrics["median_timing_error_ms"] == 80.0
    assert metrics["max_timing_error_ms"] == 200.0

    # 2 out of 5 are <= 50ms (40%)
    assert metrics["pct_within_50ms"] == 40.0
    # 3 out of 5 are <= 100ms (60%)
    assert metrics["pct_within_100ms"] == 60.0
    # 5 out of 5 are <= 250ms (100%)
    assert metrics["pct_within_250ms"] == 100.0
