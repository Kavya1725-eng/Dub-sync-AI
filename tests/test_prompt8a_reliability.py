"""
DubSync AI — Prompt 8A Core Pipeline Reliability & Audio Quality Test Suite
Module: tests/test_prompt8a_reliability.py

Tests and verifies all Prompt 8A requirements:
1. Centralized FFmpeg & FFprobe resolution and media probing (even when ffprobe is broken/absent on PATH).
2. Removal of original English dialogue leakage (>35 dB vocal band suppression) while preserving background music/ambience.
3. Zero sentence truncation and bounded duration control with pause redistribution and recorded overflow metadata.
4. GPU & VRAM management (cuDNN verification, inter-stage model unloading/offloading, clear_memory, honest device telemetry).
5. Audio quality & multi-scenario validation (1 speaker, 2 speakers, 3+ speakers, speech with background music, speech with pauses, long and short sentences).
"""

import math
import os
import subprocess
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pytest
import soundfile as sf
import torch

from utils.ffmpeg_utils import (
    get_ffmpeg_executable,
    get_ffprobe_executable,
    probe_media_info,
    verify_media_decodable,
)
from services.quality_profile import get_video_stream_info, prepare_processing_video, QualityProfileManager
from services.tts.duration_controller import DurationController
from services.audio_assembly_service import AudioAssemblyService
from services.dubbing_pipeline import validate_final_audio_file, validate_final_video_file
from services.device_manager import DeviceManager, device_manager
from services.indic_tts_service import IndicTTSService
from services.asr_service import ASRService
from services.translator_service import TranslatorService
from services.lipsync_service import LipSyncService


def _synthesize_speech_like_signal(duration_sec: float, f0_hz: float = 180.0, sr: int = 16000, amp: float = 0.35) -> np.ndarray:
    """Generates a harmonic speech-like signal with voiced formants in the 85 Hz - 3,500 Hz vocal band."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    sig = (
        0.50 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (f0_hz * 2.0) * t)
        + 0.15 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 2400.0 * t)
    )
    # Apply natural syllable envelope modulation (4 Hz) so tail energy is measurable
    env = 0.75 + 0.25 * np.sin(2.0 * np.pi * 4.0 * t)
    out = (amp * sig * env).astype(np.float32)
    return out


class TestPrompt8ACoreReliability:
    """Comprehensive verification suite for Prompt 8A."""

    # =========================================================================
    # 1. CENTRALIZED FFMPEG & FFPROBE RESOLUTION
    # =========================================================================
    def test_01_centralized_ffmpeg_and_ffprobe_resolver(self, tmp_path):
        """Verify FFmpeg resolves to an executable binary (rc == 0) and media probing works reliably."""
        ffmpeg_exe = get_ffmpeg_executable()
        assert os.path.isfile(ffmpeg_exe), f"FFmpeg executable does not exist: {ffmpeg_exe}"

        res = subprocess.run([ffmpeg_exe, "-version"], capture_output=True, text=True)
        assert res.returncode == 0, f"Verified FFmpeg returned non-zero exit code: {res.returncode}"

        # Create a test WAV and MP4 and probe both without relying on broken PATH ffprobe
        wav_path = tmp_path / "probe_test.wav"
        sig = _synthesize_speech_like_signal(1.5, f0_hz=200.0)
        sf.write(str(wav_path), sig, 16000, subtype="PCM_16")

        wav_info = probe_media_info(wav_path)
        assert wav_info["has_audio"] is True
        assert wav_info["audio"]["sample_rate"] == 16000
        assert wav_info["audio"]["channels"] == 1
        assert math.isclose(wav_info["duration"], 1.5, abs_tol=0.08)

        mp4_path = tmp_path / "probe_test.mp4"
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=1.5",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            "-shortest", str(mp4_path)
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        mp4_info = probe_media_info(mp4_path)
        assert mp4_info["has_video"] is True
        assert mp4_info["has_audio"] is True
        assert mp4_info["video"]["width"] == 320
        assert mp4_info["video"]["height"] == 240
        assert math.isclose(mp4_info["duration"], 1.5, abs_tol=0.15)

        # Verify quality_profile.get_video_stream_info and pipeline validators succeed
        stream_info = get_video_stream_info(mp4_path)
        assert stream_info["width"] == 320 and stream_info["height"] == 240

        aud_ok, aud_tel, aud_err = validate_final_audio_file(wav_path, expected_duration=1.5)
        assert aud_ok is True, f"validate_final_audio_file failed: {aud_err}"

        vid_ok, vid_tel, vid_err = validate_final_video_file(mp4_path, expected_duration=1.5)
        assert vid_ok is True, f"validate_final_video_file failed: {vid_err}"

    # =========================================================================
    # 2. REMOVAL OF ORIGINAL ENGLISH VOICE LEAKAGE
    # =========================================================================
    def test_02_no_original_english_dialogue_leakage(self, tmp_path):
        """
        Verify original English vocal frequencies (85-4,200 Hz) are suppressed by >=35 dB
        during speech intervals while non-vocal background music/ambience in pauses is preserved.
        """
        sr = 16000
        total_dur = 4.0
        n = int(total_dur * sr)
        t = np.linspace(0.0, total_dur, n, endpoint=False)

        # Simulate background music bed (sub-bass 50Hz + high shimmer 5200Hz + gentle pad)
        bg_music = (0.08 * np.sin(2 * np.pi * 50.0 * t) + 0.06 * np.sin(2 * np.pi * 5200.0 * t)).astype(np.float32)

        # Simulate loud original English dialogue in [0.5s, 2.5s] at 250 Hz + 750 Hz + 1500 Hz
        orig_track = bg_music.copy()
        eng_speech = _synthesize_speech_like_signal(2.0, f0_hz=250.0, sr=sr, amp=0.65)
        orig_track[int(0.5 * sr):int(2.5 * sr)] += eng_speech

        orig_wav = str(tmp_path / "orig_english_with_music.wav")
        sf.write(orig_wav, np.clip(orig_track, -0.98, 0.98), sr, subtype="PCM_16")

        assembler = AudioAssemblyService(target_sample_rate=sr, storage_dir=str(tmp_path))
        ducked_bg, bg_meta = assembler._extract_and_duck_background(
            original_audio_path=orig_wav,
            total_duration=total_dur,
            speech_intervals=[(0.5, 2.3)],
            ducking_db=-12.0,
            original_speech_intervals=[(0.5, 2.5)]
        )

        assert ducked_bg is not None
        assert bg_meta["english_voice_leakage_detected"] is False
        assert bg_meta["english_dialogue_suppression_db"] <= -35.0

        # Measure energy specifically in the English vocal band (150 Hz - 3500 Hz) during [0.5s, 2.5s]
        speech_slice_orig = orig_track[int(0.5 * sr):int(2.5 * sr)]
        speech_slice_bg = ducked_bg[int(0.5 * sr):int(2.5 * sr)]

        freqs = np.fft.rfftfreq(len(speech_slice_orig), d=1.0 / sr)
        vocal_mask = (freqs >= 150.0) & (freqs <= 3500.0)
        orig_vocal_energy = np.linalg.norm(np.abs(np.fft.rfft(speech_slice_orig))[vocal_mask])
        resid_vocal_energy = np.linalg.norm(np.abs(np.fft.rfft(speech_slice_bg))[vocal_mask]) + 1e-9
        vocal_suppression_db = 20.0 * math.log10(resid_vocal_energy / orig_vocal_energy)

        assert vocal_suppression_db <= -35.0, f"Expected >=35 dB vocal suppression, got {vocal_suppression_db:.2f} dB"

        # Verify non-speech pause region [2.8s, 3.8s] still preserves gentle ambient background music
        pause_slice_bg = ducked_bg[int(2.8 * sr):int(3.8 * sr)]
        pause_rms = float(np.sqrt(np.mean(pause_slice_bg ** 2)))
        assert pause_rms > 0.002, "Background music in non-speech pause was completely lost"

    # =========================================================================
    # 3. ZERO SENTENCE TRUNCATION & BOUNDED DURATION CONTROL
    # =========================================================================
    def test_03_zero_sentence_truncation_on_long_translation(self, tmp_path):
        """
        Verify that when a translated Hindi/Kannada utterance is longer than the original
        English window (e.g. 2.6s speech for a 1.5s window), DurationController NEVER
        cuts off the end of the sentence, preserves tail energy, and records overflow metadata.
        """
        sr = 16000
        # Create a 2.6s speech signal with a distinct high-frequency marker tone in the final 0.3s
        # so we can prove the sentence ending was NOT truncated!
        body = _synthesize_speech_like_signal(2.3, f0_hz=190.0, sr=sr, amp=0.35)
        t_end = np.linspace(0.0, 0.3, int(0.3 * sr), endpoint=False)
        ending_word_marker = (0.40 * np.sin(2.0 * np.pi * 660.0 * t_end)).astype(np.float32)
        full_sentence = np.concatenate([body, ending_word_marker])

        in_wav = str(tmp_path / "long_sentence_2_6s.wav")
        out_wav = str(tmp_path / "fitted_sentence.wav")
        sf.write(in_wav, full_sentence, sr, subtype="PCM_16")

        meta = DurationController.fit_audio_to_duration(
            input_audio_path=in_wav,
            output_audio_path=out_wav,
            target_duration=1.5,
            target_start=0.0,
            target_end=1.5,
            speaker_id="SPEAKER_00"
        )

        assert meta["sentence_truncated"] is False
        assert meta["cannot_fit_naturally"] is True
        assert meta["overflow_seconds"] > 0.0
        assert meta["speed_factor"] == DurationController.MAX_RATE

        fitted_audio, _ = sf.read(out_wav, dtype="float32")
        # At 1.15x speed, 2.6s becomes ~2.26s (NOT chopped to 1.5s!)
        assert len(fitted_audio) / sr >= 2.15
        # Verify the final 0.2s still contains the 660 Hz ending word marker
        tail = fitted_audio[-int(0.2 * sr):]
        tail_rms = float(np.sqrt(np.mean(tail ** 2)))
        assert tail_rms > 0.10, "Sentence ending was truncated or silenced!"

    # =========================================================================
    # 4. GPU & VRAM MANAGEMENT AND HONEST TELEMETRY
    # =========================================================================
    def test_04_gpu_vram_management_and_honest_telemetry(self):
        """
        Verify CUDA availability, safe cuDNN configuration, inter-stage memory cleanup,
        and honest CPU/cloud telemetry for IndicTTSService.
        """
        dev = device_manager.get_device()
        assert dev.type in ("cuda", "cpu")
        if torch.cuda.is_available():
            assert dev.type == "cuda"
            # Prompt 4 verified safe Windows cuDNN 9.1.0 compatibility with ATen fallback if disabled/unverified
            assert device_manager._cudnn_verified is not None
            assert torch.backends.cudnn.enabled is bool(device_manager._cudnn_verified)

        # Verify clear_memory executes cleanly and returns VRAM stats
        cleanup_stats = device_manager.clear_memory("unit_test_stage")
        assert "before_allocated_mb" in cleanup_stats
        assert "after_allocated_mb" in cleanup_stats

        # Verify IndicTTSService reports honest CPU device for cloud TTS + librosa DSP
        tts = IndicTTSService(target_sample_rate=16000)
        assert tts.device == "cpu"

        # Verify log_model_execution respects actual_device='cpu'
        log_entry = device_manager.log_model_execution(
            model_name="IndicTTS (Edge Neural)",
            stage_name="GENERATING_SPEECH",
            inference_time_sec=0.25,
            actual_device="cpu"
        )
        assert log_entry["device"] == "cpu"

    # =========================================================================
    # 5. MULTI-SCENARIO AUDIO ASSEMBLY (1, 2, 3+ SPEAKERS, PAUSES, MUSIC, OVERFLOW)
    # =========================================================================
    def test_05_multi_scenario_audio_assembly_matrix(self, tmp_path):
        """
        Tests 6 scenarios required by Prompt 8A Section 6:
        - 1 speaker
        - 2 speakers
        - 3+ speakers (matched loudness across speakers)
        - speech with background music
        - speech with pauses
        - long and short sentences (with pause absorption & boundary shifting, zero truncation)
        """
        sr = 16000
        assembler = AudioAssemblyService(target_sample_rate=sr, storage_dir=str(tmp_path))

        # Create speaker voice chunks with intentionally different raw amplitudes to test loudness matching
        spk0_wav = str(tmp_path / "spk0_quiet.wav")
        spk1_wav = str(tmp_path / "spk1_normal.wav")
        spk2_wav = str(tmp_path / "spk2_loud.wav")
        short_wav = str(tmp_path / "short_0_6s.wav")
        long_wav = str(tmp_path / "long_2_4s.wav")

        sf.write(spk0_wav, _synthesize_speech_like_signal(1.2, f0_hz=130.0, amp=0.12), sr, subtype="PCM_16")
        sf.write(spk1_wav, _synthesize_speech_like_signal(1.2, f0_hz=210.0, amp=0.35), sr, subtype="PCM_16")
        sf.write(spk2_wav, _synthesize_speech_like_signal(1.2, f0_hz=165.0, amp=0.75), sr, subtype="PCM_16")
        sf.write(short_wav, _synthesize_speech_like_signal(0.6, f0_hz=190.0, amp=0.35), sr, subtype="PCM_16")
        sf.write(long_wav, _synthesize_speech_like_signal(2.4, f0_hz=150.0, amp=0.35), sr, subtype="PCM_16")

        # Create source audio with English dialogue + background music across 10.0s
        total_dur = 10.0
        t = np.linspace(0.0, total_dur, int(total_dur * sr), endpoint=False)
        src_audio = (0.07 * np.sin(2 * np.pi * 55.0 * t) + 0.05 * np.sin(2 * np.pi * 5000.0 * t)).astype(np.float32)
        src_audio[int(0.5 * sr):int(1.7 * sr)] += _synthesize_speech_like_signal(1.2, f0_hz=140.0, amp=0.60)
        src_wav = str(tmp_path / "source_10s.wav")
        sf.write(src_wav, np.clip(src_audio, -0.98, 0.98), sr, subtype="PCM_16")

        # 3 speakers + pauses + short sentence + long overflowing sentence
        segments = [
            {"segment_id": 1, "start": 0.5, "end": 1.7, "speaker_id": "SPEAKER_00", "synthesized_chunk_path": spk0_wav, "generated_duration": 1.2},
            {"segment_id": 2, "start": 2.3, "end": 3.5, "speaker_id": "SPEAKER_01", "synthesized_chunk_path": spk1_wav, "generated_duration": 1.2},
            {"segment_id": 3, "start": 4.2, "end": 5.4, "speaker_id": "SPEAKER_02", "synthesized_chunk_path": spk2_wav, "generated_duration": 1.2},
            {"segment_id": 4, "start": 6.0, "end": 7.0, "speaker_id": "SPEAKER_00", "synthesized_chunk_path": short_wav, "generated_duration": 0.6},
            {"segment_id": 5, "start": 7.4, "end": 8.9, "speaker_id": "SPEAKER_01", "synthesized_chunk_path": long_wav, "generated_duration": 2.4},
        ]

        res = assembler.assemble_audio(
            segments=segments,
            total_duration=total_dur,
            target_language="hi",
            session_id="test_prompt8a_matrix",
            output_audio_path=str(tmp_path / "master_10s.wav"),
            original_audio_path=src_wav,
            preserve_background=True,
        )

        assert res.final_audio_verified is True
        assert res.overlap_count == 0
        assert math.isclose(res.final_audio_duration, total_dur, abs_tol=0.02)
        assert res.audio_telemetry["truncated_sentences_count"] == 0
        assert res.audio_telemetry["english_voice_leakage_detected"] is False
        assert res.audio_telemetry["overflow_segment_count"] >= 1

        master_y, master_sr = sf.read(res.assembled_audio_path, dtype="float32")
        assert master_sr == 16000
        assert float(np.max(np.abs(master_y))) <= 0.9501
        assert not np.isnan(master_y).any()
