"""
PROMPT 4 – GPU Optimization, cuDNN Safety & Pipeline Speed Improvement Test Suite.

Covers:
1. DeviceManager cuDNN self-test probe, DLL path setup, DISABLE_CUDNN fallback, telemetry
2. ASRService model cache reuse, beam_size=5 accuracy preservation, word-boundary splitting
3. TranslatorService length-sorted batching ordering & live Hindi/Kannada translation
4. LipSyncService cuDNN inference, adaptive VRAM batching, cached offload/restore, single-pass mux
5. TTSService concurrent cloud synthesis ordering & honest cloud/CPU telemetry
"""

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

from services.asr_service import ASRService
from services.device_manager import DeviceManager
from services.indic_tts_service import IndicTTSService
from services.lipsync_service import LipSyncService, Wav2Lip
from services.translator_service import TranslatorService
from services.tts.duration_controller import DurationController
from services.tts_service import TTSService
from utils.ffmpeg_utils import verify_media_decodable


def _create_test_mp4(path: Path, frames_count: int = 12, fps: float = 12.0, size=(160, 120)):
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    frame = np.full((h, w, 3), 128, dtype=np.uint8)
    for _ in range(frames_count):
        writer.write(frame.copy())
    writer.release()


def test_01_cudnn_safe_configuration_and_telemetry(monkeypatch):
    """cuDNN self-test enables cuDNN cleanly on CUDA 12.4 and respects DISABLE_CUDNN fallback."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")

    try:
        DeviceManager.reset_cache()
        dev = DeviceManager.get_device()
        assert dev.type == "cuda"
        assert torch.backends.cudnn.enabled is True
        tel = DeviceManager.get_telemetry_snapshot()
        assert tel["cudnn_enabled"] is True
        assert tel["memory"]["cudnn_version"] == torch.backends.cudnn.version()

        # Verify explicit DISABLE_CUDNN=true disables cleanly
        monkeypatch.setenv("DISABLE_CUDNN", "true")
        DeviceManager.reset_cache()
        DeviceManager.get_device()
        assert torch.backends.cudnn.enabled is False
    finally:
        monkeypatch.delenv("DISABLE_CUDNN", raising=False)
        DeviceManager.reset_cache()
        DeviceManager.get_device()


def test_02_asr_caching_batched_splitting_and_beam5():
    """Faster-Whisper preserves beam_size=5, caches model instances, and splits long segments cleanly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")

    ASRService._MODEL_CACHE.clear()
    asr1 = ASRService(model_size="base", device="cuda")
    asr2 = ASRService(model_size="base", device="cuda")
    assert asr1.beam_size == 5
    assert asr1.compute_type == "float16"

    m1 = asr1._get_model()
    m2 = asr2._get_model()
    assert m1 is m2

    # Force unload evicts from cache
    asr1.unload_model(force=True)
    assert len(ASRService._MODEL_CACHE) == 0

    # Verify _split_long_segment_by_words preserves order and timestamps across >8s segment
    fake_words = [
        SimpleNamespace(word="First", start=0.0, end=0.4, probability=0.9),
        SimpleNamespace(word="sentence", start=0.4, end=1.0, probability=0.9),
        SimpleNamespace(word="here.", start=1.0, end=2.5, probability=0.9),
        SimpleNamespace(word="Second", start=3.1, end=3.6, probability=0.9),
        SimpleNamespace(word="longer", start=3.6, end=5.5, probability=0.9),
        SimpleNamespace(word="clause", start=5.5, end=7.5, probability=0.9),
        SimpleNamespace(word="ends", start=7.5, end=9.5, probability=0.9),
        SimpleNamespace(word="now.", start=9.5, end=11.0, probability=0.9),
    ]
    fake_seg = SimpleNamespace(start=0.0, end=11.0, text="First sentence here. Second longer clause ends now.", words=fake_words)
    parts = ASRService._split_long_segment_by_words(fake_seg, max_segment_sec=8.0, min_pause_sec=0.35)
    assert len(parts) == 2
    assert parts[0][0] == 0.0 and parts[0][1] == 2.5
    assert parts[1][0] == 3.1 and parts[1][1] == 11.0
    assert "First sentence here." in parts[0][2]
    assert "Second longer clause ends now." in parts[1][2]


def test_03_translator_length_sorted_batching_and_indic_fidelity():
    """NLLB-200 preserves exact segment order across length-sorted deduplicated batches for Hindi & Kannada."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")

    tr = TranslatorService(device="cuda", batch_size=2)
    segments = [
        {"segment_id": 1, "start": 0.0, "end": 1.5, "text": "Hello."},
        {"segment_id": 2, "start": 1.5, "end": 5.5, "text": "One big mistake people make is giving a boring introduction."},
        {"segment_id": 3, "start": 5.5, "end": 7.0, "text": "Hello."},
    ]

    hi_out = tr.translate_segments(segments, target_lang="hi")
    assert len(hi_out) == 3
    assert hi_out[0]["segment_id"] == 1 and hi_out[2]["segment_id"] == 3
    assert hi_out[0]["translation"] == hi_out[2]["translation"]
    assert hi_out[0]["translation"] != hi_out[1]["translation"]
    assert any("\u0900" <= ch <= "\u097f" for ch in hi_out[1]["translation"])

    kn_out = tr.translate_segments(segments[:2], target_lang="kn")
    assert len(kn_out) == 2
    assert any("\u0c80" <= ch <= "\u0cff" for ch in kn_out[1]["translation"])
    tr.offload_to_cpu()


def test_04_lipsync_cudnn_caching_adaptive_batch_and_single_pass(tmp_path):
    """LipSyncService runs with cuDNN enabled, caches weights across CPU offload, and writes single-pass MP4."""
    ckpt = Path("models/checkpoints/Wav2Lip-SD-GAN.pt")
    if not ckpt.exists() or not torch.cuda.is_available():
        pytest.skip("Wav2Lip checkpoint or CUDA unavailable")

    LipSyncService._MODEL_CACHE.clear()
    svc = LipSyncService(checkpoint_path=str(ckpt), device="cuda", batch_size=48, allow_fallback=False)
    bs_cap = svc._resolve_adaptive_batch_size(48)
    assert 8 <= bs_cap <= 48

    m1 = svc.load_model()
    assert torch.backends.cudnn.enabled is True
    svc.unload_model()

    # Second load restores quickly from _MODEL_CACHE onto CUDA
    svc2 = LipSyncService(checkpoint_path=str(ckpt), device="cuda", batch_size=32, allow_fallback=False)
    m2 = svc2.load_model()
    assert m1 is m2
    assert next(m2.parameters()).device.type == "cuda"

    vid_path = tmp_path / "mini.mp4"
    aud_path = tmp_path / "mini.wav"
    out_path = tmp_path / "mini_out.mp4"
    _create_test_mp4(vid_path, frames_count=12, fps=12.0, size=(160, 120))
    sf.write(str(aud_path), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    # Even without faces, single-pass FFmpegRawVideoWriter must produce a valid decodable MP4
    res = svc2.generate_lipsync(str(vid_path), str(aud_path), str(out_path))
    assert out_path.exists() and out_path.stat().st_size > 1024
    dec_ok, dec_err = verify_media_decodable(out_path)
    assert dec_ok, dec_err
    assert res.sync_type == "lip_synchronized"
    svc2.unload_model()


def test_05_tts_parallel_ordering_and_honest_cloud_telemetry(tmp_path):
    """TTSService executes cloud segments concurrently preserving exact index order and honest cloud telemetry."""
    provider = IndicTTSService(target_sample_rate=16000)

    def fake_synth(text, target_language, output_path, **kwargs):
        time.sleep(0.05)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, np.full(8000, 0.05, dtype=np.float32), 16000, subtype="PCM_16")
        return {
            "success": True,
            "status": "completed",
            "duration": 0.5,
            "audio_format": "wav",
            "sample_rate": 16000,
            "channels": 1,
            "inference_device": "cpu",
            "actual_inference_device": "cpu",
            "device": "cloud",
            "gpu_accelerated": False,
        }

    segs = [
        {"segment_id": i, "start": float(i - 1), "end": float(i), "translation": f"वाक्य {i}", "speaker_id": f"SPEAKER_0{i % 2}"}
        for i in range(1, 5)
    ]

    with patch.object(provider, "synthesize_speech", side_effect=fake_synth):
        tts = TTSService(provider=provider)
        batch = tts.synthesize_segments(segs, target_lang="hi", session_id="prompt4_tts_test")

    assert [s.segment_id for s in batch.segments] == [1, 2, 3, 4]
    assert all(s.status == "completed" and Path(s.internal_path).exists() for s in batch.segments)
    tts.storage.cleanup_session("prompt4_tts_test")

    # Also verify telemetry method reports cloud / cpu (never cuda)
    assert provider.device == "cpu"


def test_06_duration_controller_short_segment_guard(tmp_path):
    """DurationController safely time-scales ultra-short (<0.15s) clips without librosa ParameterError."""
    in_wav = tmp_path / "short.wav"
    out_wav = tmp_path / "short_out.wav"
    # 400 samples @ 16kHz = 0.025s (<512 samples and fewer than default STFT frames)
    samples = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(400) / 16000.0).astype(np.float32)
    sf.write(in_wav, samples, 16000, subtype="PCM_16")

    res = DurationController.fit_audio_to_duration(
        input_audio_path=str(in_wav),
        output_audio_path=str(out_wav),
        target_duration=0.05,
        target_start=0.0,
        target_end=0.05,
        speaker_id="SPEAKER_00",
    )
    assert out_wav.exists() and out_wav.stat().st_size > 44
    assert res["generated_duration"] > 0.0
    assert res["status"] == "PASS"

    # Also test ~1000 samples (0.0625s) which triggers rate > 1.15 and short STFT frames
    in_wav2 = tmp_path / "short2.wav"
    out_wav2 = tmp_path / "short2_out.wav"
    samples2 = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(1000) / 16000.0).astype(np.float32)
    sf.write(in_wav2, samples2, 16000, subtype="PCM_16")

    res2 = DurationController.fit_audio_to_duration(
        input_audio_path=str(in_wav2),
        output_audio_path=str(out_wav2),
        target_duration=0.05,
        target_start=0.0,
        target_end=0.05,
        speaker_id="SPEAKER_00",
    )
    assert out_wav2.exists() and out_wav2.stat().st_size > 44
    assert res2["generated_duration"] > 0.0
    assert res2["status"] == "PASS"
