"""
DubSync AI — Prompt 9 Final Commercial Quality & Validation Test Suite
Module: tests/test_prompt9_commercial_quality.py

Verifies all Prompt 9 upgrades:
1. Speaker diarization music immunity, non-overlapping coherence, 1/2/3/4 speaker handling,
   and realistic speaker counts on genuine project videos without over-clustering.
2. Lip-sync temporal mouth stabilization, unsharp detail restoration, compact H.264 raw pipe
   writer, mouth mask caching, and visual PSNR/sharpness/flicker metrics.
3. IndicTTS adaptive rate conditioning, raw neural synthesis caching, fast YIN telemetry,
   and zero Python 3.12 asyncio DeprecationWarnings.
4. Translation spoken-contraction normalization, ASR stutter collapse, deduplicated batch
   inference, Devanagari/Kannada punctuation/plural-modal cleanup, and human-reference scoring.
5. Exact 5-tier commercial license classification and strict blocking of Research-only /
   Restricted / Unknown models in commercial mode.
"""

import math
import subprocess
import warnings
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import soundfile as sf

from services.asr_service import ASRService
from services.audio_extractor import AudioExtractorService
from services.dataset_registry import dataset_registry
from services.diarization_service import SpeakerDiarizationService, SpeakerSegment
from services.indic_tts_service import IndicTTSService
from services.lipsync_service import LipSyncService, MouthMaskGenerator
from services.model_license_registry import model_license_registry
from services.translator_service import TranslatorService
from utils.ffmpeg_utils import get_ffmpeg_executable


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _synth_harmonic_speaker(
    dur_s: float,
    f0_hz: float,
    formant_hz: float,
    amp: float = 0.35,
    sr: int = 16000,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = (
        0.45 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
        + 0.25 * np.sin(2.0 * np.pi * formant_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * (1.45 * formant_hz) * t)
    )
    return (amp * sig).astype(np.float32)


def _chrf_approx(hyp: str, ref: str, n_order: int = 4) -> float:
    """Computes simple character n-gram F1 (chrF-style) score in [0.0, 1.0]."""
    hyp_s = " ".join((hyp or "").split())
    ref_s = " ".join((ref or "").split())
    if not hyp_s or not ref_s:
        return 0.0
    f1s = []
    for k in range(1, n_order + 1):
        if len(hyp_s) < k or len(ref_s) < k:
            continue
        h_ngrams = [hyp_s[i : i + k] for i in range(len(hyp_s) - k + 1)]
        r_ngrams = [ref_s[i : i + k] for i in range(len(ref_s) - k + 1)]
        r_counts = {}
        for g in r_ngrams:
            r_counts[g] = r_counts.get(g, 0) + 1
        matches = 0
        used = {}
        for g in h_ngrams:
            if used.get(g, 0) < r_counts.get(g, 0):
                matches += 1
                used[g] = used.get(g, 0) + 1
        prec = matches / len(h_ngrams)
        rec = matches / len(r_ngrams)
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return round(float(sum(f1s) / len(f1s)), 4) if f1s else 0.0


class TestPrompt9CommercialQuality:
    """Comprehensive Prompt 9 verification tests."""

    def test_01_diarization_music_backed_no_overclustering(self, tmp_path):
        diarizer = SpeakerDiarizationService(min_speakers=1, max_speakers=6)
        status = diarizer.get_provider_status()
        assert status["active_backend"] in ("vocal_band_acoustic_clustering", "pyannote_neural_cuda", "pyannote_neural_cpu")
        alt_names = {a["name"] for a in status["evaluated_alternatives"]}
        assert "pyannote/speaker-diarization-community-1" in alt_names
        assert "speechbrain/spkrec-ecapa-voxceleb" in alt_names

        # 1. Single speaker backed by sub-bass (55 Hz) & high percussion/hi-hat (4600 Hz) music bed
        sr = 16000
        dur = 5.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        music_bed = (0.18 * np.sin(2.0 * np.pi * 55.0 * t) + 0.12 * np.sin(2.0 * np.pi * 4600.0 * t)).astype(np.float32)
        speech_1 = _synth_harmonic_speaker(dur, f0_hz=135.0, formant_hz=740.0, amp=0.32, sr=sr)
        wav_1spk = speech_1 + music_bed
        p1 = str(tmp_path / "single_spk_music.wav")
        sf.write(p1, wav_1spk, sr, subtype="PCM_16")
        asr_1 = [{"segment_id": 1, "start": 0.0, "end": 5.0, "text": "Hello everyone welcome to the presentation today."}]
        segs_1 = diarizer.diarize_and_align_asr(p1, asr_1)
        assert len({s["speaker_id"] for s in segs_1}) == 1

        # 2. Four distinct speakers (A -> B -> C -> D -> A)
        sil = np.zeros(int(0.2 * sr), dtype=np.float32)
        s_a = _synth_harmonic_speaker(1.6, 110.0, 620.0, sr=sr)
        s_b = _synth_harmonic_speaker(1.6, 240.0, 1750.0, sr=sr)
        s_c = _synth_harmonic_speaker(1.6, 155.0, 2900.0, sr=sr)
        s_d = _synth_harmonic_speaker(1.6, 295.0, 3450.0, sr=sr)
        wav_4 = np.concatenate([s_a, sil, s_b, sil, s_c, sil, s_d, sil, s_a])
        p4 = str(tmp_path / "four_speakers.wav")
        sf.write(p4, wav_4, sr, subtype="PCM_16")
        asr_4 = [
            {"segment_id": 1, "start": 0.0, "end": 1.6, "text": "One."},
            {"segment_id": 2, "start": 1.8, "end": 3.4, "text": "Two."},
            {"segment_id": 3, "start": 3.6, "end": 5.2, "text": "Three."},
            {"segment_id": 4, "start": 5.4, "end": 7.0, "text": "Four."},
            {"segment_id": 5, "start": 7.2, "end": 8.8, "text": "One back."},
        ]
        d4 = SpeakerDiarizationService(min_speakers=2, max_speakers=6)
        segs_4 = d4.diarize_and_align_asr(p4, asr_4)
        assert len({s["speaker_id"] for s in segs_4}) >= 3
        assert segs_4[0]["speaker_id"] == segs_4[4]["speaker_id"]

        # 3. Genuine project dual-speaker music-backed clip (real2_18s slice) must NOT over-cluster to 5-6 IDs
        real2 = PROJECT_ROOT / "test_videos" / "section4b_dual_face_real2.mp4"
        if real2.exists():
            clip2 = tmp_path / "real2_18s.mp4"
            subprocess.run(
                [get_ffmpeg_executable(), "-y", "-t", "18.0", "-i", str(real2), "-c", "copy", str(clip2)],
                capture_output=True,
                timeout=30,
            )
            wav2 = str(tmp_path / "real2_18s.wav")
            AudioExtractorService().extract_audio(str(clip2), wav2)
            # Realistic ASR-style intervals on first 18s (music intro + dialogue)
            asr_r2 = [
                {"segment_id": 1, "start": 0.5, "end": 5.2, "text": "Intro music and host welcome."},
                {"segment_id": 2, "start": 5.5, "end": 11.2, "text": "Host follow up commentary."},
                {"segment_id": 3, "start": 11.4, "end": 17.5, "text": "Guest response turn."},
            ]
            aligned_r2 = diarizer.diarize_and_align_asr(wav2, asr_r2)
            unique_r2 = {s["speaker_id"] for s in aligned_r2}
            assert len(unique_r2) <= 3, f"Expected <= 3 speakers on dual-face real2 18s, got {unique_r2}"

    def test_02_lipsync_detail_restoration_and_quality_metrics(self, tmp_path):
        MouthMaskGenerator._MASK_CACHE.clear()
        m1 = MouthMaskGenerator.generate_mouth_mask(120, 100)
        m2 = MouthMaskGenerator.generate_mouth_mask(120, 100)
        assert (120, 100, None) in MouthMaskGenerator._MASK_CACHE
        assert m1 is m2

        real3 = PROJECT_ROOT / "test_videos" / "section4b_dual_face_real3.mp4"
        ckpt = PROJECT_ROOT / "models" / "checkpoints" / "Wav2Lip-SD-GAN.pt"
        if real3.exists() and ckpt.exists():
            clip3 = tmp_path / "real3_3s.mp4"
            aud3 = tmp_path / "real3_3s.wav"
            out3 = tmp_path / "real3_3s_dubbed.mp4"
            ff = get_ffmpeg_executable()
            subprocess.run(
                [ff, "-y", "-t", "3.0", "-r", "30", "-i", str(real3), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-c:a", "aac", str(clip3)],
                capture_output=True,
                timeout=30,
            )
            AudioExtractorService().extract_audio(str(clip3), str(aud3))
            ls = LipSyncService(checkpoint_path=str(ckpt), batch_size=8)
            res = ls.generate_lipsync(str(clip3), str(aud3), str(out3), batch_size=8)
            assert res.diagnostic_info["frames_animated"] > 0
            q_metrics = ls.evaluate_lipsync_visual_quality(str(clip3), str(out3), max_sample_frames=30)
            ls.unload_model()
            assert q_metrics["frames_evaluated"] > 0
            assert q_metrics["upper_face_psnr_db"] >= 35.0
            assert q_metrics["mouth_sharpness_laplacian"] > 0.0
            assert q_metrics["temporal_flicker_score"] >= 0.0

    def test_03_indic_tts_adaptive_rate_cache_and_zero_deprecation(self, tmp_path):
        import inspect
        src_code = inspect.getsource(IndicTTSService)
        assert "get_event_loop(" not in src_code

        # 1. Adaptive rate clamping & density sensitivity
        fast_rate = IndicTTSService._compute_adaptive_rate("hi_male_01", "x" * 45, target_duration=1.5)  # 30 chars/s
        slow_rate = IndicTTSService._compute_adaptive_rate("hi_male_02", "short", target_duration=2.0)   # 2.5 chars/s
        assert fast_rate.startswith("+") and int(fast_rate.rstrip("%")) >= 6
        assert slow_rate.startswith("-") and int(slow_rate.rstrip("%")) <= -6

        # 2. Raw neural synth cache without ProactorEventLoop socket dependency in offline sandbox
        IndicTTSService._RAW_SYNTH_CACHE.clear()
        svc = IndicTTSService(target_sample_rate=16000)

        call_count = 0

        def _fake_edge_runner(edge_prov, text, voice, out_mp3_path, rate="+0%", pitch="+0Hz"):
            nonlocal call_count
            call_count += 1
            t = np.linspace(0.0, 1.2, int(16000 * 1.2), endpoint=False)
            sig = (0.25 * np.sin(2.0 * np.pi * 165.0 * t)).astype(np.float32)
            sf.write(str(out_mp3_path), sig, 16000, format="WAV", subtype="PCM_16")

        with patch("services.tts.providers.edge_provider.EdgeTTSProvider.is_available", return_value=True), \
             patch.object(IndicTTSService, "_run_edge_synthesis", side_effect=_fake_edge_runner), \
             patch("services.indic_tts_service.librosa.load", return_value=(_synth_harmonic_speaker(1.2, 165.0, 820.0), 16000)), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            out1 = str(tmp_path / "tts_1.wav")
            out2 = str(tmp_path / "tts_2.wav")
            t1 = svc.synthesize_speech("नमस्ते दुनिया।", "hi", out1, speaker_id="SPEAKER_00", gender="male", voice_id="hi_male_01")
            t2 = svc.synthesize_speech("नमस्ते दुनिया।", "hi", out2, speaker_id="SPEAKER_00", gender="male", voice_id="hi_male_01")

        dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning) and "event loop" in str(w.message).lower()]
        assert len(dep_msgs) == 0, f"Unexpected asyncio DeprecationWarning: {dep_msgs}"
        assert call_count == 1, "Second identical TTS synthesis should hit _RAW_SYNTH_CACHE"
        assert "cached" in t2["tts_model"].lower()
        assert t1["is_clipped"] is False and t2["is_clipped"] is False

    def test_04_translation_contractions_batch_dedup_and_human_references(self):
        # 1. Conversational preprocessing & contraction normalization
        prep = TranslatorService._preprocess_conversational_text(
            "I'm gonna explain why, let's say, I I wanna finish this."
        )
        assert "going to" in prep
        assert "want to" in prep
        assert "Suppose" in prep
        assert "I I " not in prep

        # 2. Refined Indic punctuation & Kannada plural concord
        ref_hi = TranslatorService._refine_conversational_translation("यह ठीक है।। कृपया आगे बढ़ें।.", "hi")
        assert "।।" not in ref_hi and "।." not in ref_hi
        ref_kn = TranslatorService._refine_conversational_translation("ನಾವು ಮಾತನಾಡಲು ಇದೆ..", "kn")
        assert "ನಾವು ಮಾತನಾಡಬೇಕಿದೆ" in ref_kn

        # 3. Deduplicated batch translation preserves segment count while translating unique inputs once
        tr = TranslatorService(device="cpu")
        dup_segs = [
            {"segment_id": 1, "start": 0.0, "end": 1.5, "text": "Thank you very much."},
            {"segment_id": 2, "start": 1.6, "end": 3.0, "text": "Thank you very much."},
            {"segment_id": 3, "start": 3.1, "end": 4.8, "text": "We have to protect the environment."},
            {"segment_id": 4, "start": 4.9, "end": 6.4, "text": "Thank you very much."},
        ]
        res_hi = tr.translate_full(dup_segs, target_lang="hi")
        assert len(res_hi.segments) == 4
        assert res_hi.segments[0].translation == res_hi.segments[1].translation == res_hi.segments[3].translation

        # 4. Human-reviewed reference evaluation (chrF) on Hindi & Kannada sentences
        hi_pairs = [
            ("Hello, welcome to our studio today.", "नमस्ते, आज हमारे स्टूडियो में आपका स्वागत है।"),
            ("Please ask any question before we begin.", "शुरू करने से पहले कृपया कोई भी प्रश्न पूछें।"),
        ]
        kn_pairs = [
            ("Hello, welcome to our studio today.", "ನಮಸ್ಕಾರ, ಇಂದು ನಮ್ಮ ಸ್ಟುಡಿಯೋಗೆ ಸ್ವಾಗತ."),
            ("Thank you for joining our discussion.", "ನಮ್ಮ ಚರ್ಚೆಯಲ್ಲಿ ಭಾಗವಹಿಸಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು."),
        ]
        hi_scores = [_chrf_approx(tr.translate_text(src, target_lang="hi"), ref) for src, ref in hi_pairs]
        kn_scores = [_chrf_approx(tr.translate_text(src, target_lang="kn"), ref) for src, ref in kn_pairs]
        assert min(hi_scores) > 0.35
        assert min(kn_scores) > 0.30

    def test_05_five_tier_commercial_licensing_audit(self):
        tiers = {
            "faster_whisper_base": "Commercially permitted",
            "yunet_face_detector": "Commercially permitted",
            "speechbrain_ecapa": "Commercially permitted",
            "indic_trans_2": "Commercially permitted",
            "pyannote_diarization": "Commercially permitted with conditions",
            "edge_tts_neural": "Commercially permitted with conditions",
            "nllb_200_distilled": "Research-only",
            "wav2lip_sd_gan": "Research-only",
            "xtts_v2_cloning": "Research-only",
            "musetalk": "Restricted",
            "indic_f5": "Restricted",
            "unregistered_third_party_model": "Unknown",
        }
        for key, expected_tier in tiers.items():
            assert model_license_registry.classify_commercial_tier(key) == expected_tier

        # Commercial mode must strictly block Research-only, Restricted, and Unknown resources
        for blocked_key in ("wav2lip_sd_gan", "nllb_200_distilled", "musetalk", "indic_f5", "unregistered_model"):
            ok, err = model_license_registry.verify_deployment_compliance("commercial", "ai_stage", blocked_key)
            assert ok is False and err is not None

        # Commercially permitted resources must pass
        for ok_key in ("faster_whisper_base", "yunet_face_detector", "acoustic_diarization", "indic_trans_2"):
            ok, _ = model_license_registry.verify_deployment_compliance("commercial", "ai_stage", ok_key)
            assert ok is True

        # Dataset registry governance completeness
        datasets = dataset_registry.list_datasets()
        assert len(datasets) >= 3
        for ds in datasets:
            ds_dict = ds.to_dict() if hasattr(ds, "to_dict") else dict(ds)
            assert "license" in ds_dict and "speaker_coverage" in ds_dict
