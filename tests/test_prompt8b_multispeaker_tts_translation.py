"""
DubSync AI — Prompt 8B Verification Test Suite
Module: tests/test_prompt8b_multispeaker_tts_translation.py

Validates all Prompt 8B objectives:
1. Accurate, volume-invariant multi-speaker diarization, interruption splitting, uncertainty flagging,
   and cross-scene camera-cut speaker re-identification.
2. Distinct, persistent speaker-to-voice mapping across 1, 2, 3, and 4+ speakers in Hindi and Kannada,
   plus safe user voice override.
3. Honest TTS provider telemetry (`real_provider`, `actual_inference_device`, `is_fallback`, `voice_generation_mode`)
   and consent-based voice cloning protection & reference-quality fallback.
4. Translation defect fixes: pure English NMT input with post-translation glossary enforcement,
   generalized morphosyntactic refinement, and `>>kan<<` token in CommercialTranslationProvider.
5. Dataset & model licensing registry completeness.
"""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from services.diarization_service import SpeakerDiarizationService, SpeakerSegment
from services.speaker_classifier import SpeakerClassifierService
from services.tts.voice_registry import VoiceRegistry, voice_registry
from services.voice_cloning.speaker_voice_registry import SpeakerVoiceRegistry
from services.voice_cloning.voice_profile_service import VoiceProfileService, VoiceConsentRequiredError
from services.indic_tts_service import IndicTTSService
from services.tts.providers.edge_provider import EdgeTTSProvider
from services.tts.xtts_service import XTTSService
from services.custom_dictionary_service import CustomDictionaryService
from services.translator_service import TranslatorService
from services.providers.translation.commercial_provider import CommercialTranslationProvider
from services.dataset_registry import dataset_registry
from services.model_license_registry import model_license_registry


def _synth_voice_envelope(dur_s: float, f0_hz: float, formant_hz: float, amp: float = 0.35, sr: int = 16000) -> np.ndarray:
    """Generates a steady harmonic + formant envelope simulating a distinct speaker's vocal tract."""
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = (
        0.45 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (f0_hz * 2.0) * t)
        + 0.25 * np.sin(2.0 * np.pi * formant_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * (formant_hz * 1.45) * t)
    )
    return (amp * sig).astype(np.float32)


class TestPrompt8BDiarization:
    """Prompt 8B Section 3: Accurate speaker diarization & uncertainty handling."""

    def test_01_single_speaker_with_volume_variation_not_split(self, tmp_path):
        """A single speaker whose volume jumps from quiet to loud must stay 1 speaker."""
        sr = 16000
        loud = _synth_voice_envelope(1.8, f0_hz=135.0, formant_hz=720.0, amp=0.65, sr=sr)
        silence = np.zeros(int(0.3 * sr), dtype=np.float32)
        quiet = _synth_voice_envelope(1.8, f0_hz=135.0, formant_hz=720.0, amp=0.12, sr=sr)
        wav = np.concatenate([loud, silence, quiet])
        p = str(tmp_path / "single_spk_vol_shift.wav")
        sf.write(p, wav, sr, subtype="PCM_16")

        diarizer = SpeakerDiarizationService(min_speakers=1, max_speakers=4)
        segs = diarizer.diarize(p)
        unique_spks = {s.speaker_id for s in segs}
        assert len(unique_spks) == 1
        assert "SPEAKER_00" in unique_spks

    def test_02_three_speakers_detected_consistently(self, tmp_path):
        """Three acoustically distinct speakers with alternating & returning turns are separated cleanly."""
        sr = 16000
        silence = np.zeros(int(0.25 * sr), dtype=np.float32)
        spk_a = _synth_voice_envelope(1.8, f0_hz=115.0, formant_hz=680.0, amp=0.40, sr=sr)
        spk_b = _synth_voice_envelope(1.8, f0_hz=230.0, formant_hz=1650.0, amp=0.40, sr=sr)
        spk_c = _synth_voice_envelope(1.8, f0_hz=165.0, formant_hz=3100.0, amp=0.40, sr=sr)

        # Sequence: A -> B -> C -> A
        full = np.concatenate([spk_a, silence, spk_b, silence, spk_c, silence, spk_a])
        p = str(tmp_path / "three_speakers.wav")
        sf.write(p, full, sr, subtype="PCM_16")

        asr_segs = [
            {"segment_id": 1, "start": 0.0, "end": 1.8, "text": "Speaker one speaking."},
            {"segment_id": 2, "start": 2.05, "end": 3.85, "text": "Speaker two replying."},
            {"segment_id": 3, "start": 4.1, "end": 5.9, "text": "Speaker three joining."},
            {"segment_id": 4, "start": 6.15, "end": 7.95, "text": "Speaker one returning."},
        ]

        diarizer = SpeakerDiarizationService(min_speakers=2, max_speakers=4)
        aligned = diarizer.diarize_and_align_asr(p, asr_segs)
        assert len(aligned) == 4
        unique_spks = {s["speaker_id"] for s in aligned}
        assert len(unique_spks) == 3, f"Expected 3 speakers, got {unique_spks}"
        # Return turn by speaker A keeps exact same speaker ID
        assert aligned[0]["speaker_id"] == aligned[3]["speaker_id"]

    def test_03_interruption_word_splitting_and_uncertainty_flags(self):
        """Short 2-word interruption inside an ASR segment splits cleanly and records confidence metadata."""
        diarizer = SpeakerDiarizationService()
        diar_turns = [
            SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=2.0, duration=2.0, confidence=0.92),
            SpeakerSegment(speaker_id="SPEAKER_01", start=2.0, end=3.2, duration=1.2, confidence=0.58, is_uncertain=True, uncertainty_reason="low_speaker_margin"),
        ]
        asr_mixed = [{
            "segment_id": 1,
            "start": 0.0,
            "end": 3.2,
            "text": "I agree completely Yes wait",
            "words": [
                {"word": "I", "start": 0.1, "end": 0.4},
                {"word": "agree", "start": 0.5, "end": 1.0},
                {"word": "completely", "start": 1.1, "end": 1.8},
                {"word": "Yes", "start": 2.1, "end": 2.5},
                {"word": "wait", "start": 2.6, "end": 3.0},
            ],
        }]
        aligned = diarizer.assign_speakers_to_asr_segments(asr_mixed, diar_turns)
        assert len(aligned) == 2
        assert aligned[0]["speaker_id"] == "SPEAKER_00"
        assert aligned[1]["speaker_id"] == "SPEAKER_01"
        assert aligned[1]["is_uncertain"] is True
        assert "speaker_confidence" in aligned[0]

    def test_04_camera_cut_reidentification(self, tmp_path):
        """Reconciles speaker IDs across distant scenes when a returning speaker matches an earlier embedding."""
        sr = 16000
        spk_a = _synth_voice_envelope(1.6, f0_hz=120.0, formant_hz=720.0, sr=sr)
        spk_b = _synth_voice_envelope(1.6, f0_hz=235.0, formant_hz=2100.0, sr=sr)
        wav = np.concatenate([spk_a, spk_b, spk_a])
        p = str(tmp_path / "camera_cut.wav")
        sf.write(p, wav, sr, subtype="PCM_16")

        segs = [
            {"segment_id": 1, "speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.6},
            {"segment_id": 2, "speaker_id": "SPEAKER_01", "start": 1.6, "end": 3.2},
            # Suppose post-cut window got temporarily split to SPEAKER_02
            {"segment_id": 3, "speaker_id": "SPEAKER_02", "start": 3.2, "end": 4.8},
        ]
        clf = SpeakerClassifierService(device="cpu")
        reconciled = clf.reconcile_speaker_turns_by_embedding(p, segs, similarity_threshold=0.80)
        assert reconciled[2]["speaker_id"] == "SPEAKER_00"


class TestPrompt8BVoicesAndCloning:
    """Prompt 8B Sections 4, 5, 6: Distinct voices, honest TTS telemetry & consent cloning."""

    def test_05_distinct_multi_speaker_voices_and_override(self):
        """Verify 6 distinct voices exist per language and 4+ speakers get unique non-colliding IDs."""
        assert len(voice_registry.get_voices_for_language("hi")) >= 6
        assert len(voice_registry.get_voices_for_language("kn")) >= 6

        for lang in ("hi", "kn"):
            reg = SpeakerVoiceRegistry()
            assigned = []
            specs = [
                ("SPEAKER_00", "male", 118.0),
                ("SPEAKER_01", "female", 220.0),
                ("SPEAKER_02", "male", 132.0),
                ("SPEAKER_03", "female", 205.0),
                ("SPEAKER_04", "male", 142.0),
            ]
            for idx, (sid, gen, f0) in enumerate(specs):
                rec = reg.register_or_update_speaker(
                    job_id=f"job_{lang}",
                    speaker_id=sid,
                    target_language=lang,
                    f0_mean=f0,
                    gender=gen,
                    speaker_index=idx,
                )
                assigned.append(rec.target_voice_id)

            assert len(set(assigned)) == 5, f"Voice collision detected in {lang}: {assigned}"

            # User voice override works cleanly without losing speaker identity
            ov_rec = reg.update_speaker_voice_override(f"job_{lang}", "SPEAKER_00", f"{lang}_male_03", target_language=lang)
            assert ov_rec.target_voice_id == f"{lang}_male_03"
            assert ov_rec.voice_profile["routing_basis"] == "user_override"

    def test_06_honest_tts_provider_and_xtts_language_telemetry(self, tmp_path):
        """Verify IndicTTSService & XTTSService report honest real_provider, device, and fallback status."""
        svc = IndicTTSService(target_sample_rate=16000)
        assert svc.device == "cpu"

        # Simulate EdgeTTS unavailable and gTTS succeeding locally by writing a clean test WAV
        out_wav = str(tmp_path / "fallback_gtts.wav")
        with patch.object(EdgeTTSProvider, "is_available", return_value=False):
            with patch("services.indic_tts_service.gTTS") as mock_gtts, \
                 patch("services.indic_tts_service.librosa.load", return_value=(_synth_voice_envelope(1.0, 150.0, 800.0), 16000)):
                def _fake_save(mp3_path):
                    sf.write(mp3_path, _synth_voice_envelope(1.0, 150.0, 800.0), 16000, format="WAV")
                mock_gtts.return_value.save.side_effect = _fake_save
                tel = svc.synthesize_speech(
                    text="नमस्ते",
                    target_language="hi",
                    output_path=out_wav,
                    speaker_id="SPEAKER_00",
                    voice_id="hi_male_02",
                )

        assert tel["real_provider"] == "gtts"
        assert tel["is_fallback"] is True
        assert tel["actual_inference_device"] == "cpu"
        assert tel["voice_generation_mode"] == "preset_voice_assignment"

        # XTTS must reject native Kannada and transparently report fallback
        xtts = XTTSService(target_sample_rate=16000)
        with patch.object(xtts.indic_fallback, "synthesize_speech", return_value={"status": "completed", "real_provider": "edge_tts"}) as fb_mock:
            x_res = xtts.synthesize_speech(text="ನಮಸ್ಕಾರ", target_language="kn", output_path=str(tmp_path / "xtts_kn.wav"))
            assert fb_mock.called
            assert x_res["is_fallback"] is True
            assert "xtts_v2_unsupported_language_kn" in x_res["fallback_reason"]

    def test_07_consent_gated_voice_cloning_and_quality_fallback(self, tmp_path):
        """Enforces consent, blocks unauthorized public-figure cloning, and falls back on short/noisy ref."""
        vp_svc = VoiceProfileService(profiles_dir=str(tmp_path))

        short_ref = str(tmp_path / "short_0_4s.wav")
        sf.write(short_ref, _synth_voice_envelope(0.4, 180.0, 900.0), 16000, subtype="PCM_16")

        long_ref = str(tmp_path / "clean_2_5s.wav")
        sf.write(long_ref, _synth_voice_envelope(2.5, 180.0, 900.0), 16000, subtype="PCM_16")

        # 1. Missing consent blocked
        with pytest.raises(VoiceConsentRequiredError):
            vp_svc.create_global_voice_profile(
                job_id="j_noconsent",
                speaker_id="SPEAKER_00",
                reference_audio_path=long_ref,
                consent_status="declined",
            )

        # 2. Public-figure actual cloning blocked
        with pytest.raises(VoiceConsentRequiredError):
            vp_svc.create_global_voice_profile(
                job_id="j_pubfig",
                speaker_id="SPEAKER_00",
                reference_audio_path=long_ref,
                consent_status="authorized",
                requested_mode="actual_voice_cloning",
                is_public_figure=True,
            )

        # 3. Short reference triggers safe downgrade from actual_voice_cloning -> preset_voice_assignment
        vp_short = vp_svc.create_global_voice_profile(
            job_id="j_shortref",
            speaker_id="SPEAKER_00",
            reference_audio_path=short_ref,
            consent_status="authorized",
            requested_mode="actual_voice_cloning",
        )
        assert vp_short.metadata["reference_quality_ok"] is False
        assert vp_short.metadata["voice_generation_mode"] == "preset_voice_assignment"

        # 4. Similarity comparison runs and distinguishes mode
        sim = vp_svc.evaluate_voice_similarity(long_ref, long_ref, mode="preset_voice_assignment")
        assert sim["is_true_voice_cloning"] is False
        assert sim["acoustic_cosine_similarity"] > 0.99


class TestPrompt8BTranslationAndRegistries:
    """Prompt 8B Sections 7 & 8: Translation fixes and dataset/model license governance."""

    def test_08_post_translation_glossary_preserves_pure_english_input(self):
        """Glossary terms are enforced on translated text without injecting Indic script into English input."""
        dict_svc = CustomDictionaryService()
        eng_src = "DubSync AI runs neural network inference on NVIDIA GPU."
        # Verify find_matching_entries identifies terms without mutating eng_src
        matches = dict_svc.find_matching_entries(eng_src, target_language="hi")
        matched_terms = {m["source_term"].lower() for m in matches}
        assert "dubsync ai" in matched_terms
        assert "neural network" in matched_terms
        assert "gpu" in matched_terms

        # Simulated NMT output that kept English acronyms & literal "तंत्रिका नेटवर्क"
        raw_nmt_hi = "DubSync AI NVIDIA GPU पर तंत्रिका नेटवर्क अनुमान चलाता है।"
        enforced_hi, applied = dict_svc.enforce_glossary_on_translation(eng_src, raw_nmt_hi, target_language="hi")
        assert "डबसिंक एआई" in enforced_hi
        assert "एनवीडिया" in enforced_hi
        assert "जीपीयू" in enforced_hi
        assert "न्यूरल नेटवर्क" in enforced_hi
        assert len(applied) >= 4

    def test_09_generalized_conversational_refinement_and_kannada_token(self):
        """Generalized morphosyntactic rules & CommercialTranslationProvider >>kan<< token work cleanly."""
        prep = TranslatorService._preprocess_conversational_text("Say, people end up paying more.")
        assert prep.startswith("Suppose")
        assert "eventually pay" in prep

        refined_hi = TranslatorService._refine_conversational_translation(
            "कि मैं प्रभावित करने के लिए है",
            target_lang="hi",
            source_english="that I have to impress",
        )
        assert "मुझे प्रभावित करना है" in refined_hi

        refined_kn = TranslatorService._refine_conversational_translation(
            "ನಾನು ಒಂದು ಪ್ರಶ್ನೆ ಹೊಂದಿದ್ದೇನೆ",
            target_lang="kn",
        )
        assert refined_kn == "ನನಗೆ ಒಂದು ಪ್ರಶ್ನೆ ಇದೆ"

        comm = CommercialTranslationProvider(device="cpu")
        kn_in = comm.prepare_source_input("Hello world GPU", target_lang="kn")
        assert kn_in.startswith(">>kan<< Hello world GPU")
        hi_in = comm.prepare_source_input("Hello world GPU", target_lang="hi")
        assert hi_in == "Hello world GPU"

    def test_10_dataset_and_model_license_registries_complete(self):
        """Verify datasets and models include licensing, Kannada support, speaker labels & VRAM specs."""
        kathbath = dataset_registry.get_dataset("kathbath")
        assert kathbath is not None
        assert kathbath.speaker_labels_available is True
        assert "speakers" in kathbath.speaker_coverage.lower()
        assert len(kathbath.attribution_requirements) > 5

        rasa = dataset_registry.get_dataset("ai4bharat_rasa_indicvoices_r")
        assert rasa is not None
        assert "kn" in rasa.languages

        xtts_entry = model_license_registry.get_model_entry("xtts_v2_cloning")
        assert xtts_entry is not None
        assert xtts_entry.hindi_support is True
        assert xtts_entry.kannada_support is False
        assert "CPML" in xtts_entry.weights_license

        indicf5_entry = model_license_registry.get_model_entry("indic_f5")
        assert indicf5_entry is not None
        assert indicf5_entry.kannada_support is True
        assert indicf5_entry.vram_estimate_mb > 0

