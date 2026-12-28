"""
DubSync AI - Section 15 Voice Routing & Speaker-to-Voice Test Suite
File: tests/test_section15_voice_routing.py

Validates exact provider voice ID selection, acoustic differentiation,
speaker persistence, user-selected voice overrides, and resilient fallback handling.
"""

import os
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from services.tts.providers.edge_provider import EdgeTTSProvider
from services.indic_tts_service import IndicTTSService
from services.voice_cloning.speaker_voice_registry import SpeakerVoiceRegistry
from services.speaker_classifier import SpeakerClassifierService, SpeakerProfile
from services.tts.voice_registry import VoiceRegistry, voice_registry


@pytest.fixture
def edge_provider():
    return EdgeTTSProvider(target_sample_rate=16000)


@pytest.fixture
def indic_tts_service():
    return IndicTTSService(target_sample_rate=16000)


@pytest.fixture
def clean_voice_registry():
    return SpeakerVoiceRegistry()


class TestSection15VoiceRouting:
    """Test suite verifying accurate voice routing and acoustic assignment."""

    def test_hindi_male_female_voice_routing(self, edge_provider):
        """Assert exact provider voice ID requested for Hindi male and female."""
        # Male routing by gender
        male_voice = edge_provider.resolve_voice("hi", gender="male")
        assert male_voice == "hi-IN-MadhurNeural", f"Expected hi-IN-MadhurNeural, got {male_voice}"

        # Female routing by gender
        female_voice = edge_provider.resolve_voice("hi", gender="female")
        assert female_voice == "hi-IN-SwaraNeural", f"Expected hi-IN-SwaraNeural, got {female_voice}"

        # Named ID routing
        assert edge_provider.resolve_voice("hi", voice_config={"voice_id": "hi_male_01"}) == "hi-IN-MadhurNeural"
        assert edge_provider.resolve_voice("hi", voice_config={"voice_id": "hi_female_01"}) == "hi-IN-SwaraNeural"

        # Direct neural shortname routing
        assert edge_provider.resolve_voice("hi", voice_config={"voice_id": "hi-IN-MadhurNeural"}) == "hi-IN-MadhurNeural"
        assert edge_provider.resolve_voice("hi", voice_config={"voice_id": "hi-IN-SwaraNeural"}) == "hi-IN-SwaraNeural"

    def test_kannada_male_female_voice_routing(self, edge_provider):
        """Assert exact provider voice ID requested for Kannada male and female."""
        # Male routing by gender
        male_voice = edge_provider.resolve_voice("kn", gender="male")
        assert male_voice == "kn-IN-GaganNeural", f"Expected kn-IN-GaganNeural, got {male_voice}"

        # Female routing by gender
        female_voice = edge_provider.resolve_voice("kn", gender="female")
        assert female_voice == "kn-IN-SapnaNeural", f"Expected kn-IN-SapnaNeural, got {female_voice}"

        # Named ID routing
        assert edge_provider.resolve_voice("kn", voice_config={"voice_id": "kn_male_01"}) == "kn-IN-GaganNeural"
        assert edge_provider.resolve_voice("kn", voice_config={"voice_id": "kn_female_01"}) == "kn-IN-SapnaNeural"

        # Direct neural shortname routing
        assert edge_provider.resolve_voice("kn", voice_config={"voice_id": "kn-IN-GaganNeural"}) == "kn-IN-GaganNeural"
        assert edge_provider.resolve_voice("kn", voice_config={"voice_id": "kn-IN-SapnaNeural"}) == "kn-IN-SapnaNeural"

    def test_two_speakers_different_target_voice_profiles(self, clean_voice_registry, edge_provider):
        """
        Verify that in a 2-speaker dialogue with one masculine (F0~110Hz) and
        one feminine (F0~210Hz) speaker, each speaker receives a distinct, appropriate voice profile.
        """
        job_id = "test_dual_speaker_job"

        # Register masculine speaker (SPEAKER_00)
        rec0 = clean_voice_registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_00",
            target_language="kn",
            f0_mean=115.0,
            spectral_centroid=1200.0,
            gender="male",
            speaker_index=0
        )
        assert rec0.voice_gender == "male"
        assert rec0.target_voice_id == "kn_male_01"

        # Register feminine speaker (SPEAKER_01)
        rec1 = clean_voice_registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_01",
            target_language="kn",
            f0_mean=215.0,
            spectral_centroid=2400.0,
            gender="female",
            speaker_index=1
        )
        assert rec1.voice_gender == "female"
        assert rec1.target_voice_id == "kn_female_01"

        # Verify that their assigned voices map to distinct neural provider voices
        prov_voice0 = edge_provider.resolve_voice("kn", voice_config={"voice_id": rec0.target_voice_id})
        prov_voice1 = edge_provider.resolve_voice("kn", voice_config={"voice_id": rec1.target_voice_id})

        assert prov_voice0 == "kn-IN-GaganNeural"
        assert prov_voice1 == "kn-IN-SapnaNeural"
        assert prov_voice0 != prov_voice1

    def test_persistent_voice_mapping_across_multiple_segments(self, clean_voice_registry):
        """Verify that a speaker's voice assignment remains strictly persistent across multiple segments."""
        job_id = "test_persistence_job"

        # Initial assignment
        rec_initial = clean_voice_registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_HOST",
            target_language="hi",
            f0_mean=120.0,
            gender="male",
            speaker_index=0
        )
        initial_voice = rec_initial.target_voice_id
        assert initial_voice == "hi_male_01"

        # Subsequent calls simulating later segments
        for seg_idx in range(1, 10):
            rec_later = clean_voice_registry.register_or_update_speaker(
                job_id=job_id,
                speaker_id="SPEAKER_HOST",
                target_language="hi",
                f0_mean=125.0 + seg_idx,  # Slight natural pitch variation
                gender="male",
                speaker_index=0
            )
            assert rec_later.target_voice_id == initial_voice, (
                f"Voice changed on segment {seg_idx}! Expected {initial_voice}, got {rec_later.target_voice_id}"
            )

    def test_user_voice_override(self, clean_voice_registry, edge_provider):
        """Verify that user-selected voice-style overrides take precedence over automatic classification."""
        job_id = "test_override_job"

        # Speaker with female acoustic F0 (210 Hz), but user explicitly forces male voice
        rec = clean_voice_registry.register_or_update_speaker(
            job_id=job_id,
            speaker_id="SPEAKER_00",
            target_language="kn",
            f0_mean=210.0,
            gender="female",
            voice_override="kn-IN-GaganNeural"
        )
        assert rec.voice_gender == "male"
        assert rec.voice_profile["routing_basis"] == "user_override"

        # Provider resolves to overridden voice
        resolved = edge_provider.resolve_voice("kn", voice_config={"voice_id": rec.target_voice_id})
        assert resolved == "kn-IN-GaganNeural"

    def test_missing_or_unavailable_voices(self, edge_provider):
        """Verify graceful resolution when unknown or missing voice ID is passed."""
        # Arbitrary non-existent ID falls back cleanly to language default
        resolved_hi = edge_provider.resolve_voice("hi", voice_config={"voice_id": "non_existent_voice_123"})
        assert resolved_hi in ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural")

        resolved_kn = edge_provider.resolve_voice("kn", voice_config={"voice_id": "random_kn_voice"})
        assert resolved_kn in ("kn-IN-GaganNeural", "kn-IN-SapnaNeural")

    def test_provider_failure_and_safe_fallback(self, indic_tts_service, tmp_path):
        """Verify safe fallback to gTTS when Edge TTS encounters an unexpected exception."""
        out_wav = tmp_path / "fallback_test.wav"

        # Patch EdgeTTSProvider._async_synthesize to simulate network/provider failure
        with patch.object(
            EdgeTTSProvider,
            "_async_synthesize",
            side_effect=RuntimeError("Simulated Edge TTS Network Timeout")
        ):
            telemetry = indic_tts_service.synthesize(
                text="नमस्ते",
                target_lang="hi",
                output_path=str(out_wav),
                voice_config={"voice_id": "hi_male_01", "gender": "male"}
            )

        assert out_wav.exists()
        assert out_wav.stat().st_size > 0
        assert telemetry["status"] == "completed"
        # Verify fallback was safely engaged
        assert "gTTS" in telemetry["tts_model"] or telemetry["success"] is True
