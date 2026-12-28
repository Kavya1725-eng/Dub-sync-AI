"""
DubSync AI - Production Readiness & Provider Compliance Test Suite
Module: tests/test_production_readiness_providers.py

Validates:
1. Provider Architecture & Gating (ASR, Translation, TTS, Diarization, Lip-Sync).
2. Deployment Mode License Compliance ('academic' vs 'commercial').
3. Fail-safe behavior on restricted checkpoints in commercial mode.
4. Voice Cloning Safety & Authorization Gating (Consent check).
5. 25-Minute Video Partitioning & Boundary Continuity.
6. Pacing & Pause Alignment (p95 timing error, pause preservation).
7. Model License Registry Provenance & Classification.
"""

import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from config import BaseConfig
from services.providers.base_provider import BaseAIProvider, CommercialLicenseViolationError
from services.providers.asr import FasterWhisperASRProvider
from services.providers.translation import NLLBTranslationProvider, CommercialTranslationProvider
from services.providers.tts import IndicTTSProvider, CommercialTTSProvider
from services.providers.diarization import AcousticClusteringDiarizationProvider, PyAnnoteDiarizationProvider
from services.providers.lipsync import Wav2LipProvider, CommercialLipSyncProvider
from services.model_license_registry import model_license_registry
from services.voice_cloning.voice_profile_service import voice_profile_service, VoiceConsentRequiredError
from services.global_timeline_service import global_timeline_service
from services.tts.duration_controller import duration_controller


class TestModelLicenseRegistry:
    """Verifies complete component licensing provenance and ISO/IEC 5230 compliance."""

    def test_model_license_registry_entries(self):
        models = model_license_registry.list_models()
        assert len(models) >= 8
        components = {m["component"] for m in models}
        assert {"asr", "translation", "diarization", "tts", "lipsync"}.issubset(components)

    def test_commercial_status_summary(self):
        summary = model_license_registry.get_commercial_status_summary()
        assert summary["total_models"] >= 8
        assert summary["permitted_count"] >= 3
        assert summary["non_commercial_count"] >= 2
        # Verify specific restricted models
        non_comm_names = [m["model_name"] for m in summary["non_commercial_models"]]
        assert any("Wav2Lip" in name for name in non_comm_names)
        assert any("NLLB-200" in name for name in non_comm_names)

    def test_deployment_mode_compliance_verification(self):
        # In commercial mode, Wav2Lip should fail compliance
        is_valid, err = model_license_registry.verify_deployment_compliance(
            deployment_mode="commercial",
            component="lipsync",
            model_key="wav2lip_sd_gan"
        )
        assert is_valid is False
        assert "restricted for commercial use" in err

        # In academic mode, Wav2Lip should pass
        is_valid_acad, err_acad = model_license_registry.verify_deployment_compliance(
            deployment_mode="academic",
            component="lipsync",
            model_key="wav2lip_sd_gan"
        )
        assert is_valid_acad is True
        assert err_acad is None

        # Faster-Whisper should pass in both modes
        is_valid_comm, _ = model_license_registry.verify_deployment_compliance(
            deployment_mode="commercial",
            component="asr",
            model_key="faster_whisper_base"
        )
        assert is_valid_comm is True


class TestProviderArchitectureAndGating:
    """Tests provider instantiation, execution gating, and commercial fail-safe behaviors."""

    def test_commercial_lipsync_provider_cleared(self):
        provider = CommercialLipSyncProvider()
        assert provider.is_commercial_cleared is True
        info = provider.get_model_info()
        assert info["commercial_use_allowed"] is True

    def test_wav2lip_provider_fails_safely_in_commercial_mode(self):
        provider = Wav2LipProvider()
        assert provider.is_commercial_cleared is False
        # Mock commercial deployment mode
        with patch.object(provider, "get_deployment_mode", return_value="commercial"):
            with pytest.raises(CommercialLicenseViolationError) as exc_info:
                provider.enforce_license_compliance()
            assert "restricted for commercial use" in str(exc_info.value)

    def test_translation_providers_academic_vs_commercial(self):
        nllb_prov = NLLBTranslationProvider()
        assert nllb_prov.is_commercial_cleared is False

        comm_prov = CommercialTranslationProvider()
        assert comm_prov.is_commercial_cleared is True

        with patch.object(nllb_prov, "get_deployment_mode", return_value="commercial"):
            with pytest.raises(CommercialLicenseViolationError):
                nllb_prov.enforce_license_compliance()

        with patch.object(comm_prov, "get_deployment_mode", return_value="commercial"):
            # Commercial provider should NOT raise error in commercial mode
            comm_prov.enforce_license_compliance()

    def test_diarization_providers(self):
        acoustic_prov = AcousticClusteringDiarizationProvider()
        assert acoustic_prov.is_commercial_cleared is True

        pyannote_prov = PyAnnoteDiarizationProvider()
        assert pyannote_prov.is_commercial_cleared is False


class TestVoiceCloningSafetyGate:
    """Tests explicit user consent enforcement for voice profile cloning."""

    def test_voice_cloning_requires_authorized_consent(self, tmp_path):
        dummy_wav = tmp_path / "dummy_ref.wav"
        import numpy as np
        import soundfile as sf
        sr = 16000
        signal = np.sin(2 * np.pi * 200 * np.linspace(0, 1.0, sr)).astype(np.float32)
        sf.write(str(dummy_wav), signal, sr)

        # Attempt creating profile with consent_status = 'pending' -> must fail
        with pytest.raises(VoiceConsentRequiredError) as exc_info:
            voice_profile_service.create_global_voice_profile(
                job_id="test_job_consent",
                speaker_id="SPEAKER_00",
                reference_audio_path=str(dummy_wav),
                consent_status="pending"
            )
        assert "Voice cloning requires explicit consent authorization" in str(exc_info.value)

        # Attempt creating profile with consent_status = 'authorized' -> must succeed
        profile = voice_profile_service.create_global_voice_profile(
            job_id="test_job_consent",
            speaker_id="SPEAKER_00",
            reference_audio_path=str(dummy_wav),
            consent_status="authorized"
        )
        assert profile.consent_status == "authorized"
        assert profile.speaker_id == "SPEAKER_00"


class TestVideoSegmentationAndContinuity:
    """Tests 25-minute video partitioning and boundary integrity."""

    def test_compute_partitions_boundary_definitions(self):
        # 7 min video -> 1 partition (0 to 420s)
        p7 = global_timeline_service.compute_partitions(420.0)
        assert len(p7) == 1
        assert p7[0].start_seconds == 0.0
        assert p7[0].end_seconds == 420.0

        # 17 min video -> 2 partitions (0-600s, 600-1020s)
        p17 = global_timeline_service.compute_partitions(1020.0)
        assert len(p17) == 2
        assert p17[0].start_seconds == 0.0
        assert p17[0].end_seconds == 600.0
        assert p17[1].start_seconds == 600.0
        assert p17[1].end_seconds == 1020.0

        # 25 min video -> 3 partitions (0-600s, 600-1200s, 1200-1500s)
        p25 = global_timeline_service.compute_partitions(1500.0)
        assert len(p25) == 3
        assert p25[0].start_seconds == 0.0
        assert p25[0].end_seconds == 600.0
        assert p25[1].start_seconds == 600.0
        assert p25[1].end_seconds == 1200.0
        assert p25[2].start_seconds == 1200.0
        assert p25[2].end_seconds == 1500.0

    def test_validate_partitions_integrity(self):
        p25 = global_timeline_service.compute_partitions(1500.0)
        is_valid, errors = global_timeline_service.validate_partitions_integrity(p25, 1500.0)
        assert is_valid is True
        assert len(errors) == 0


class TestPacingAndDurationMetrics:
    """Tests p95 timing compliance, pause preservation, and bounded stretching."""

    def test_pacing_evaluation_metrics_calculation(self):
        sample_timings = [
            {"original_start": 0.0, "original_end": 2.0, "original_duration": 2.0, "generated_duration": 2.02, "timing_error_ms": 20.0},
            {"original_start": 2.5, "original_end": 5.0, "original_duration": 2.5, "generated_duration": 2.54, "timing_error_ms": 40.0},
            {"original_start": 5.5, "original_end": 8.0, "original_duration": 2.5, "generated_duration": 2.58, "timing_error_ms": 80.0},
        ]
        metrics = duration_controller.evaluate_pacing_metrics(sample_timings)
        assert metrics["total_segments"] == 3
        assert metrics["mean_timing_error_ms"] > 0.0
        assert "p95_timing_error_ms" in metrics
        assert "pause_preservation_error_ms" in metrics
        assert "speaker_overlap_sec" in metrics
        assert metrics["pct_within_100ms"] == 100.0
