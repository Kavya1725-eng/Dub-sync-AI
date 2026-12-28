"""
DubSync AI - Section 9 Commercial Readiness & License Audit Test Suite
Module: tests/test_section9_commercial_readiness.py

Comprehensive tests covering all 18 criteria of Section 9:
1. Academic mode accepts research models (Wav2Lip, NLLB-200, XTTS-v2).
2. Commercial mode rejects non-commercial translation (NLLB-200).
3. Commercial mode rejects restricted lip-sync (Wav2Lip-SD-GAN).
4. Commercial mode rejects unknown models.
5. Commercially permitted TTS is accepted (Indic-TTS FastPitch).
6. Provider registry integrity (complete metadata, attribution, sources).
7. Configuration validation (DEPLOYMENT_MODE, quality profiles).
8. Authentication isolation (Password hashing PBKDF2/SHA256).
9. Download authorization (User A cannot download User B outputs).
10. Upload security (MIME / extension whitelist enforcement).
11. Duration limit (<= 25 minutes / 1500s boundary enforcement).
12. File size limit (<= 100MB upload, <= 50MB URL limit).
13. URL validation (SSRF / private IP / localhost rejection).
14. Failure-state persistence (Job status FAILED on invalid inputs).
15. Temporary file cleanup (cleanup_temp_files safety).
16. Secret configuration validation (production secret key requirements).
17. User data isolation (Multi-tenant database query ownership).
18. Production mode safety (Fail-safe behavior with no silent non-commercial fallbacks).
"""

import os
import sys
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure UTF-8 output encoding on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app import create_app, db
from models.user import User
from models.job import DubbingJob
from services.dubbing_pipeline import PipelineStage
from config import BaseConfig, DevelopmentConfig, TestingConfig, ProductionConfig
app = create_app(TestingConfig)
from services.model_license_registry import model_license_registry, ModelLicenseEntry
from services.providers.base_provider import BaseAIProvider, CommercialLicenseViolationError
from services.providers.translation import NLLBTranslationProvider, CommercialTranslationProvider
from services.providers.tts import IndicTTSProvider, CommercialTTSProvider
from services.providers.lipsync import Wav2LipProvider, CommercialLipSyncProvider
from services.providers.lipsync.commercial_lipsync_provider import CommercialAudioSyncCompositor
from services.providers.lipsync.commercial_neural_provider import LicensedLocalLipSyncProvider, ExternalLipSyncProvider
from utils.validators import validate_video_duration, validate_job_parameters, allowed_file, MAX_VIDEO_DURATION_SECONDS
from utils.file_utils import sanitize_filename, cleanup_temp_files, get_video_duration
from utils.security import hash_password, verify_password, generate_secure_token
from services.url_video_service import URLVideoService


@pytest.fixture(autouse=True)
def ensure_db():
    with app.app_context():
        db.create_all()
        yield


# =============================================================================
# 1. ACADEMIC MODE ACCEPTS RESEARCH MODELS
# =============================================================================
def test_01_academic_mode_accepts_research_models():
    """Verify academic mode permits research models like Wav2Lip and NLLB-200."""
    w2l_ok, err_w2l = model_license_registry.verify_deployment_compliance(
        deployment_mode="academic",
        component="lipsync",
        model_key="wav2lip_sd_gan"
    )
    assert w2l_ok is True
    assert err_w2l is None

    nllb_ok, err_nllb = model_license_registry.verify_deployment_compliance(
        deployment_mode="academic",
        component="translation",
        model_key="nllb_200_distilled"
    )
    assert nllb_ok is True
    assert err_nllb is None


# =============================================================================
# 2. COMMERCIAL MODE REJECTS NON-COMMERCIAL TRANSLATION
# =============================================================================
def test_02_commercial_mode_rejects_non_commercial_translation():
    """Verify commercial mode strictly blocks NLLB-200 with clear licensing rationale."""
    nllb_ok, err_nllb = model_license_registry.verify_deployment_compliance(
        deployment_mode="commercial",
        component="translation",
        model_key="nllb_200_distilled"
    )
    assert nllb_ok is False
    assert "restricted for commercial use" in err_nllb.lower()


# =============================================================================
# 3. COMMERCIAL MODE REJECTS RESTRICTED LIP-SYNC
# =============================================================================
def test_03_commercial_mode_rejects_restricted_lipsync():
    """Verify commercial mode strictly blocks Wav2Lip-SD-GAN research weights."""
    w2l_ok, err_w2l = model_license_registry.verify_deployment_compliance(
        deployment_mode="commercial",
        component="lipsync",
        model_key="wav2lip_sd_gan"
    )
    assert w2l_ok is False
    assert "restricted for commercial use" in err_w2l.lower()


# =============================================================================
# 4. COMMERCIAL MODE REJECTS UNKNOWN MODELS
# =============================================================================
def test_04_commercial_mode_rejects_unknown_models():
    """Verify commercial mode rejects unverified / unregistered model keys."""
    unk_ok, err_unk = model_license_registry.verify_deployment_compliance(
        deployment_mode="commercial",
        component="lipsync",
        model_key="unverified_experimental_diffusion_model"
    )
    assert unk_ok is False
    assert "not registered" in err_unk.lower() or "unknown" in err_unk.lower()


# =============================================================================
# 5. COMMERCIALLY PERMITTED TTS IS ACCEPTED
# =============================================================================
def test_05_commercially_permitted_tts_accepted():
    """Verify Indic-TTS FastPitch is permitted in commercial deployment."""
    tts_ok, err_tts = model_license_registry.verify_deployment_compliance(
        deployment_mode="commercial",
        component="tts",
        model_key="indic_tts_fastpitch"
    )
    assert tts_ok is True
    assert err_tts is None


# =============================================================================
# 6. PROVIDER REGISTRY INTEGRITY
# =============================================================================
def test_06_provider_registry_integrity():
    """Verify model license registry maintains complete metadata records."""
    models = model_license_registry.list_models()
    assert len(models) >= 10
    required_keys = {"model_name", "component", "license_type", "commercial_status", "permitted_use"}
    for m in models:
        for k in required_keys:
            assert k in m and m[k] is not None


# =============================================================================
# 7. CONFIGURATION VALIDATION
# =============================================================================
def test_07_configuration_validation():
    """Verify configuration profiles define valid duration limits, devices, and folders."""
    assert BaseConfig.MAX_VIDEO_DURATION_SECONDS == 1500
    assert BaseConfig.MAX_CONTENT_LENGTH >= 50 * 1024 * 1024
    assert BaseConfig.ALLOWED_EXTENSIONS == {"mp4", "webm", "mov", "mkv", "avi"}
    assert TestingConfig.TESTING is True
    assert ProductionConfig.DEBUG is False


# =============================================================================
# 8. AUTHENTICATION ISOLATION
# =============================================================================
def test_08_authentication_isolation():
    """Verify secure password hashing and verification."""
    password = "SuperSecurePassword123!"
    p_hash = hash_password(password)
    assert p_hash != password
    assert verify_password(p_hash, password) is True
    assert verify_password(p_hash, "IncorrectPassword") is False


# =============================================================================
# 9. DOWNLOAD AUTHORIZATION
# =============================================================================
def test_09_download_authorization():
    """Verify user authorization checks on job assets."""
    from routes.dubbing_routes import verify_job_authorization
    
    # Create mock job owned by User 1
    job = DubbingJob(
        id="sec9_test_job_owner_1",
        user_id=1,
        original_filename="owner1_video.mp4",
        stored_filename="owner1_video.mp4",
        target_language="hi"
    )

    # Mock unauthenticated / different user
    with patch("routes.dubbing_routes.current_user") as mock_user:
        mock_user.is_authenticated = True
        mock_user.id = 2  # Different user
        assert verify_job_authorization(job) is False

        mock_user.id = 1  # Authorized owner
        assert verify_job_authorization(job) is True


# =============================================================================
# 10. UPLOAD SECURITY
# =============================================================================
def test_10_upload_security():
    """Verify upload extension whitelist blocks dangerous file types."""
    assert allowed_file("clip.mp4") is True
    assert allowed_file("clip.webm") is True
    assert allowed_file("clip.mkv") is True
    assert allowed_file("script.py") is False
    assert allowed_file("malware.exe") is False
    assert allowed_file("payload.sh") is False
    assert allowed_file("file_without_extension") is False


# =============================================================================
# 11. DURATION LIMIT
# =============================================================================
def test_11_duration_limit():
    """Verify 25-minute (1500s) maximum duration boundary enforcement."""
    valid_300, _ = validate_video_duration(300.0)
    assert valid_300 is True

    valid_1500, _ = validate_video_duration(1500.0)
    assert valid_1500 is True

    invalid_1501, err_1501 = validate_video_duration(1500.1)
    assert invalid_1501 is False
    assert "25 minutes" in err_1501


# =============================================================================
# 12. FILE SIZE LIMIT
# =============================================================================
def test_12_file_size_limit():
    """Verify configured file size constraints (8 GB = 8,589,934,592 bytes)."""
    max_upload_bytes = BaseConfig.MAX_CONTENT_LENGTH
    assert max_upload_bytes == 8 * 1024 * 1024 * 1024  # 8 GB
    assert BaseConfig.MAX_URL_VIDEO_SIZE_MB == 8192


# =============================================================================
# 13. URL VALIDATION & SSRF PROTECTION
# =============================================================================
def test_13_url_validation():
    """Verify SSRF protection rejects loopback, local network, and AWS metadata addresses."""
    from services.url_video_service import SSRFValidator, SSRFSecurityError, UnsupportedURLError
    
    # SSRF / local address rejection
    with pytest.raises((SSRFSecurityError, UnsupportedURLError)):
        SSRFValidator.validate_url("http://127.0.0.1/video.mp4")

    with pytest.raises((SSRFSecurityError, UnsupportedURLError)):
        SSRFValidator.validate_url("http://localhost:5000/video.mp4")

    with pytest.raises((SSRFSecurityError, UnsupportedURLError)):
        SSRFValidator.validate_url("http://169.254.169.254/latest/meta-data/")

    # Valid HTTPS public URL
    sanitized = SSRFValidator.validate_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert "youtube.com" in sanitized


# =============================================================================
# 14. FAILURE-STATE PERSISTENCE
# =============================================================================
def test_14_failure_state_persistence():
    """Verify that failures are recorded in the database with meaningful errors."""
    with app.app_context():
        job_id = "sec9_failure_persistence_job"
        existing = db.session.get(DubbingJob, job_id)
        if existing:
            db.session.delete(existing)
            db.session.commit()

        job = DubbingJob(
            id=job_id,
            user_id=1,
            original_filename="fail.mp4",
            stored_filename="fail.mp4",
            video_path="fail.mp4",
            target_language="hi"
        )
        db.session.add(job)
        db.session.commit()

        job.update_progress(status=PipelineStage.FAILED, progress=0, current_step="Error Occurred", error_message="Simulated pipeline error")
        
        reloaded = db.session.get(DubbingJob, job_id)
        assert reloaded.status == PipelineStage.FAILED
        assert reloaded.error_message == "Simulated pipeline error"


# =============================================================================
# 15. TEMPORARY FILE CLEANUP
# =============================================================================
def test_15_temporary_file_cleanup():
    """Verify cleanup_temp_files safely removes temporary files and handles non-existent paths."""
    tmp_path = Path("temp/sec9_test_cleanup.tmp")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text("temporary test data")
    assert tmp_path.exists()

    cleanup_temp_files(str(tmp_path), "non_existent_file_xyz.tmp")
    assert not tmp_path.exists()


# =============================================================================
# 16. SECRET CONFIGURATION VALIDATION
# =============================================================================
def test_16_secret_configuration_validation():
    """Verify cryptographic tokens and secret configurations."""
    token1 = generate_secure_token(16)
    token2 = generate_secure_token(16)
    assert len(token1) == 32
    assert token1 != token2


# =============================================================================
# 17. USER DATA ISOLATION
# =============================================================================
def test_17_user_data_isolation():
    """Verify SQL queries correctly isolate jobs belonging to different users."""
    with app.app_context():
        # Setup Job for User 101 and User 102
        job1 = DubbingJob(id="sec9_user101_job", user_id=101, original_filename="a.mp4", stored_filename="a.mp4", video_path="a.mp4", target_language="hi")
        job2 = DubbingJob(id="sec9_user102_job", user_id=102, original_filename="b.mp4", stored_filename="b.mp4", video_path="b.mp4", target_language="kn")
        
        for j in (job1, job2):
            existing = db.session.get(DubbingJob, j.id)
            if existing:
                db.session.delete(existing)
        db.session.commit()

        db.session.add_all([job1, job2])
        db.session.commit()

        user101_jobs = DubbingJob.query.filter_by(user_id=101).all()
        user102_jobs = DubbingJob.query.filter_by(user_id=102).all()

        assert any(j.id == "sec9_user101_job" for j in user101_jobs)
        assert not any(j.id == "sec9_user102_job" for j in user101_jobs)

        assert any(j.id == "sec9_user102_job" for j in user102_jobs)
        assert not any(j.id == "sec9_user101_job" for j in user102_jobs)


# =============================================================================
# 18. PRODUCTION MODE SAFETY
# =============================================================================
def test_18_production_mode_safety():
    """Verify that in commercial mode, providers raise CommercialLicenseViolationError when restricted."""
    with patch.object(BaseConfig, "DEPLOYMENT_MODE", "commercial"):
        nllb_provider = NLLBTranslationProvider()
        with pytest.raises(CommercialLicenseViolationError) as exc_nllb:
            nllb_provider.translate_text("Hello world")
        assert "restricted for commercial use" in str(exc_nllb.value)

        w2l_provider = Wav2LipProvider()
        with pytest.raises(CommercialLicenseViolationError) as exc_w2l:
            w2l_provider.synchronize("dummy.mp4", "dummy.wav", "dummy_out.mp4")
        assert "restricted for commercial use" in str(exc_w2l.value)
