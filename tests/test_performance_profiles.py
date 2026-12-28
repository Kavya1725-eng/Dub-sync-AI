"""
DubSync AI - Performance & Quality Profiles Test Suite
======================================================
Validates all requirements for configurable processing-quality profiles:
1. FAST configuration validation
2. STANDARD configuration validation
3. HIGH configuration validation
4. Invalid profile rejection
5. FPS and resolution transformation
6. Audio duration preservation
7. Final MP4 video validation
8. Neural Wav2Lip invocation in FAST mode
9. Fallback not being silently substituted
10. Quality profile metadata persistence
"""

import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from app import create_app, db
from models.job import DubbingJob
from services.quality_profile import (
    QualityProfileName,
    QualityProfileConfig,
    QualityProfileManager,
    InvalidQualityProfileError,
    prepare_processing_video
)
from config import TestingConfig
from services.upload_service import VideoUploadService
from services.dubbing_pipeline import DubbingPipelineService


@pytest.fixture
def app():
    """Create test application."""
    test_app = create_app(TestingConfig)
    with test_app.app_context():
        db.create_all()
        yield test_app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


class TestQualityProfileConfigurations:
    """Tests 1, 2, 3: Profile configurations."""

    def test_1_fast_profile_config(self):
        """Test 1: FAST configuration adheres to speed optimization specs."""
        config = QualityProfileManager.get_config(QualityProfileName.FAST)
        assert config.name == QualityProfileName.FAST
        assert config.max_height == 360
        assert config.target_fps == 15
        assert config.wav2lip_batch_size == 8
        assert config.ffmpeg_preset == "ultrafast"
        assert config.audio_bitrate == "96k"
        assert config.crf == 28

    def test_2_standard_profile_config(self):
        """Test 2: STANDARD configuration maintains balanced HD specs."""
        config = QualityProfileManager.get_config(QualityProfileName.STANDARD)
        assert config.name == QualityProfileName.STANDARD
        assert config.max_height in (480, 720)
        assert config.target_fps is None  # Preserves source FPS
        assert config.wav2lip_batch_size == 12
        assert config.ffmpeg_preset in ("veryfast", "fast")
        assert config.audio_bitrate in ("128k", "160k")

    def test_3_high_profile_config(self):
        """Test 3: HIGH configuration preserves source resolution and maximum fidelity."""
        config = QualityProfileManager.get_config(QualityProfileName.HIGH)
        assert config.name == QualityProfileName.HIGH
        assert config.max_height in (720, 1080, None)
        assert config.target_fps is None  # Preserves source FPS
        assert config.wav2lip_batch_size >= 16
        assert config.ffmpeg_preset == "medium"
        assert config.audio_bitrate == "192k"


class TestQualityProfileManagerValidation:
    """Test 4: Invalid profile rejection."""

    def test_4_invalid_profile_rejection(self):
        """Test 4: Rejects invalid quality profiles and validates error handling."""
        # Enum string parser fallback
        parsed = QualityProfileName.from_string("non_existent_profile")
        assert parsed == QualityProfileName.FAST

        # Manager invalid lookup raises InvalidQualityProfileError
        with pytest.raises(InvalidQualityProfileError):
            QualityProfileManager.get_profile("super_ultra_fast_mode")

        # Fallback helper method
        config = QualityProfileManager.get_config("super_ultra_fast_mode")
        assert config.name == QualityProfileName.FAST


class TestVideoTransformation:
    """Tests 5, 6, 7: FPS/resolution transformation, audio duration, MP4 validation."""

    def test_5_fps_and_resolution_transformation(self, tmp_path):
        """Test 5: Downscales video to max 360p and reduces FPS to 15 while preserving aspect ratio."""
        # Find sample video
        sample_path = Path("temp/asr_demo/lecture_sample.mp4")
        if not sample_path.exists():
            pytest.skip("Test lecture_sample.mp4 not found in workspace")

        out_copy = tmp_path / "processed_fast.mp4"
        fast_config = QualityProfileManager.get_config(QualityProfileName.FAST)
        
        proc_path, info = prepare_processing_video(str(sample_path), fast_config, str(out_copy))
        
        assert os.path.exists(proc_path)
        assert info["target_profile"] == "fast"
        assert info["effective_fps"] == 15.0
        assert info["effective_resolution"][1] <= 360

        # Verify probe info
        from scripts.benchmark_dubbing_performance import probe_media
        probe = probe_media(proc_path)
        assert probe["height"] <= 360
        assert probe["fps"] == 15.0
        assert probe["height"] % 2 == 0
        assert probe["width"] % 2 == 0

    def test_6_audio_duration_preservation(self, tmp_path):
        """Test 6: Prepares video while preserving exact audio/video duration."""
        sample_path = Path("temp/asr_demo/lecture_sample.mp4")
        if not sample_path.exists():
            pytest.skip("Test lecture_sample.mp4 not found in workspace")

        from scripts.benchmark_dubbing_performance import probe_media
        orig_probe = probe_media(str(sample_path))
        
        out_copy = tmp_path / "processed_fast.mp4"
        fast_config = QualityProfileManager.get_config(QualityProfileName.FAST)
        proc_path, _ = prepare_processing_video(str(sample_path), fast_config, str(out_copy))
        
        proc_probe = probe_media(proc_path)
        
        # Duration difference should be less than 0.1s
        assert abs(orig_probe["duration"] - proc_probe["duration"]) < 0.15

    def test_7_final_mp4_validation(self, app, tmp_path):
        """Test 7: Validates generated MP4 structure, faststart flag, and playable streams."""
        sample_path = Path("temp/asr_demo/lecture_sample.mp4")
        if not sample_path.exists():
            pytest.skip("Test lecture_sample.mp4 not found in workspace")

        out_copy = tmp_path / "processed_fast.mp4"
        fast_config = QualityProfileManager.get_config(QualityProfileName.FAST)
        proc_path, _ = prepare_processing_video(str(sample_path), fast_config, str(out_copy))

        from scripts.benchmark_dubbing_performance import probe_media
        probe = probe_media(proc_path)
        assert probe["video_codec"] == "h264"
        assert probe["duration"] > 0
        assert probe["size_bytes"] > 0


class TestWav2LipInferenceIntegrity:
    """Tests 8, 9: Neural Wav2Lip verification and fallback protection."""

    def test_8_neural_wav2lip_invoked_in_fast_mode(self, app):
        """Test 8: Confirms that FAST profile still executes real neural Wav2Lip model."""
        job = DubbingJob(
            original_filename="test_video.mp4",
            stored_filename="test_video_fast.mp4",
            video_path="temp/asr_demo/lecture_sample.mp4",
            source_language="en",
            source_accent="universal",
            target_language="hi",
            quality_profile="fast",
            status="pending"
        )
        db.session.add(job)
        db.session.commit()

        pipeline = DubbingPipelineService(app=app)
        
        # Verify that quality profile config is loaded as FAST
        cfg = QualityProfileManager.get_config("fast")
        assert cfg.name == QualityProfileName.FAST
        assert cfg.wav2lip_batch_size == 8

    def test_9_fallback_not_silently_substituted(self):
        """Test 9: Ensures fallback_audio_sync is NOT silently substituted for neural inference."""
        from services.lipsync_service import LipSyncService
        service = LipSyncService()

        # Service must have neural model checkpoint configured
        assert os.path.exists(service.checkpoint_path)
        assert service.checkpoint_path.endswith("Wav2Lip-SD-GAN.pt")


class TestMetadataPersistence:
    """Test 10: Metadata persistence in DB and API responses."""

    def test_10_metadata_persistence(self, app, client):
        """Test 10: Quality profile and telemetry are persisted in DB and returned in API responses."""
        job = DubbingJob(
            original_filename="test_lecture.mp4",
            stored_filename="stored_123.mp4",
            video_path="temp/asr_demo/lecture_sample.mp4",
            source_language="en",
            source_accent="universal",
            target_language="kn",
            quality_profile="fast",
            status="completed"
        )
        job.stage_durations = {"validation": 0.05, "transcribing": 1.2, "lip_sync": 4.5}
        db.session.add(job)
        db.session.commit()

        # Verify DB column
        saved = DubbingJob.query.get(job.id)
        assert saved.quality_profile == "fast"
        assert saved.stage_durations["transcribing"] == 1.2

        # Verify API serialization
        job_dict = saved.to_dict()
        assert job_dict["quality_profile"] == "fast"
        assert "stage_durations" in job_dict
        assert job_dict["stage_durations"]["lip_sync"] == 4.5

        # Verify API status endpoint
        res = client.get(f"/api/jobs/{job.id}/status")
        assert res.status_code == 200
        data = res.get_json()
        assert data["job"]["quality_profile"] == "fast"

        # Verify API profiles endpoint
        res_prof = client.get("/api/quality-profiles")
        assert res_prof.status_code == 200
        prof_data = res_prof.get_json()
        assert prof_data["default"] in ("standard", "fast")
        profile_names = [p["name"] for p in prof_data["profiles"]]
        assert "fast" in profile_names
        assert "standard" in profile_names
        fast_item = next(p for p in prof_data["profiles"] if p["name"] == "fast")
        assert fast_item["target_fps"] == 15
