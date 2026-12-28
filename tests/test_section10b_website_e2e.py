"""
DubSync AI - Section 10B Test Suite
Module: tests/test_section10b_website_e2e.py

Validates:
1. Website upload and download route linkage.
2. Job artifact identity (download route bytes == output_video_path bytes & SHA256).
3. Streaming route video/mp4 MIME type and byte serving.
4. Academic Mode UI labeling (Academic Mouth-Only Wav2Lip).
5. Commercial Mode Safety Gate (blocks Wav2Lip, modifies_mouth_pixels=False).
6. Commercial Mode UI transparency banner.
7. Precision mouth-only mask spatial boundaries.
"""

import os
import io
import shutil
import hashlib
import tempfile
import pytest
import numpy as np

from app import create_app, db
from models.job import DubbingJob
from config import BaseConfig, TestingConfig
from services.lipsync_service import LipSyncService, MouthMaskGenerator, LipSyncResult


@pytest.fixture
def client():
    test_app = create_app(TestingConfig)
    with test_app.app_context():
        db.create_all()
        with test_app.test_client() as client:
            yield client
        db.session.remove()
        db.drop_all()


@pytest.fixture
def dummy_video_file(tmp_path):
    video_file = tmp_path / "dummy_test.mp4"
    video_file.write_bytes(b"FAKE_MP4_VIDEO_HEADER_AND_STREAM_CONTENT_FOR_TESTING_1234567890")
    return str(video_file)


class TestSection10BWebsiteE2E:

    def test_mouth_mask_spatial_bounds_strict(self):
        """Validates that MouthMaskGenerator confines modifications strictly to mouth."""
        bh, bw = 100, 100
        mask = MouthMaskGenerator.generate_mouth_mask(bh, bw)

        # Upper face must be strictly 0.0 (rows 0 to 55%)
        assert np.max(mask[:45, :]) == 0.0, "Upper face (rows 0-45%) has non-zero mask"
        assert np.max(mask[:55, :]) == 0.0, "Upper face (rows 0-55%) has non-zero mask"

        # Cheeks must be strictly 0.0
        assert np.max(mask[:, :15]) == 0.0, "Left cheek (cols 0-15%) has non-zero mask"
        assert np.max(mask[:, 85:]) == 0.0, "Right cheek (cols 85-100%) has non-zero mask"

        # Center mouth must have high opacity
        assert mask[74, 50] > 0.8, f"Oral aperture does not have high opacity (got {mask[74, 50]})"

        # Mask coverage must be bounded under 15%
        coverage = np.sum(mask > 0.05) / (bh * bw)
        assert coverage < 0.15, f"Mask coverage ({coverage*100:.1f}%) exceeds 15% limit"

    def test_job_artifact_identity_on_download_route(self, client, dummy_video_file):
        """Verifies that /download/<job_id> returns the exact artifact from output_video_path."""
        job_id = "sec10b_test_download_ident"
        with app.app_context():
            # Clean up if existing
            DubbingJob.query.filter_by(id=job_id).delete()
            job = DubbingJob(
                id=job_id,
                user_id=None,
                original_filename="sample_movie.mp4",
                stored_filename="sample_movie.mp4",
                video_path=dummy_video_file,
                output_video_path=dummy_video_file,
                source_language="en",
                target_language="hi",
                status="COMPLETED",
                sync_type="wav2lip",
                sync_label="lip-synchronized output (Wav2Lip)",
                is_fallback=False,
                final_audio_verified=True
            )
            db.session.add(job)
            db.session.commit()

        # Request download using string job_id
        res = client.get(f"/download/{job_id}")
        assert res.status_code == 200
        assert res.headers.get("Content-Disposition") is not None
        assert "DubSync_Hindi_sample_movie.mp4" in res.headers.get("Content-Disposition")

        # Verify SHA256 matches
        with open(dummy_video_file, "rb") as f:
            expected_sha = hashlib.sha256(f.read()).hexdigest()
        downloaded_sha = hashlib.sha256(res.data).hexdigest()
        assert downloaded_sha == expected_sha, "Downloaded stream does not match output video file"

    def test_stream_route_returns_mp4_mime(self, client, dummy_video_file):
        """Verifies that /stream/<job_id> serves video/mp4 for HTML5 browser player."""
        job_id = "sec10b_test_stream_route"
        with app.app_context():
            DubbingJob.query.filter_by(id=job_id).delete()
            job = DubbingJob(
                id=job_id,
                user_id=None,
                original_filename="stream_test.mp4",
                stored_filename="stream_test.mp4",
                video_path=dummy_video_file,
                output_video_path=dummy_video_file,
                source_language="en",
                target_language="kn",
                status="COMPLETED"
            )
            db.session.add(job)
            db.session.commit()

        res = client.get(f"/stream/{job_id}")
        assert res.status_code == 200
        assert res.headers.get("Content-Type") == "video/mp4"
        assert len(res.data) == os.path.getsize(dummy_video_file)

    def test_academic_mode_result_page_branding(self, client, dummy_video_file):
        """Verifies that /result/<job_id> displays Academic Mouth-Only Wav2Lip when in academic mode."""
        job_id = "sec10b_test_academic_ui"
        with app.app_context():
            DubbingJob.query.filter_by(id=job_id).delete()
            job = DubbingJob(
                id=job_id,
                user_id=None,
                original_filename="hero_scene.mp4",
                stored_filename="hero_scene.mp4",
                output_video_path=dummy_video_file,
                video_path=dummy_video_file,
                source_language="en",
                target_language="hi",
                status="COMPLETED",
                sync_type="wav2lip",
                sync_label="lip-synchronized output (Wav2Lip)",
                is_fallback=False
            )
            db.session.add(job)
            db.session.commit()

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Academic Mouth-Only Wav2Lip" in html
        assert "Commercial Deployment Mode Active" not in html

    def test_commercial_mode_safety_gate_enforcement(self, dummy_video_file, tmp_path, monkeypatch):
        """Verifies that LipSyncService blocks Wav2Lip under Commercial Mode and returns non-neural canvas."""
        orig_mode = getattr(BaseConfig, "DEPLOYMENT_MODE", "academic")
        BaseConfig.DEPLOYMENT_MODE = "commercial"

        try:
            service = LipSyncService()
            out_vid = str(tmp_path / "comm_out.mp4")
            dummy_wav = tmp_path / "dummy.wav"
            dummy_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")

            def mock_fallback(**kwargs):
                return LipSyncResult(
                    output_video_path=kwargs.get("output_video_path", out_vid),
                    is_fallback=True,
                    sync_type="commercial_audio_sync",
                    label="Commercial Audio-Synchronized Video Canvas (Non-Neural)",
                    device="cpu",
                    duration_seconds=10.0,
                    fps=25.0,
                    fallback_reason=kwargs.get("reason", "Commercial Mode"),
                    diagnostic_info={"original_mode": "commercial", "modifies_mouth_pixels": False}
                )
            
            monkeypatch.setattr(service, "fallback_audio_sync", mock_fallback)

            res = service.generate_lipsync(
                video_path=dummy_video_file,
                audio_path=str(dummy_wav),
                output_video_path=out_vid
            )

            assert res.is_fallback is True
            assert res.sync_type == "commercial_audio_sync"
            assert res.diagnostic_info.get("modifies_mouth_pixels") is False
            assert "Commercial Audio-Synchronized Video Canvas" in res.label

        finally:
            BaseConfig.DEPLOYMENT_MODE = orig_mode

    def test_commercial_result_page_shows_transparency_banner(self, client, dummy_video_file):
        """Verifies that /result/<job_id> displays the Commercial Mode Notice banner."""
        job_id = "sec10b_test_comm_ui"
        with app.app_context():
            DubbingJob.query.filter_by(id=job_id).delete()
            job = DubbingJob(
                id=job_id,
                user_id=None,
                original_filename="commercial_ad.mp4",
                stored_filename="commercial_ad.mp4",
                output_video_path=dummy_video_file,
                video_path=dummy_video_file,
                source_language="en",
                target_language="hi",
                status="COMPLETED",
                sync_type="commercial_audio_sync",
                sync_label="Commercial Audio-Synchronized Video Canvas (Non-Neural)",
                is_fallback=True,
                fallback_reason="Commercial Mode Active: Wav2Lip is non-commercial"
            )
            db.session.add(job)
            db.session.commit()

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Commercial Deployment Mode Active" in html
        assert "Commercial Canvas (Non-Neural)" in html
        assert "Academic Mouth-Only Wav2Lip" not in html
