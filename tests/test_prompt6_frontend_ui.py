"""Prompt 6 Frontend Commercial UI, Functionality, and Privacy Verification Suite."""

import os
import shutil
import tempfile
import unittest

from app import create_app, sanitize_user_error
from config import TestingConfig
from database import db
from models.job import DubbingJob
from models.user import User


LEAK_PATTERNS = (
    "contact@dubsync.ai",
    'href="#"',
    "welcomeSplash",
    "heroParticlesCanvas",
    "Faster-Whisper",
    "NLLB-200",
    "Wav2Lip",
    "WebRTC VAD",
    "Core Technology Stack",
    "production_readiness.json",
    "RTX 3050",
    "nvidia-smi",
    "Traceback (most recent call last)",
    "C:\\Users",
    "Pooja",
    "Kabir",
)


class Prompt6FrontendUITestCase(unittest.TestCase):
    """Verifies commercial SaaS UI, routes, responsiveness hooks, and Section 10 privacy."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="dubsync_p6_test_")
        self.app = create_app(TestingConfig)
        self.app.config["UPLOAD_FOLDER"] = os.path.join(self.tmp_dir, "uploads")
        self.app.config["OUTPUT_FOLDER"] = os.path.join(self.tmp_dir, "outputs")
        self.app.config["TEMP_FOLDER"] = os.path.join(self.tmp_dir, "temp")
        os.makedirs(self.app.config["UPLOAD_FOLDER"], exist_ok=True)
        os.makedirs(self.app.config["OUTPUT_FOLDER"], exist_ok=True)
        os.makedirs(self.app.config["TEMP_FOLDER"], exist_ok=True)

        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

        self.owner = User(username="owner_user", email="owner@example.com", is_active=True)
        self.owner.set_password("OwnerPass123!")
        self.other = User(username="other_user", email="other@example.com", is_active=True)
        self.other.set_password("OtherPass123!")
        db.session.add_all([self.owner, self.other])
        db.session.commit()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _login(self, email, password):
        return self.client.post(
            "/login",
            data={"email": email, "password": password},
            follow_redirects=True,
        )

    def _assert_no_leaks(self, html: str):
        for pat in LEAK_PATTERNS:
            self.assertNotIn(pat, html, f"Sensitive or prohibited pattern found in rendered HTML: {pat}")

    def test_01_public_landing_about_articles_privacy_and_navigation(self):
        for path in ("/", "/home", "/about", "/articles"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self._assert_no_leaks(html)

        landing_html = self.client.get("/").get_data(as_text=True)
        for expected in (
            "Your Videos. Your Language.",
            "Your Voice.",
            "Home",
            "Features",
            "How It Works",
            "Supported Languages",
            "Login",
            "Get Started",
            "Upload your video",
            "Select the target language",
            "Process your video",
            "Preview and download",
        ):
            self.assertIn(expected, landing_html)

    def test_02_auth_forms_csrf_and_password_visibility_controls(self):
        login_html = self.client.get("/login").get_data(as_text=True)
        reg_html = self.client.get("/register").get_data(as_text=True)
        self._assert_no_leaks(login_html)
        self._assert_no_leaks(reg_html)
        self.assertIn('name="csrf_token"', login_html)
        self.assertIn('name="csrf_token"', reg_html)
        self.assertIn("password-toggle-btn", login_html)
        self.assertIn("password-toggle-btn", reg_html)

        res = self._login("owner@example.com", "OwnerPass123!")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Welcome, <span class=\"brand-accent-text\">owner_user</span>", res.get_data(as_text=True))

    def test_03_dashboard_gates_missing_downloads_and_hides_telemetry(self):
        valid_out = os.path.join(self.app.config["OUTPUT_FOLDER"], "valid_out.mp4")
        with open(valid_out, "wb") as f:
            f.write(b"valid-mp4-data")

        j_ready = DubbingJob(
            id="p6-dash-ready",
            user_id=self.owner.id,
            original_filename="lecture_ready.mp4",
            stored_filename="lecture_ready.mp4",
            video_path="nonexistent_orig.mp4",
            output_video_path=valid_out,
            source_language="en",
            target_language="hi",
            status="completed",
            progress=100,
        )
        j_missing = DubbingJob(
            id="p6-dash-missing",
            user_id=self.owner.id,
            original_filename="lecture_missing.mp4",
            stored_filename="lecture_missing.mp4",
            video_path="nonexistent_orig2.mp4",
            output_video_path=os.path.join(self.tmp_dir, "does_not_exist.mp4"),
            source_language="en",
            target_language="kn",
            status="completed",
            progress=100,
        )
        db.session.add_all([j_ready, j_missing])
        db.session.commit()

        self._login("owner@example.com", "OwnerPass123!")
        html = self.client.get("/dashboard").get_data(as_text=True)
        self._assert_no_leaks(html)
        self.assertIn("lecture_ready.mp4", html)
        self.assertIn("lecture_missing.mp4", html)
        self.assertIn("/download/p6-dash-ready", html)
        self.assertNotIn("/download/p6-dash-missing", html)
        self.assertIn("Unavailable", html)

    def test_04_upload_page_spec_and_backend_validation_notice(self):
        html = self.client.get("/upload").get_data(as_text=True)
        self._assert_no_leaks(html)
        for token in (
            "8 GB",
            "25 minutes",
            "MP4, MOV, WebM, MKV",
            "American English",
            "British English",
            "Indian English",
            "Hindi",
            "Kannada",
            "Browse Files",
            "Cancel Upload",
            'name="csrf_token"',
        ):
            self.assertIn(token, html)

    def test_05_processing_page_stages_error_sanitization_and_non_100_progress(self):
        j_active = DubbingJob(
            id="p6-proc-active",
            user_id=self.owner.id,
            original_filename="active_clip.mp4",
            stored_filename="active_clip.mp4",
            video_path="missing.mp4",
            source_language="en",
            target_language="hi",
            status="LIP_SYNC",
            progress=100,  # Must not render 100% before COMPLETED
        )
        j_failed = DubbingJob(
            id="p6-proc-failed",
            user_id=self.owner.id,
            original_filename="failed_clip.mp4",
            stored_filename="failed_clip.mp4",
            video_path="missing.mp4",
            source_language="en",
            target_language="kn",
            status="FAILED",
            error_message='Traceback (most recent call last): File "C:\\Users\\Dev\\dubsync\\services\\lipsync_service.py", CUDA error',
        )
        db.session.add_all([j_active, j_failed])
        db.session.commit()

        self._login("owner@example.com", "OwnerPass123!")

        active_html = self.client.get("/processing/p6-proc-active").get_data(as_text=True)
        self._assert_no_leaks(active_html)
        for stage_label in (
            "1. Video upload",
            "2. Audio extraction",
            "3. Speech recognition",
            "4. Translation",
            "5. Speech generation",
            "6. Speaker identification",
            "7. Pause alignment",
            "8. Lip synchronization",
            "9. Final video generation",
        ):
            self.assertIn(stage_label, active_html)
        self.assertIn("99%", active_html)
        self.assertNotIn(">\n              100%", active_html)

        failed_html = self.client.get("/processing/p6-proc-failed").get_data(as_text=True)
        self._assert_no_leaks(failed_html)
        self.assertIn("Your video could not be processed. Please try again.", failed_html)

        # Unit check on sanitize_user_error domain mapping
        self.assertEqual(
            sanitize_user_error("Maximum supported video duration is 25 minutes."),
            "The video exceeds the allowed duration.",
        )

    def test_06_result_and_history_file_gates_and_cross_user_isolation(self):
        orig_path = os.path.join(self.app.config["UPLOAD_FOLDER"], "orig.mp4")
        out_path = os.path.join(self.app.config["OUTPUT_FOLDER"], "out.mp4")
        with open(orig_path, "wb") as f:
            f.write(b"orig-bytes")
        with open(out_path, "wb") as f:
            f.write(b"dubbed-bytes")

        j_full = DubbingJob(
            id="p6-res-full",
            user_id=self.owner.id,
            original_filename="owner_video.mp4",
            stored_filename="orig.mp4",
            video_path=orig_path,
            output_video_path=out_path,
            source_language="en",
            target_language="hi",
            status="COMPLETED",
            duration_seconds=35.0,
        )
        j_missing = DubbingJob(
            id="p6-res-missing",
            user_id=self.owner.id,
            original_filename="owner_deleted_out.mp4",
            stored_filename="deleted.mp4",
            video_path="missing_orig.mp4",
            output_video_path=os.path.join(self.tmp_dir, "missing_out.mp4"),
            source_language="en",
            target_language="kn",
            status="COMPLETED",
            duration_seconds=45.0,
        )
        db.session.add_all([j_full, j_missing])
        db.session.commit()

        self._login("owner@example.com", "OwnerPass123!")

        res_html = self.client.get("/result/p6-res-full").get_data(as_text=True)
        self._assert_no_leaks(res_html)
        self.assertIn("/stream/p6-res-full", res_html)
        self.assertIn("/stream_original/p6-res-full", res_html)
        self.assertIn("/download/p6-res-full", res_html)

        missing_html = self.client.get("/result/p6-res-missing").get_data(as_text=True)
        self._assert_no_leaks(missing_html)
        self.assertIn("Output Video Unavailable", missing_html)
        self.assertNotIn("/download/p6-res-missing", missing_html)

        hist_html = self.client.get("/history").get_data(as_text=True)
        self._assert_no_leaks(hist_html)
        self.assertIn("/download/p6-res-full", hist_html)
        self.assertNotIn("/download/p6-res-missing", hist_html)

        # Cross-user checks: switch to other_user
        self.client.get("/logout", follow_redirects=True)
        self._login("other@example.com", "OtherPass123!")

        for protected_url in (
            "/processing/p6-res-full",
            "/result/p6-res-full",
            "/download/p6-res-full",
            "/stream/p6-res-full",
            "/stream_original/p6-res-full",
            "/api/jobs/p6-res-full/status",
        ):
            r = self.client.get(protected_url)
            self.assertEqual(r.status_code, 403, f"Expected 403 for cross-user access to {protected_url}")

        # Empty history message check for user with zero jobs
        empty_hist_html = self.client.get("/history").get_data(as_text=True)
        self.assertIn("No Videos in Your History Yet", empty_hist_html)
        self.assertNotIn("owner_video.mp4", empty_hist_html)


if __name__ == "__main__":
    unittest.main()
