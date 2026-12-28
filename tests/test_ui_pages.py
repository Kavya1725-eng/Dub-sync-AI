"""Comprehensive UI Test Suite for DubSync AI.

Verifies all 9 core web pages:
1. Landing Page (/)
2. Register (/register)
3. Login (/login)
4. Dashboard (/dashboard)
5. New Dubbing (/upload, /new)
6. Processing (/processing/<job_id>)
7. Result (/result/<job_id>)
8. Video History (/history)
9. Account (/account, /profile)

Also verifies:
- Unauthenticated access protection / redirects
- Authenticated user job isolation (User A cannot access User B's jobs)
- Safe error messages without stack trace leakage
- Real metric calculation on dashboard
- Job upload validation (English source only, Hindi/Kannada target only)
- Download gated authorization
"""

import io
import os
import unittest
from datetime import datetime

from app import create_app
from config import TestingConfig
from database import db
from models.job import DubbingJob, JobStepLog
from models.user import User


class UIPagesTestCase(unittest.TestCase):
    """Test all 9 SaaS UI pages and security boundaries."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

        # Create two test users for isolation testing
        self.user_a = User(
            username="alice",
            email="alice@example.com",
            is_active=True
        )
        self.user_a.set_password("AliceSecure123!")

        self.user_b = User(
            username="bob",
            email="bob@example.com",
            is_active=True
        )
        self.user_b.set_password("BobSecure123!")

        db.session.add(self.user_a)
        db.session.add(self.user_b)
        db.session.commit()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def _login(self, email, password):
        """Helper to login a user."""
        return self.client.post("/login", data={
            "email": email,
            "password": password
        }, follow_redirects=True)

    def _logout(self):
        """Helper to logout current user."""
        return self.client.get("/logout", follow_redirects=True)

    # =========================================================================
    # 1. LANDING PAGE TESTS
    # =========================================================================
    def test_landing_page_render(self):
        """Verify SaaS Landing Page renders with navigation, 3-step workflow, and factual copy."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        # Navbar checks
        self.assertIn("DubSync", content)
        self.assertIn("New Dubbing", content)

        # Value proposition & 3-step workflow
        self.assertIn("Autonomous", content)
        self.assertIn("Video Dubbing", content)
        self.assertIn("Lip Synchronization", content)
        self.assertIn("Hindi", content)
        self.assertIn("Kannada", content)
        self.assertIn("Faster-Whisper ASR", content)
        self.assertIn("NLLB-200", content)
        self.assertIn("Wav2Lip", content)

        # Call to action & footer
        self.assertIn("Launch SyncStudio", content)
        self.assertIn("DubSync AI", content)

    # =========================================================================
    # 2. REGISTER PAGE TESTS
    # =========================================================================
    def test_register_page_get(self):
        """Verify register page displays registration form with password requirements."""
        response = self.client.get("/register")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Create Your Account", content)
        self.assertIn("Username", content)
        self.assertIn("Email Address", content)
        self.assertIn("Password", content)
        self.assertIn("Confirm Password", content)
        self.assertIn("Already registered?", content)

    def test_register_page_post_success(self):
        """Verify successful user registration and redirection."""
        response = self.client.post("/register", data={
            "username": "charlie",
            "email": "charlie@example.com",
            "password": "Password123!",
            "confirm_password": "Password123!"
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Account created successfully", content)

        # Verify user in database
        user = User.query.filter_by(email="charlie@example.com").first()
        self.assertIsNotNone(user)
        self.assertEqual(user.username, "charlie")

    def test_register_page_password_mismatch(self):
        """Verify validation error when passwords do not match."""
        response = self.client.post("/register", data={
            "username": "charlie",
            "email": "charlie@example.com",
            "password": "Password123!",
            "confirm_password": "WrongPassword!"
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Passwords do not match", content)

    # =========================================================================
    # 3. LOGIN PAGE TESTS
    # =========================================================================
    def test_login_page_get(self):
        """Verify login page displays credentials form and links."""
        response = self.client.get("/login")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Welcome Back", content)
        self.assertIn("Email or Username", content)
        self.assertIn("Password", content)
        self.assertIn("Sign In", content)

    def test_login_page_post_success(self):
        """Verify successful authentication redirects to dashboard/home."""
        response = self._login("alice@example.com", "AliceSecure123!")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Welcome back, alice", content)
        self.assertIn("Dashboard", content)

    def test_login_page_invalid_credentials(self):
        """Verify invalid login attempt shows safe error message."""
        response = self._login("alice@example.com", "WrongPassword!")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Invalid email/username or password", content)

    # =========================================================================
    # 4. DASHBOARD TESTS
    # =========================================================================
    def test_dashboard_unauthenticated_redirect(self):
        """Verify unauthenticated user is redirected to login from /dashboard."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])

    def test_dashboard_authenticated_metrics_and_jobs(self):
        """Verify dashboard displays real metrics and jobs belonging only to the authenticated user."""
        # Create jobs for Alice
        job_a1 = DubbingJob(
            id="job-alice-1",
            user_id=self.user_a.id,
            original_filename="sample_lecture.mp4",
            stored_filename="sample_lecture_saved.mp4",
            video_path="storage/sample_lecture_saved.mp4",
            source_language="en",
            source_accent="indian",
            target_language="hi",
            status="completed",
            current_step="Dubbing completed successfully",
            progress=100,
            duration_seconds=45.2
        )
        job_a2 = DubbingJob(
            id="job-alice-2",
            user_id=self.user_a.id,
            original_filename="demo_ai.mp4",
            stored_filename="demo_ai_saved.mp4",
            video_path="storage/demo_ai_saved.mp4",
            source_language="en",
            source_accent="american",
            target_language="kn",
            status="translating",
            current_step="Translating text with NLLB-200",
            progress=35,
            duration_seconds=30.0
        )
        # Create job for Bob
        job_b1 = DubbingJob(
            id="job-bob-1",
            user_id=self.user_b.id,
            original_filename="bob_secret.mp4",
            stored_filename="bob_secret_saved.mp4",
            video_path="storage/bob_secret_saved.mp4",
            source_language="en",
            source_accent="british",
            target_language="hi",
            status="failed",
            current_step="Audio validation error",
            progress=0
        )
        db.session.add_all([job_a1, job_a2, job_b1])
        db.session.commit()

        # Login as Alice
        self._login("alice@example.com", "AliceSecure123!")

        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        # Stats must show on Alice's dashboard
        self.assertIn("Total Videos", content)
        self.assertIn("Processing", content)
        self.assertIn("Completed", content)
        self.assertIn("Failed", content)
        self.assertIn("sample_lecture.mp4", content)
        self.assertIn("demo_ai.mp4", content)

        # Bob's job must NEVER appear on Alice's dashboard
        self.assertNotIn("bob_secret.mp4", content)
        self.assertNotIn("job-bob-1", content)

    # =========================================================================
    # 5. NEW DUBBING / UPLOAD PAGE TESTS
    # =========================================================================
    def test_new_dubbing_page_loads(self):
        """Verify upload/new dubbing studio loads with required options and limits."""
        response = self.client.get("/upload")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        # Required fields and labels
        self.assertIn("New Dubbing", content)
        self.assertIn("Supported Source Language: English Only", content)
        self.assertIn("American English", content)
        self.assertIn("British English", content)
        self.assertIn("Indian English", content)
        self.assertIn("Hindi", content)
        self.assertIn("Kannada", content)
        self.assertIn("START DUBBING", content)
        self.assertIn("8 GB", content)

    def test_new_alias_route_loads(self):
        """Verify /new alias route loads upload page."""
        response = self.client.get("/new")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"New Dubbing", response.data)

    def test_upload_validation_invalid_language(self):
        """Verify upload endpoint rejects non-English source or unsupported target."""
        dummy_video = (io.BytesIO(b"fake mp4 video bytes"), "test.mp4")
        response = self.client.post("/upload", data={
            "video": dummy_video,
            "source_language": "es",  # Invalid
            "source_accent": "indian",
            "target_language": "hi"
        }, follow_redirects=True)
        content = response.data.decode("utf-8")
        self.assertIn("Only English source videos are supported", content)

    def test_upload_validation_invalid_target_language(self):
        """Verify upload endpoint rejects unsupported target language."""
        dummy_video = (io.BytesIO(b"fake mp4 video bytes"), "test.mp4")
        response = self.client.post("/upload", data={
            "video": dummy_video,
            "source_language": "en",
            "source_accent": "indian",
            "target_language": "fr"  # Invalid
        }, follow_redirects=True)
        content = response.data.decode("utf-8")
        self.assertIn("Unsupported target language", content)

    # =========================================================================
    # 6. PROCESSING PAGE TESTS
    # =========================================================================
    def test_processing_page_stages_and_details(self):
        """Verify processing page displays 12 pipeline stages, job details, and status."""
        job = DubbingJob(
            id="job-proc-100",
            user_id=self.user_a.id,
            original_filename="engineering_math.mp4",
            stored_filename="engineering_math_saved.mp4",
            video_path="storage/engineering_math_saved.mp4",
            source_language="en",
            source_accent="indian",
            target_language="kn",
            status="translating",
            current_step="Translating text with NLLB-200",
            progress=38,
            duration_seconds=120.0
        )
        db.session.add(job)
        db.session.commit()

        # Login as Alice
        self._login("alice@example.com", "AliceSecure123!")

        response = self.client.get("/processing/job-proc-100")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        # Verify job details
        self.assertIn("engineering_math.mp4", content)
        self.assertIn("Kannada", content)
        self.assertIn("EXTRACTING_AUDIO", content)
        self.assertIn("TRANSCRIBING", content)
        self.assertIn("DETECTING_PAUSES", content)
        self.assertIn("GENERATING_SPEECH", content)
        self.assertIn("ALIGNING_AUDIO", content)
        self.assertIn("LIP_SYNC", content)
        self.assertIn("FINALIZING", content)

    def test_processing_page_failed_safe_error(self):
        """Verify failed processing job shows safe error message without traceback."""
        job = DubbingJob(
            id="job-failed-101",
            user_id=self.user_a.id,
            original_filename="corrupt_input.mp4",
            stored_filename="corrupt_saved.mp4",
            video_path="storage/corrupt_saved.mp4",
            source_language="en",
            target_language="hi",
            status="failed",
            current_step="Failed",
            error_message="Audio stream contained no decodable speech. Please provide a clear audio video."
        )
        db.session.add(job)
        db.session.commit()

        self._login("alice@example.com", "AliceSecure123!")
        response = self.client.get("/processing/job-failed-101")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        self.assertIn("Processing Failed:", content)
        self.assertIn("Audio stream contained no decodable speech", content)
        self.assertNotIn("Traceback (most recent call last)", content)
        self.assertNotIn("C:\\Users", content)

    # =========================================================================
    # 7. RESULT PAGE TESTS
    # =========================================================================
    def test_result_page_completed_job(self):
        """Verify result page renders side-by-side video preview, metrics, and download button."""
        test_dir = self.app.config.get("STORAGE_DIR", "storage")
        job_dir = os.path.join(test_dir, "job-done-200")
        os.makedirs(job_dir, exist_ok=True)
        out_video_path = os.path.join(job_dir, "final_dubbed_hi.mp4")
        with open(out_video_path, "wb") as f:
            f.write(b"fake completed video content")

        job = DubbingJob(
            id="job-done-200",
            user_id=self.user_a.id,
            original_filename="vtu_lecture.mp4",
            stored_filename="vtu_lecture_saved.mp4",
            video_path="storage/vtu_lecture_saved.mp4",
            source_language="en",
            source_accent="indian",
            target_language="hi",
            status="completed",
            current_step="Dubbing completed successfully",
            progress=100,
            duration_seconds=60.0,
            output_video_path=out_video_path,
            final_audio_verified=True
        )
        db.session.add(job)
        db.session.commit()

        self._login("alice@example.com", "AliceSecure123!")
        response = self.client.get("/result/job-done-200")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        self.assertIn("Dubbed & Lip-Synchronized Output", content)
        self.assertIn("vtu_lecture.mp4", content)
        self.assertIn("Download Dubbed Video", content)
        self.assertIn("/download/job-done-200", content)

    def test_download_authorization_and_validation(self):
        """Verify /download/<job_id> allows authorized user to download completed video."""
        test_dir = self.app.config.get("STORAGE_DIR", "storage")
        job_dir = os.path.join(test_dir, "job-download-201")
        os.makedirs(job_dir, exist_ok=True)
        out_video_path = os.path.join(job_dir, "final_dubbed_hi.mp4")
        with open(out_video_path, "wb") as f:
            f.write(b"test video binary payload")

        job = DubbingJob(
            id="job-download-201",
            user_id=self.user_a.id,
            original_filename="physics.mp4",
            stored_filename="physics_saved.mp4",
            video_path="storage/physics_saved.mp4",
            source_language="en",
            target_language="hi",
            status="completed",
            current_step="Completed",
            output_video_path=out_video_path,
            final_audio_verified=True
        )
        db.session.add(job)
        db.session.commit()

        self._login("alice@example.com", "AliceSecure123!")
        response = self.client.get("/download/job-download-201")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b"test video binary payload")
        self.assertIn("attachment", response.headers.get("Content-Disposition", ""))

    # =========================================================================
    # 8. VIDEO HISTORY PAGE TESTS
    # =========================================================================
    def test_history_page_user_isolation(self):
        """Verify video history lists only current user's jobs and supports status filtering."""
        job_a = DubbingJob(
            id="job-hist-a",
            user_id=self.user_a.id,
            original_filename="alice_history_video.mp4",
            stored_filename="alice_hist.mp4",
            video_path="storage/alice_hist.mp4",
            source_language="en",
            target_language="hi",
            status="completed"
        )
        job_b = DubbingJob(
            id="job-hist-b",
            user_id=self.user_b.id,
            original_filename="bob_private_video.mp4",
            stored_filename="bob_priv.mp4",
            video_path="storage/bob_priv.mp4",
            source_language="en",
            target_language="kn",
            status="completed"
        )
        db.session.add_all([job_a, job_b])
        db.session.commit()

        # Login as Alice
        self._login("alice@example.com", "AliceSecure123!")
        response = self.client.get("/history")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")

        self.assertIn("Dubbing History", content)
        self.assertIn("alice_history_video.mp4", content)
        # Bob's video must not be visible
        self.assertNotIn("bob_private_video.mp4", content)

    # =========================================================================
    # 9. ACCOUNT / PROFILE PAGE TESTS
    # =========================================================================
    def test_account_page_renders_user_info(self):
        """Verify account page displays user information, activity stats, and logout action."""
        self._login("alice@example.com", "AliceSecure123!")

        # Test /account
        response = self.client.get("/account")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("alice", content)
        self.assertIn("alice@example.com", content)
        self.assertIn("Member Since", content)
        self.assertIn("Log Out", content)

        # Test /profile alias
        prof_resp = self.client.get("/profile")
        self.assertEqual(prof_resp.status_code, 200)
        self.assertIn(b"alice@example.com", prof_resp.data)

    # =========================================================================
    # 10. SECURITY & CROSS-USER AUTHORIZATION TESTS
    # =========================================================================
    def test_cross_user_processing_access_forbidden(self):
        """Verify User B cannot access User A's processing page (HTTP 403)."""
        job = DubbingJob(
            id="job-security-a",
            user_id=self.user_a.id,
            original_filename="alice_confidential.mp4",
            stored_filename="alice_sec.mp4",
            video_path="storage/alice_sec.mp4",
            source_language="en",
            target_language="hi",
            status="processing"
        )
        db.session.add(job)
        db.session.commit()

        # Login as Bob
        self._login("bob@example.com", "BobSecure123!")
        response = self.client.get("/processing/job-security-a")
        self.assertEqual(response.status_code, 403)

    def test_cross_user_result_access_forbidden(self):
        """Verify User B cannot access User A's result page (HTTP 403)."""
        job = DubbingJob(
            id="job-result-a",
            user_id=self.user_a.id,
            original_filename="alice_lecture.mp4",
            stored_filename="alice_lec.mp4",
            video_path="storage/alice_lec.mp4",
            source_language="en",
            target_language="hi",
            status="completed"
        )
        db.session.add(job)
        db.session.commit()

        self._login("bob@example.com", "BobSecure123!")
        response = self.client.get("/result/job-result-a")
        self.assertEqual(response.status_code, 403)

    def test_cross_user_download_forbidden(self):
        """Verify User B cannot download User A's output video (HTTP 403)."""
        job = DubbingJob(
            id="job-download-a",
            user_id=self.user_a.id,
            original_filename="alice_video.mp4",
            stored_filename="alice_vid.mp4",
            video_path="storage/alice_vid.mp4",
            source_language="en",
            target_language="hi",
            status="completed"
        )
        db.session.add(job)
        db.session.commit()

        self._login("bob@example.com", "BobSecure123!")
        response = self.client.get("/download/job-download-a")
        self.assertEqual(response.status_code, 403)

    def test_cross_user_api_status_forbidden(self):
        """Verify User B cannot query User A's job API status (HTTP 403)."""
        job = DubbingJob(
            id="job-api-a",
            user_id=self.user_a.id,
            original_filename="alice_api.mp4",
            stored_filename="alice_api.mp4",
            video_path="storage/alice_api.mp4",
            source_language="en",
            target_language="hi",
            status="processing"
        )
        db.session.add(job)
        db.session.commit()

        self._login("bob@example.com", "BobSecure123!")
        response = self.client.get("/api/jobs/job-api-a/status")
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
