import io
import unittest
from app import create_app
from config import TestingConfig
from database import db
from models.user import User


class RoutesTestCase(unittest.TestCase):
    """Test web page routes, authentication flows, and API endpoints."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_home_page_loads(self):
        """Verify home page loads with 200 OK and expected title."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Lip-Sync", response.data)
        self.assertIn(b"DubSync AI", response.data)

    def test_about_page_loads(self):
        """Verify about page loads with 200 OK."""
        response = self.client.get("/about")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Technology Stack", response.data)

    def test_upload_studio_page_loads(self):
        """Verify upload studio loads with 200 OK."""
        response = self.client.get("/upload")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"SyncStudio", response.data)

    def test_history_page_loads(self):
        """Verify history page redirects unauthenticated and loads 200 OK when authenticated."""
        # Unauthenticated redirect
        anon_resp = self.client.get("/history")
        self.assertEqual(anon_resp.status_code, 302)

        # Authenticate
        self.client.post("/register", data={
            "username": "hist_user",
            "email": "hist@test.com",
            "password": "Password123!",
            "confirm_password": "Password123!"
        }, follow_redirects=True)
        self.client.post("/login", data={
            "email": "hist@test.com",
            "password": "Password123!"
        }, follow_redirects=True)

        response = self.client.get("/history")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Dubbing History", response.data)

    def test_user_registration_and_login_flow(self):
        """Test registration, redirection, and login authentication."""
        # 1. Register
        reg_response = self.client.post("/register", data={
            "username": "vtu_student",
            "email": "student@vtu.ac.in",
            "password": "Password123!",
            "confirm_password": "Password123!"
        }, follow_redirects=True)
        self.assertEqual(reg_response.status_code, 200)
        self.assertIn(b"Account created successfully", reg_response.data)

        # 2. Login
        login_response = self.client.post("/login", data={
            "email": "student@vtu.ac.in",
            "password": "Password123!"
        }, follow_redirects=True)
        self.assertEqual(login_response.status_code, 200)
        self.assertIn(b"Welcome", login_response.data)
        self.assertIn(b"vtu_student", login_response.data)

    def test_api_upload_validation(self):
        """Test API job submission error handling for missing file and URL."""
        response = self.client.post("/api/jobs", data={})
        self.assertEqual(response.status_code, 400)
        json_data = response.get_json()
        self.assertFalse(json_data["success"])
        self.assertIn("Please provide either a video file upload or a video URL", json_data["error"])

    def test_api_upload_invalid_language(self):
        """Test API job submission validation for unsupported languages."""
        dummy_video = (io.BytesIO(b"dummy video data"), "test.mp4")
        response = self.client.post("/api/jobs", data={
            "video": dummy_video,
            "source_language": "fr",  # Invalid (only 'en' supported)
            "source_accent": "indian",
            "target_language": "hi"
        })
        self.assertEqual(response.status_code, 400)
        json_data = response.get_json()
        self.assertFalse(json_data["success"])
        self.assertIn("Only English ('en') source video is supported", json_data["error"])

    def test_api_upload_invalid_url(self):
        """Test API job submission with invalid video URL."""
        response = self.client.post("/api/jobs", data={
            "video_url": "not-a-valid-url",
            "source_language": "en",
            "source_accent": "indian",
            "target_language": "hi"
        })
        self.assertEqual(response.status_code, 400)
        json_data = response.get_json()
        self.assertFalse(json_data["success"])
        self.assertIn("Invalid video URL", json_data["error"])


if __name__ == "__main__":
    unittest.main()
