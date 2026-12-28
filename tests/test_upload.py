import io
import os
import unittest
from pathlib import Path
from app import create_app
from config import TestingConfig
from database.db import db
from models.user import User
from models.job import DubbingJob
from services.upload_service import VideoUploadService, ALLOWED_EXTENSIONS
from werkzeug.datastructures import FileStorage


class VideoUploadSubsystemTestCase(unittest.TestCase):
    """
    Comprehensive tests for the secure video upload subsystem:
    - Valid video upload (MP4, MOV, WEBM, MKV)
    - Invalid file extension rejection
    - Oversized file rejection
    - Missing or empty file rejection
    - Safe unique filename generation outside static/
    - Database record persistence and user association
    """

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

        # Create a test user
        self.user = User(username="uploader", email="uploader@test.com")
        self.user.set_password("SecurePass123!")
        db.session.add(self.user)
        db.session.commit()

        self.upload_folder = Path(self.app.config["UPLOAD_FOLDER"])
        self.upload_folder.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def _create_mock_video_file(self, filename="sample.mp4", content=b"fake video data header", content_type="video/mp4"):
        """Helper to create a FileStorage mock object."""
        return (io.BytesIO(content), filename, content_type)

    def test_upload_service_valid_video(self):
        """Test VideoUploadService successfully processes valid video files."""
        service = VideoUploadService(upload_folder=str(self.upload_folder), max_size_bytes=10 * 1024 * 1024)
        
        for ext in ["mp4", "mov", "webm", "mkv"]:
            file_data = io.BytesIO(b"MOCK_VIDEO_BINARY_STREAM_CONTENT_HEADER")
            file_storage = FileStorage(stream=file_data, filename=f"lecture_video.{ext}", content_type=f"video/{ext}")
            
            job, error = service.process_and_save(
                file=file_storage,
                user_id=self.user.id,
                source_accent="indian",
                target_language="hi"
            )

            self.assertIsNone(error)
            self.assertIsNotNone(job)
            self.assertEqual(job.original_filename, f"lecture_video.{ext}")
            self.assertTrue(job.stored_filename.endswith(f".{ext}"))
            self.assertNotEqual(job.stored_filename, f"lecture_video.{ext}")  # Stored filename must be randomized UUID
            self.assertEqual(job.user_id, self.user.id)
            self.assertEqual(job.target_language, "hi")
            self.assertEqual(job.status, "pending")

            # Check that file exists on disk outside static/
            self.assertTrue(os.path.exists(job.video_path))
            self.assertNotIn("static", job.video_path)

    def test_upload_service_invalid_extension(self):
        """Test VideoUploadService rejects non-video extensions (.exe, .pdf, .txt, .jpg)."""
        service = VideoUploadService(upload_folder=str(self.upload_folder))
        
        for bad_ext in ["exe", "pdf", "txt", "jpg", "sh", "py"]:
            file_data = io.BytesIO(b"MALICIOUS_OR_INVALID_FILE_CONTENT")
            file_storage = FileStorage(stream=file_data, filename=f"document.{bad_ext}", content_type="application/octet-stream")
            
            job, error = service.process_and_save(file=file_storage, user_id=self.user.id)
            self.assertIsNone(job)
            self.assertIsNotNone(error)
            self.assertIn("Invalid file format", error)

    def test_upload_service_oversized_file(self):
        """Test VideoUploadService rejects files exceeding max_size_bytes."""
        # 1 KB max size limit for test
        small_limit_bytes = 1024
        service = VideoUploadService(upload_folder=str(self.upload_folder), max_size_bytes=small_limit_bytes)
        
        # 5 KB file
        oversized_data = io.BytesIO(b"X" * (5 * 1024))
        file_storage = FileStorage(stream=oversized_data, filename="huge_video.mp4", content_type="video/mp4")
        
        job, error = service.process_and_save(file=file_storage, user_id=self.user.id)
        self.assertIsNone(job)
        self.assertIsNotNone(error)
        self.assertIn("exceeds the maximum allowed limit", error)

    def test_upload_service_missing_or_empty_file(self):
        """Test VideoUploadService rejects missing or empty files."""
        service = VideoUploadService(upload_folder=str(self.upload_folder))
        
        # None file
        job, error = service.process_and_save(file=None, user_id=self.user.id)
        self.assertIsNone(job)
        self.assertIn("No file was provided", error)

        # 0 bytes empty file
        empty_data = io.BytesIO(b"")
        file_storage = FileStorage(stream=empty_data, filename="empty.mp4", content_type="video/mp4")
        job, error = service.process_and_save(file=file_storage, user_id=self.user.id)
        self.assertIsNone(job)
        self.assertIn("empty", error)

    def test_api_upload_endpoint_valid(self):
        """Test POST /api/upload endpoint with valid video file."""
        data = {
            "video": (io.BytesIO(b"MOCK_MP4_VIDEO_BYTES_TEST"), "test_lecture.mp4", "video/mp4"),
            "source_accent": "indian",
            "target_language": "kn"
        }
        res = self.client.post("/api/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 201)
        json_data = res.get_json()
        self.assertTrue(json_data["success"])
        self.assertIn("job_id", json_data)
        self.assertEqual(json_data["original_filename"], "test_lecture.mp4")
        self.assertEqual(json_data["status"], "pending")

        # Verify DB entry
        job = db.session.get(DubbingJob, json_data["job_id"])
        self.assertIsNotNone(job)
        self.assertEqual(job.target_language, "kn")
        self.assertEqual(job.original_filename, "test_lecture.mp4")

    def test_api_upload_endpoint_invalid_extension(self):
        """Test POST /api/upload endpoint returns 400 for invalid extensions."""
        data = {
            "video": (io.BytesIO(b"SOME_TEXT_DATA"), "script.sh", "text/plain"),
            "target_language": "hi"
        }
        res = self.client.post("/api/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        json_data = res.get_json()
        self.assertFalse(json_data["success"])
        self.assertIn("Invalid file format", json_data["error"])

    def test_api_upload_endpoint_missing_file(self):
        """Test POST /api/upload endpoint returns 400 when video field is missing."""
        data = {
            "target_language": "hi"
        }
        res = self.client.post("/api/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        json_data = res.get_json()
        self.assertFalse(json_data["success"])
        self.assertIn("No file", json_data["error"])

    def test_html_form_upload_route(self):
        """Test POST /upload route handles web form submission."""
        data = {
            "video": (io.BytesIO(b"FORM_VIDEO_STREAM_BYTES"), "presentation.mp4", "video/mp4"),
            "source_accent": "british",
            "target_language": "hi"
        }
        res = self.client.post("/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 302)  # Redirects to job processing page
        self.assertTrue("/processing/" in res.headers["Location"] or "/jobs/" in res.headers["Location"])


if __name__ == "__main__":
    unittest.main()
