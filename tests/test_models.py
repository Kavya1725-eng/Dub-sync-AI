import unittest
from app import create_app
from config import TestingConfig
from database import db
from models.user import User
from models.job import DubbingJob, JobStepLog


class ModelsTestCase(unittest.TestCase):
    """Test User and DubbingJob SQLAlchemy models."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_user_password_hashing(self):
        """Test password hashing and verification."""
        user = User(username="testuser", email="test@example.com")
        user.set_password("SuperSecret123")
        db.session.add(user)
        db.session.commit()

        self.assertNotEqual(user.password_hash, "SuperSecret123")
        self.assertTrue(user.check_password("SuperSecret123"))
        self.assertFalse(user.check_password("WrongPassword"))

    def test_user_job_relationship(self):
        """Test user ownership of dubbing jobs and cascade."""
        user = User(username="dubber", email="dubber@example.com")
        user.set_password("pass123")
        db.session.add(user)
        db.session.commit()

        job = DubbingJob(
            user_id=user.id,
            original_filename="sample_english.mp4",
            stored_filename="uuid_sample.mp4",
            video_path="uploads/uuid_sample.mp4",
            source_language="en",
            source_accent="indian",
            target_language="hi",
            status="pending"
        )
        db.session.add(job)
        db.session.commit()

        self.assertEqual(user.jobs.count(), 1)
        self.assertEqual(job.owner.username, "dubber")

    def test_job_progress_update(self):
        """Test job status and progress transition method."""
        job = DubbingJob(
            original_filename="lecture.mp4",
            stored_filename="lecture_uuid.mp4",
            video_path="uploads/lecture_uuid.mp4",
            source_language="en",
            source_accent="british",
            target_language="kn"
        )
        db.session.add(job)
        db.session.commit()

        self.assertEqual(job.status, "pending")
        self.assertEqual(job.progress, 0)

        job.update_progress("extracting_audio", 15, "Extracting audio track")
        self.assertEqual(job.status, "extracting_audio")
        self.assertEqual(job.progress, 15)
        self.assertEqual(job.current_step, "Extracting audio track")


if __name__ == "__main__":
    unittest.main()
