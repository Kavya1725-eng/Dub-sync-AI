import unittest
from app import create_app
from config import TestingConfig
from database import db


class AppTestCase(unittest.TestCase):
    """Test Flask application factory and core configurations."""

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

    def test_app_is_testing(self):
        """Verify testing configuration is active."""
        self.assertTrue(self.app.config["TESTING"])

    def test_404_error_page(self):
        """Verify 404 handler returns correct status code and template."""
        response = self.client.get("/non-existent-endpoint-12345")
        self.assertEqual(response.status_code, 404)
        self.assertIn(b"404", response.data)
        self.assertIn(b"Page Not Found", response.data)


if __name__ == "__main__":
    unittest.main()
