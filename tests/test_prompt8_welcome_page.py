"""Prompt 8 Standalone 3D Welcome Page Verification Suite."""

import os
import shutil
import tempfile
import unittest

from app import create_app
from config import TestingConfig
from database import db


FORBIDDEN_INTERNAL_PATTERNS = (
    "Faster-Whisper",
    "NLLB-200",
    "Wav2Lip",
    "WebRTC VAD",
    "Edge-TTS",
    "RTX 3050",
    "nvidia-smi",
    "CUDA",
    "cuDNN",
    "PyTorch",
    'href="#"',
    "Traceback (most recent call last)",
)


class Prompt8WelcomePageTestCase(unittest.TestCase):
    """Validates standalone 3D welcome page at '/' and preservation of '/home' and app routes."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="dubsync_p8_test_")
        self.app = create_app(TestingConfig)
        self.app.config["UPLOAD_FOLDER"] = os.path.join(self.tmp_dir, "uploads")
        self.app.config["OUTPUT_FOLDER"] = os.path.join(self.tmp_dir, "outputs")
        self.app.config["TEMP_FOLDER"] = os.path.join(self.tmp_dir, "temp")
        os.makedirs(self.app.config["UPLOAD_FOLDER"], exist_ok=True)
        os.makedirs(self.app.config["OUTPUT_FOLDER"], exist_ok=True)
        os.makedirs(self.app.config["TEMP_FOLDER"], exist_ok=True)
        self.client = self.app.test_client()

        with self.app.app_context():
            db.create_all()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_root_serves_standalone_3d_welcome_page(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        # Required welcome copy & CTA
        self.assertIn("Welcome to", html)
        self.assertIn("DubSync AI", html)
        self.assertIn("AI-Powered Video Dubbing", html)
        self.assertIn("Break language barriers. Bring every video closer to your audience.", html)
        self.assertIn("Transform English videos into Hindi and Kannada with automated video dubbing.", html)
        self.assertIn("Enter Website", html)
        self.assertIn("Skip Intro", html)

        # Target redirect hrefs point to /home
        self.assertIn('href="/home"', html)
        self.assertIn('data-home-url="/home"', html)

        # Existing brand logo & isolated CSS/JS assets
        self.assertIn("/static/images/logo.svg", html)
        self.assertIn("/static/images/logo.png", html)
        self.assertIn("/static/css/welcome_3d.css", html)
        self.assertIn("/static/js/welcome_3d.js", html)
        self.assertIn('id="welcome3dCanvas"', html)

        # Strictly standalone: must NOT load shared app shell or global style.css/main.js
        self.assertNotIn("/static/css/style.css", html)
        self.assertNotIn("/static/js/main.js", html)
        self.assertNotIn('id="mainNavbar"', html)

        for pattern in FORBIDDEN_INTERNAL_PATTERNS:
            self.assertNotIn(pattern, html, f"Forbidden internal detail leaked on welcome page: {pattern}")

    def test_02_home_route_preserves_existing_landing_page(self):
        resp = self.client.get("/home")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        # Existing Prompt 6 home page markers intact
        self.assertIn("Your Videos.", html)
        self.assertIn("Your Language.", html)
        self.assertIn("/static/css/style.css", html)
        self.assertIn("/static/js/main.js", html)
        self.assertNotIn("/static/js/welcome_3d.js", html)

    def test_03_welcome_static_assets_accessible_and_clean(self):
        css_resp = self.client.get("/static/css/welcome_3d.css")
        self.assertEqual(css_resp.status_code, 200)
        css_text = css_resp.get_data(as_text=True)
        self.assertIn(".welcome-exiting", css_text)
        self.assertIn("prefers-reduced-motion", css_text)

        js_resp = self.client.get("/static/js/welcome_3d.js")
        self.assertEqual(js_resp.status_code, 200)
        js_text = js_resp.get_data(as_text=True)
        self.assertIn("__WELCOME_3D_STATE__", js_text)
        self.assertIn("webgl-threejs", js_text)
        self.assertIn("canvas2d-fallback", js_text)

        svg_resp = self.client.get("/static/images/logo.svg")
        self.assertEqual(svg_resp.status_code, 200)

    def test_04_existing_navigation_routes_remain_intact(self):
        for route in ("/home", "/about", "/articles", "/login", "/register", "/upload", "/new"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Expected 200 on {route}")

        # Auth-gated routes redirect cleanly to /login rather than erroring
        for protected in ("/history", "/dashboard"):
            resp = self.client.get(protected, follow_redirects=False)
            self.assertIn(resp.status_code, (301, 302), f"Expected auth redirect on {protected}")


if __name__ == "__main__":
    unittest.main()
