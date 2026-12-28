"""
DubSync AI - Unit and Integration Tests for Production-Grade URL Video Ingestion
Module: tests/test_url_video_service.py
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

from services.url_video_service import (
    URLVideoService,
    SSRFValidator,
    BaseURLAdapter,
    DirectVideoAdapter,
    YouTubeAdapter,
    InstagramAdapter,
    FacebookAdapter,
    URLVideoMetadata,
    SSRFSecurityError,
    UnsupportedURLError,
    VideoDownloadError,
    VideoSizeLimitExceededError,
    VideoDurationExceededError,
    CorruptedDownloadedVideoError,
)


def create_dummy_video(file_path: Path, duration_sec: float = 2.0, fps: float = 25.0, width: int = 320, height: int = 240):
    """Creates a real playable dummy MP4 video file using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(file_path), fourcc, fps, (width, height))
    total_frames = int(duration_sec * fps)
    for _ in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        out.write(frame)
    out.release()


class URLVideoServiceTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.service = URLVideoService(target_folder=self.temp_dir)
        self.service.max_size_bytes = 10 * 1024 * 1024  # 10 MB for testing
        self.service.max_duration_sec = 60.0  # 60s for testing

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # --------------------------------------------------------------------------
    # 1. SSRF and URL Scheme Validation
    # --------------------------------------------------------------------------

    def test_ssrf_blocks_localhost_and_loopback(self):
        """Rejects localhost and 127.0.0.1 loopback URLs."""
        for bad_url in [
            "http://localhost/video.mp4",
            "http://127.0.0.1:5000/video.mp4",
            "https://localhost:8080/clip.mp4",
            "http://127.0.0.2/video.mp4",
        ]:
            with self.assertRaises(SSRFSecurityError):
                SSRFValidator.validate_url(bad_url)

    def test_ssrf_blocks_private_rfc1918_ips(self):
        """Rejects 10.x.x.x, 172.16.x.x, and 192.168.x.x addresses."""
        for bad_url in [
            "http://10.0.0.1/video.mp4",
            "http://192.168.1.100/test.mp4",
            "http://172.16.0.5:8000/video.mp4",
        ]:
            with self.assertRaises(SSRFSecurityError):
                SSRFValidator.validate_url(bad_url)

    def test_ssrf_blocks_cloud_metadata_ips(self):
        """Rejects AWS/GCP/Azure link-local cloud metadata endpoints (169.254.169.254)."""
        for bad_url in [
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://169.254.1.1/video.mp4",
        ]:
            with self.assertRaises(SSRFSecurityError):
                SSRFValidator.validate_url(bad_url)

    def test_unsupported_schemes_rejected(self):
        """Rejects non-HTTP/HTTPS schemes (file://, ftp://, gopher://)."""
        for bad_url in [
            "file:///etc/passwd",
            "file:///C:/Windows/System32/cmd.exe",
            "ftp://files.example.com/video.mp4",
            "gopher://example.com/item",
        ]:
            with self.assertRaises(UnsupportedURLError):
                SSRFValidator.validate_url(bad_url)

    def test_valid_http_https_urls_accepted(self):
        """Accepts valid public HTTP and HTTPS URLs."""
        valid_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://www.instagram.com/reel/C1234567890/",
            "https://www.facebook.com/watch/?v=1234567890",
            "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4",
        ]
        for url in valid_urls:
            validated = SSRFValidator.validate_url(url)
            self.assertEqual(validated, url)

    # --------------------------------------------------------------------------
    # 2. Provider Adapter Resolution
    # --------------------------------------------------------------------------

    def test_adapter_resolution_order(self):
        """Resolves the correct adapter based on URL domain."""
        yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        ig_url = "https://www.instagram.com/reel/C1234567890/"
        fb_url = "https://www.facebook.com/watch/?v=1234567890"
        direct_url = "https://example.com/video.mp4"

        self.assertIsInstance(self.service._resolve_adapter(yt_url), YouTubeAdapter)
        self.assertIsInstance(self.service._resolve_adapter(ig_url), InstagramAdapter)
        self.assertIsInstance(self.service._resolve_adapter(fb_url), FacebookAdapter)
        self.assertIsInstance(self.service._resolve_adapter(direct_url), DirectVideoAdapter)

    # --------------------------------------------------------------------------
    # 3. Direct Video Adapter
    # --------------------------------------------------------------------------

    def test_direct_video_download_success(self):
        """Simulates successful streaming download of a valid direct MP4."""
        dummy_video_path = self.temp_dir / "source_sample.mp4"
        create_dummy_video(dummy_video_path, duration_sec=3.0, fps=25.0)

        with open(dummy_video_path, "rb") as f:
            mock_video_bytes = f.read()

        # Mock requests.get to return dummy video content
        with patch("services.url_video_service.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.headers = {"Content-Length": str(len(mock_video_bytes)), "Content-Type": "video/mp4"}
            mock_resp.iter_content = MagicMock(return_value=[mock_video_bytes])
            mock_resp.__enter__.return_value = mock_resp
            mock_get.return_value = mock_resp

            direct_url = "https://cdn.example.com/videos/lecture_demo.mp4"
            meta = self.service.download_video(direct_url)

            self.assertIsNotNone(meta)
            self.assertEqual(meta.provider, "direct")
            self.assertTrue(os.path.exists(meta.downloaded_path))
            self.assertGreater(meta.duration_seconds, 2.0)
            self.assertEqual(meta.resolution, (320, 240))
            self.assertEqual(meta.fps, 25.0)

    def test_direct_video_oversized_rejected(self):
        """Rejects downloads exceeding MAX_URL_VIDEO_SIZE_MB."""
        with patch("services.url_video_service.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            # 20 MB when limit is 10 MB
            mock_resp.headers = {"Content-Length": str(20 * 1024 * 1024), "Content-Type": "video/mp4"}
            mock_resp.iter_content = MagicMock(return_value=[b"chunk" * 1000])
            mock_resp.__enter__.return_value = mock_resp
            mock_get.return_value = mock_resp

            with self.assertRaises(VideoSizeLimitExceededError):
                self.service.download_video("https://cdn.example.com/huge.mp4")

    def test_direct_video_duration_exceeded_rejected(self):
        """Rejects downloads exceeding MAX_URL_VIDEO_DURATION_SECONDS."""
        long_video_path = self.temp_dir / "long_sample.mp4"
        # 70 seconds when limit is 60s
        create_dummy_video(long_video_path, duration_sec=70.0, fps=10.0, width=160, height=120)

        with open(long_video_path, "rb") as f:
            mock_video_bytes = f.read()

        with patch("services.url_video_service.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.headers = {"Content-Length": str(len(mock_video_bytes)), "Content-Type": "video/mp4"}
            mock_resp.iter_content = MagicMock(return_value=[mock_video_bytes])
            mock_resp.__enter__.return_value = mock_resp
            mock_get.return_value = mock_resp

            with self.assertRaises(VideoDurationExceededError):
                self.service.download_video("https://cdn.example.com/too_long.mp4")

    def test_direct_video_corrupted_file_cleanup(self):
        """Cleans up corrupted/non-video files and raises CorruptedDownloadedVideoError."""
        corrupted_bytes = b"NOT_A_VALID_MP4_HEADER_RANDOM_TEXT"

        with patch("services.url_video_service.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.headers = {"Content-Length": str(len(corrupted_bytes)), "Content-Type": "video/mp4"}
            mock_resp.iter_content = MagicMock(return_value=[corrupted_bytes])
            mock_resp.__enter__.return_value = mock_resp
            mock_get.return_value = mock_resp

            with self.assertRaises(CorruptedDownloadedVideoError):
                self.service.download_video("https://cdn.example.com/corrupt.mp4")

            # Check no leftover files in target folder
            remaining = list(self.temp_dir.glob("*.mp4"))
            self.assertEqual(len(remaining), 0)

    # --------------------------------------------------------------------------
    # 4. Social Media Adapter Behavior (YouTube, Instagram, Facebook)
    # --------------------------------------------------------------------------

    def test_youtube_adapter_inspect(self):
        """Tests YouTube metadata extraction via adapter."""
        adapter = YouTubeAdapter()
        mock_info = {
            "title": "Quantum Physics Explained",
            "duration": 45.0,
            "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/0.jpg",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "ext": "mp4"
        }

        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            instance = MagicMock()
            instance.extract_info.return_value = mock_info
            mock_ydl.return_value.__enter__.return_value = instance

            meta = adapter.inspect_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            self.assertEqual(meta.provider, "youtube")
            self.assertEqual(meta.title, "Quantum Physics Explained")
            self.assertEqual(meta.duration_seconds, 45.0)

    def test_instagram_adapter_inspect(self):
        """Tests Instagram reel inspection via adapter."""
        adapter = InstagramAdapter()
        mock_info = {
            "title": "Instagram Reel Demo",
            "duration": 15.0,
            "thumbnail": "https://instagram.com/thumb.jpg",
            "width": 720,
            "height": 1280,
            "fps": 30.0,
            "ext": "mp4"
        }

        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            instance = MagicMock()
            instance.extract_info.return_value = mock_info
            mock_ydl.return_value.__enter__.return_value = instance

            meta = adapter.inspect_url("https://www.instagram.com/reel/C1234567890/")
            self.assertEqual(meta.provider, "instagram")
            self.assertEqual(meta.duration_seconds, 15.0)

    def test_facebook_adapter_inspect(self):
        """Tests Facebook video inspection via adapter."""
        adapter = FacebookAdapter()
        mock_info = {
            "title": "Facebook Video Clip",
            "duration": 22.0,
            "thumbnail": "https://facebook.com/thumb.jpg",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "ext": "mp4"
        }

        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            instance = MagicMock()
            instance.extract_info.return_value = mock_info
            mock_ydl.return_value.__enter__.return_value = instance

            meta = adapter.inspect_url("https://www.facebook.com/watch/?v=1234567890")
            self.assertEqual(meta.provider, "facebook")
            self.assertEqual(meta.duration_seconds, 22.0)

    def test_private_or_restricted_url_graceful_error(self):
        """Tests that private or login-walled URLs return graceful errors."""
        adapter = YouTubeAdapter()

        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            instance = MagicMock()
            instance.extract_info.side_effect = Exception("Private video. Sign in if you've been granted access.")
            mock_ydl.return_value.__enter__.return_value = instance

            with self.assertRaises(VideoDownloadError) as ctx:
                adapter.inspect_url("https://www.youtube.com/watch?v=PRIVATE_VIDEO")
            self.assertIn("is private", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
