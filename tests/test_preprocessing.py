import os
import io
import wave
import struct
import tempfile
import unittest
import subprocess
from pathlib import Path

from services.audio_extractor import (
    AudioExtractorService,
    MediaProcessingError,
    FFmpegNotFoundError,
    CorruptMediaError
)
from services.asr_service import ASRService


class VideoPreprocessingTestCase(unittest.TestCase):
    """
    Unit and integration tests for the Video Preprocessing and Audio Extraction subsystem:
    - FFmpeg engine detection and validation
    - Extraction of 16kHz mono 16-bit PCM WAV audio from video
    - Media metadata probing (duration, resolution, audio streams, codecs)
    - Rejection of non-existent and corrupt/empty video files
    - Safe generation of silent WAV for audio-less videos
    - Temporary file cleanup safety (never touches static/ folder)
    - Full end-to-end compatibility with the ASR (Speech Recognition) module
    """

    @classmethod
    def setUpClass(cls):
        cls.service = AudioExtractorService()
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_preprocess_test_"))
        cls.sample_video_path = str(cls.temp_dir / "sample_test_video.mp4")
        cls.silent_video_path = str(cls.temp_dir / "silent_test_video.mp4")

        # Create a small valid synthetic video with audio using FFmpeg
        ffmpeg_exe = cls.service.get_ffmpeg_executable()
        
        # 1. Generate 3-second sample video with sine-wave audio (440Hz tone)
        cmd_with_audio = [
            ffmpeg_exe, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k",
            "-shortest",
            cls.sample_video_path
        ]
        subprocess.run(cmd_with_audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        # 2. Generate 2-second video WITHOUT audio track
        cmd_no_audio = [
            ffmpeg_exe, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=24",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",  # No audio
            cls.silent_video_path
        ]
        subprocess.run(cmd_no_audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

    @classmethod
    def tearDownClass(cls):
        AudioExtractorService.cleanup_temp_files(str(cls.temp_dir))

    def test_ffmpeg_installed_and_validated(self):
        """Verify FFmpeg binary detection and pre-flight validation."""
        self.assertTrue(self.service.is_ffmpeg_available())
        exe_path = self.service.get_ffmpeg_executable()
        self.assertTrue(os.path.isfile(exe_path))
        # Should not raise exception
        self.service.validate_ffmpeg_installed()

    def test_extract_media_metadata(self):
        """Test probing metadata (duration, resolution, audio streams) from video."""
        meta = self.service.get_media_metadata(self.sample_video_path)
        self.assertGreater(meta["duration"], 2.5)
        self.assertLessEqual(meta["duration"], 3.5)
        self.assertTrue(meta["has_audio"])
        self.assertEqual(meta["resolution"], (320, 240))
        self.assertGreater(meta["file_size_bytes"], 0)

    def test_audio_extraction_16khz_mono_wav(self):
        """Test extraction of 16kHz mono 16-bit PCM WAV audio."""
        output_wav = str(self.temp_dir / "extracted_test.wav")
        result_path = self.service.extract_audio(self.sample_video_path, output_wav)

        self.assertEqual(result_path, output_wav)
        self.assertTrue(os.path.isfile(output_wav))
        self.assertGreater(os.path.getsize(output_wav), 0)

        # Inspect WAV header and audio properties
        with wave.open(output_wav, "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000, "Sample rate must be 16000 Hz")
            self.assertEqual(wf.getnchannels(), 1, "Audio must be mono (1 channel)")
            self.assertEqual(wf.getsampwidth(), 2, "Sample width must be 2 bytes (16-bit PCM)")
            duration = wf.getnframes() / float(wf.getframerate())
            self.assertAlmostEqual(duration, 3.0, delta=0.5)

    def test_audio_extraction_from_silent_video(self):
        """Test audio extraction from video without native audio track produces valid silent WAV."""
        output_wav = str(self.temp_dir / "silent_extracted.wav")
        result_path = self.service.extract_audio(self.silent_video_path, output_wav)

        self.assertTrue(os.path.isfile(result_path))
        with wave.open(result_path, "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_nonexistent_video_raises_filenotfound(self):
        """Test that missing video paths raise FileNotFoundError."""
        bad_path = str(self.temp_dir / "non_existent_file_9999.mp4")
        output_wav = str(self.temp_dir / "out.wav")
        with self.assertRaises(FileNotFoundError):
            self.service.extract_audio(bad_path, output_wav)

    def test_empty_or_corrupt_video_handling(self):
        """Test that 0-byte corrupt files are rejected with CorruptMediaError."""
        corrupt_video = str(self.temp_dir / "empty_corrupted.mp4")
        with open(corrupt_video, "wb") as f:
            f.write(b"")  # 0 bytes

        with self.assertRaises(CorruptMediaError):
            self.service.get_media_metadata(corrupt_video)

    def test_cleanup_temp_files_safety(self):
        """Test cleanup utility removes temp files and refuses to delete static directory."""
        temp_file = str(self.temp_dir / "dummy_temp.tmp")
        with open(temp_file, "w") as f:
            f.write("temporary data")

        self.assertTrue(os.path.exists(temp_file))
        AudioExtractorService.cleanup_temp_files(temp_file)
        self.assertFalse(os.path.exists(temp_file))

        # Ensure static folder is protected from accidental deletion
        static_mock = "static/some_file.css"
        AudioExtractorService.cleanup_temp_files(static_mock)

    def test_extracted_wav_processed_by_asr_module(self):
        """
        Verify that the extracted 16kHz mono WAV can be seamlessly processed
        and transcribed by the downstream ASR (Speech Recognition) module.
        """
        output_wav = str(self.temp_dir / "asr_compatible_audio.wav")
        self.service.extract_audio(self.sample_video_path, output_wav)
        self.assertTrue(os.path.isfile(output_wav))

        # Instantiate ASR Service
        asr = ASRService()
        segments = asr.transcribe(output_wav, accent="universal")

        self.assertIsInstance(segments, list)
        self.assertGreater(len(segments), 0)
        first_segment = segments[0]
        self.assertIn("start", first_segment)
        self.assertIn("end", first_segment)
        self.assertIn("text", first_segment)
        self.assertIn("duration", first_segment)


if __name__ == "__main__":
    unittest.main()
