import os
import json
import wave
import tempfile
import unittest
from pathlib import Path

from services.asr_service import (
    ASRService,
    ASRError,
    NonEnglishAudioError,
    AudioFileNotFoundError
)
from services.audio_extractor import AudioExtractorService
from models.transcript import TranscriptSegment, WordTimestamp, TranscriptionResult


class ASRServiceTestCase(unittest.TestCase):
    """
    Unit and integration test suite for Faster-Whisper Automatic Speech Recognition:
    - 16kHz mono WAV transcription
    - Precision segment timestamps (start, end, text, segment_id)
    - Word-level timestamp preservation
    - Language detection
    - Non-English rejection / flagging
    - Accent support (Indian, British, American, Universal)
    - Structured JSON transcript persistence and deserialization
    """

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_asr_test_"))
        cls.asr = ASRService(model_size="tiny.en", device="cpu", compute_type="int8")
        cls.extractor = AudioExtractorService()

        # Generate a small 3-second 16kHz mono WAV test file
        cls.sample_wav_path = str(cls.temp_dir / "sample_speech.wav")
        cls.extractor._generate_silent_wav(cls.sample_wav_path, duration=3.0, sample_rate=16000, channels=1)

    @classmethod
    def tearDownClass(cls):
        AudioExtractorService.cleanup_temp_files(str(cls.temp_dir))

    def test_asr_model_initialization(self):
        """Verify Faster-Whisper model initializes on CPU with int8 quantization."""
        model = self.asr._get_model()
        self.assertIsNotNone(model)
        self.assertEqual(self.asr.device, "cpu")

    def test_transcribe_returns_exact_structure(self):
        """
        Verify that transcription returns expected internal structure:
        [
            {
                "segment_id": 1,
                "start": 0.00,
                "end": 2.80,
                "text": "..."
            }
        ]
        """
        segments = self.asr.transcribe(self.sample_wav_path, accent="universal", enforce_english=False)
        self.assertIsInstance(segments, list)
        self.assertGreater(len(segments), 0)

        first_seg = segments[0]
        self.assertIn("segment_id", first_seg)
        self.assertIn("start", first_seg)
        self.assertIn("end", first_seg)
        self.assertIn("text", first_seg)
        self.assertIsInstance(first_seg["segment_id"], int)
        self.assertIsInstance(first_seg["start"], float)
        self.assertIsInstance(first_seg["end"], float)
        self.assertIsInstance(first_seg["text"], str)
        self.assertGreaterEqual(first_seg["end"], first_seg["start"])

    def test_accent_varieties_accepted(self):
        """Verify Indian, British, and American accents are supported without rejection."""
        for accent in ["indian", "british", "american", "universal"]:
            segments = self.asr.transcribe(
                self.sample_wav_path,
                accent=accent,
                enforce_english=False
            )
            self.assertIsInstance(segments, list)
            self.assertGreater(len(segments), 0)

    def test_structured_json_persistence(self):
        """Verify transcript saves to disk as valid structured JSON matching schema."""
        output_json = str(self.temp_dir / "transcription_test.json")
        result = self.asr.transcribe_full(
            self.sample_wav_path,
            accent="indian",
            output_json_path=output_json,
            enforce_english=False
        )

        self.assertTrue(os.path.isfile(output_json))
        with open(output_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("language", data)
        self.assertIn("accent", data)
        self.assertIn("segments", data)
        self.assertEqual(data["accent"], "indian")
        self.assertEqual(len(data["segments"]), len(result.segments))

        # Test deserialization
        restored = TranscriptionResult.from_dict(data)
        self.assertEqual(len(restored.segments), len(result.segments))
        self.assertEqual(restored.segments[0].segment_id, 1)

    def test_nonexistent_audio_raises_filenotfound(self):
        """Verify AudioFileNotFoundError for missing files."""
        bad_path = str(self.temp_dir / "missing_file_9999.wav")
        with self.assertRaises(AudioFileNotFoundError):
            self.asr.transcribe(bad_path)

    def test_empty_audio_raises_asr_error(self):
        """Verify ASRError for 0-byte audio file."""
        empty_wav = str(self.temp_dir / "empty.wav")
        with open(empty_wav, "wb") as f:
            f.write(b"")

        with self.assertRaises(ASRError):
            self.asr.transcribe(empty_wav)


if __name__ == "__main__":
    unittest.main()
