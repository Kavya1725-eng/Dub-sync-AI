"""
Test suite for Module 5: Text-to-Speech (TTS) Service subsystem.

Verifies:
1. Input: Translated segment text and target language.
2. Supported target languages: Hindi ('hi') and Kannada ('kn').
3. Strict rejection of arbitrary or invalid target languages.
4. Per-segment audio generation.
5. Exact preservation of segment IDs, timestamps, and bilingual text metadata.
6. Recording of generated audio duration with precision.
7. Storage of audio files in isolated temporary/private processing storage.
8. Non-exposure of raw host filesystem paths in public/API representations.
9. Extensibility behind BaseTTSProvider and runtime provider switching via TTSProviderFactory.
10. Error handling, silence fallback, and cleanup routines.
11. Real audio generation tests for Hindi and Kannada.
"""

import os
import sys
import json
import tempfile
import unittest
from pathlib import Path

# Ensure UTF-8 output encoding for non-ASCII characters on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.tts_service import TTSService
from services.tts import (
    BaseTTSProvider,
    TTSStorageManager,
    TTSProviderFactory,
    GTTSProvider,
    MockTTSProvider,
    AzureTTSProvider,
    ElevenLabsTTSProvider,
    GoogleCloudTTSProvider,
    TTSError,
    TTSLanguageError,
    TTSSynthesisError,
    TTSProviderError,
    TTSProviderNotConfiguredError,
    TTSStorageError,
    TTSValidationError
)
from models.speech import TTSSegmentInput, TTSSegmentResult, TTSBatchResult
from models.translation import TranslatedSegment
from models.transcript import TranscriptSegment


class TTSServiceTestCase(unittest.TestCase):
    """Unit and integration test cases for TTSService."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_tts_test_"))
        cls.storage = TTSStorageManager(base_storage_dir=cls.temp_dir / "storage")
        # Use gTTS for live verification and Mock provider for high-speed deterministic tests
        cls.tts_gtts = TTSService(
            provider_type="gtts",
            storage_manager=cls.storage,
            target_sample_rate=16000
        )
        cls.tts_mock = TTSService(
            provider_type="mock",
            storage_manager=cls.storage,
            target_sample_rate=16000
        )

    @classmethod
    def tearDownClass(cls):
        # Clean up test directories
        import shutil
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_target_language_allowlist_and_aliases(self):
        """Requirement 2: Supported target languages: Hindi and Kannada."""
        # Valid Hindi forms
        self.assertEqual(TTSService.validate_target_language("hi"), "hi")
        self.assertEqual(TTSService.validate_target_language("HI"), "hi")
        self.assertEqual(TTSService.validate_target_language("hindi"), "hi")
        self.assertEqual(TTSService.validate_target_language("hin_Deva"), "hi")
        self.assertEqual(TTSService.validate_target_language("hi-in"), "hi")

        # Valid Kannada forms
        self.assertEqual(TTSService.validate_target_language("kn"), "kn")
        self.assertEqual(TTSService.validate_target_language("KN"), "kn")
        self.assertEqual(TTSService.validate_target_language("kannada"), "kn")
        self.assertEqual(TTSService.validate_target_language("kan_Knda"), "kn")
        self.assertEqual(TTSService.validate_target_language("kn-in"), "kn")

    def test_rejection_of_unsupported_languages(self):
        """Requirement 2 & 9: Reject invalid or arbitrary target languages with TTSLanguageError."""
        invalid_languages = ["fr", "es", "de", "zh", "ja", "ru", "arabic", "xyz", "", None]
        for lang in invalid_languages:
            with self.assertRaises(TTSLanguageError):
                TTSService.validate_target_language(lang)

            with self.assertRaises(TTSLanguageError):
                self.tts_mock.synthesize_text("नमस्ते", target_lang=lang)

            with self.assertRaises(TTSLanguageError):
                self.tts_mock.synthesize_segments(
                    [{"segment_id": 1, "text": "ನಮಸ್ಕಾರ"}],
                    target_lang=lang
                )

    def test_real_hindi_speech_generation(self):
        """Requirement 1, 3, 5, 6, 7: Live Hindi audio generation test."""
        hindi_text = "डबसिंक एआई में आपका स्वागत है।"
        result = self.tts_gtts.synthesize_text(hindi_text, target_lang="hi")

        self.assertIsInstance(result, TTSSegmentResult)
        self.assertEqual(result.segment_id, 1)
        self.assertEqual(result.target_language, "hi")
        self.assertEqual(result.status, "completed")
        self.assertGreater(result.duration, 0.5)
        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(result.channels, 1)
        self.assertEqual(result.audio_format, "wav")

        # Verify internal audio file exists and is valid 16kHz mono WAV
        internal_file = Path(result.internal_path)
        self.assertTrue(internal_file.exists())
        self.assertGreater(internal_file.stat().st_size, 1000)

        # Verify opaque storage key format
        self.assertTrue(result.storage_key.startswith("private://tts/"))
        self.assertIn("chunk_0001", result.storage_key)

    def test_real_kannada_speech_generation(self):
        """Requirement 1, 3, 5, 6, 7: Live Kannada audio generation test."""
        kannada_text = "ಡಬ್‌ಸಿಂಕ್ ಎಐ ಗೆ ಸುಸ್ವಾಗತ."
        result = self.tts_gtts.synthesize_text(kannada_text, target_lang="kn")

        self.assertIsInstance(result, TTSSegmentResult)
        self.assertEqual(result.segment_id, 1)
        self.assertEqual(result.target_language, "kn")
        self.assertEqual(result.status, "completed")
        self.assertGreater(result.duration, 0.5)
        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(result.channels, 1)

        internal_file = Path(result.internal_path)
        self.assertTrue(internal_file.exists())
        self.assertGreater(internal_file.stat().st_size, 1000)

    def test_segment_batch_preserves_segment_ids_and_timings(self):
        """Requirement 3, 4, 5: Generate audio per segment and preserve segment IDs."""
        input_segments = [
            {
                "segment_id": 101,
                "start": 0.0,
                "end": 2.5,
                "english": "Welcome everyone.",
                "translation": "सभी का स्वागत है।",
                "target_language": "hi"
            },
            {
                "segment_id": 102,
                "start": 2.5,
                "end": 6.0,
                "english": "Today we demonstrate AI video dubbing.",
                "translation": "आज हम एआई वीडियो डबिंग का प्रदर्शन करते हैं।",
                "target_language": "hi"
            },
            {
                "segment_id": 103,
                "start": 6.0,
                "end": 9.5,
                "english": "DubSync AI synchronizes timing.",
                "translation": "डबसिंक एआई समय का समन्वय करता है।",
                "target_language": "hi"
            }
        ]

        batch = self.tts_mock.synthesize_segments(input_segments, target_lang="hi")

        self.assertIsInstance(batch, TTSBatchResult)
        self.assertEqual(batch.segment_count, 3)
        self.assertEqual(batch.target_language, "hi")
        self.assertGreater(batch.total_duration, 0.0)
        self.assertGreater(batch.processing_time, 0.0)

        # Check each segment preservation
        for orig, seg_res in zip(input_segments, batch.segments):
            self.assertEqual(seg_res.segment_id, orig["segment_id"])
            self.assertEqual(seg_res.start, orig["start"])
            self.assertEqual(seg_res.end, orig["end"])
            self.assertEqual(seg_res.original_text, orig["english"])
            self.assertEqual(seg_res.text, orig["translation"])
            self.assertEqual(seg_res.target_language, "hi")
            self.assertGreater(seg_res.duration, 0.0)
            self.assertEqual(seg_res.target_duration, round(orig["end"] - orig["start"], 2))

    def test_raw_filesystem_paths_not_exposed_in_public_dict(self):
        """Requirement 7: Do not expose raw filesystem paths in external/public serialization."""
        segment_data = {
            "segment_id": 7,
            "start": 1.0,
            "end": 3.0,
            "translation": "ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೇ.",
            "english": "Hello friends."
        }

        result = self.tts_mock.synthesize_segment(segment_data, target_lang="kn")
        serialized = result.to_dict(include_internal=False)

        # Ensure no raw filesystem keys or absolute paths leaked
        self.assertNotIn("internal_path", serialized)
        self.assertNotIn("synthesized_chunk_path", serialized)
        self.assertIn("storage_key", serialized)
        self.assertIn("audio_id", serialized)

        # Verify storage_key is an opaque URI and does not contain raw Windows backslashes or drive letter
        self.assertTrue(serialized["storage_key"].startswith("private://tts/"))
        self.assertNotIn("C:", serialized["storage_key"])
        self.assertNotIn("\\", serialized["storage_key"])

        # Check batch serialization masking
        batch = self.tts_mock.synthesize_segments([segment_data], target_lang="kn")
        batch_dict = batch.to_dict(include_internal=False)
        self.assertNotIn("internal_path", batch_dict["segments"][0])

    def test_storage_manager_isolation_and_path_resolution(self):
        """Requirement 6 & 7: Storage manager isolation and secure internal path resolution."""
        sess_id = self.storage.create_session()
        audio_id, storage_key, abs_path = self.storage.allocate_audio_path(sess_id, segment_id=1, target_lang="hi")

        self.assertTrue(storage_key.startswith(f"private://tts/{sess_id}/"))
        resolved = self.storage.resolve_internal_path(storage_key)
        self.assertEqual(resolved.resolve(), abs_path.resolve())

        # Prevent directory traversal attacks
        with self.assertRaises(TTSStorageError):
            self.storage.resolve_internal_path("../../../etc/passwd")

        with self.assertRaises(TTSStorageError):
            self.storage.resolve_internal_path("private://tts/../../sensitive_system_file")

    def test_tts_provider_factory_and_interface_extensibility(self):
        """Requirement 8: Design behind TTS interface for easy commercial provider swap-out."""
        # Check registered providers
        registered = TTSProviderFactory.get_registered_providers()
        self.assertIn("gtts", registered)
        self.assertIn("mock", registered)
        self.assertIn("azure", registered)
        self.assertIn("elevenlabs", registered)
        self.assertIn("google", registered)

        # Factory instantiation
        mock_prov = TTSProviderFactory.create_provider("mock")
        self.assertIsInstance(mock_prov, MockTTSProvider)
        self.assertEqual(mock_prov.provider_name, "mock")

        gtts_prov = TTSProviderFactory.create_provider("gtts")
        self.assertIsInstance(gtts_prov, GTTSProvider)
        self.assertEqual(gtts_prov.provider_name, "gtts")

        # Runtime provider swap-out on TTSService
        service = TTSService(provider_type="mock", storage_manager=self.storage)
        self.assertEqual(service.provider_name, "mock")
        service.set_provider("gtts")
        self.assertEqual(service.provider_name, "gtts")

        # Unknown provider raises TTSProviderError
        with self.assertRaises(TTSProviderError):
            TTSProviderFactory.create_provider("unsupported_provider_xyz")

    def test_commercial_providers_no_hardcoded_credentials(self):
        """Requirement 8 & 10: Commercial providers check environment variables without hardcoded secrets."""
        # Azure provider
        azure_prov = AzureTTSProvider()
        self.assertEqual(azure_prov.provider_name, "azure")
        if not os.getenv("AZURE_SPEECH_KEY"):
            self.assertFalse(azure_prov.is_available())
            with self.assertRaises(TTSProviderNotConfiguredError):
                azure_prov.synthesize("नमस्ते", "hi", str(self.temp_dir / "test.wav"))

        # ElevenLabs provider
        eleven_prov = ElevenLabsTTSProvider()
        self.assertEqual(eleven_prov.provider_name, "elevenlabs")
        if not os.getenv("ELEVENLABS_API_KEY"):
            self.assertFalse(eleven_prov.is_available())
            with self.assertRaises(TTSProviderNotConfiguredError):
                eleven_prov.synthesize("नमस्ते", "hi", str(self.temp_dir / "test.wav"))

        # Google Cloud provider
        google_prov = GoogleCloudTTSProvider()
        self.assertEqual(google_prov.provider_name, "google")

    def test_empty_and_whitespace_text_fallback_silence(self):
        """Requirement 9: Error handling and clean silence fallback for empty/whitespace inputs."""
        empty_texts = ["", "   ", "\n\t  "]
        for empty in empty_texts:
            res = self.tts_gtts.synthesize_text(empty, target_lang="hi")
            self.assertEqual(res.status, "fallback_silence")
            self.assertGreater(res.duration, 0.0)
            self.assertTrue(Path(res.internal_path).exists())

    def test_cleanup_session_storage(self):
        """Requirement 9: Cleanup temporary files and session directories."""
        sess_id = "test_cleanup_session_123"
        res = self.tts_mock.synthesize_segment(
            {"segment_id": 1, "text": "Test speech for cleanup."},
            target_lang="hi",
            session_id=sess_id
        )
        audio_file = Path(res.internal_path)
        self.assertTrue(audio_file.exists())

        # Clean up session
        cleanup_success = self.storage.cleanup_session(sess_id)
        self.assertTrue(cleanup_success)
        self.assertFalse(audio_file.exists())
        self.assertFalse((self.storage.base_dir / sess_id).exists())

    def test_missing_and_invalid_segment_id_raises_validation_error(self):
        """
        Verify that missing or invalid segment_id raises TTSValidationError.
        Ensures downstream pipeline integrity by preventing silent auto-assignment.
        """
        # 1. Missing segment_id in dictionary passed to synthesize_segment
        with self.assertRaises(TTSValidationError):
            self.tts_mock.synthesize_segment({"text": "नमस्ते"}, target_lang="hi")

        # 2. segment_id is None
        with self.assertRaises(TTSValidationError):
            self.tts_mock.synthesize_segment({"segment_id": None, "text": "नमस्ते"}, target_lang="hi")

        # 3. Invalid non-integer segment_id
        with self.assertRaises(TTSValidationError):
            self.tts_mock.synthesize_segment({"segment_id": "invalid_abc", "text": "नमस्ते"}, target_lang="hi")

        # 4. Missing segment_id in TTSSegmentInput.from_dict
        with self.assertRaises(TTSValidationError):
            TTSSegmentInput.from_dict({"text": "ನಮಸ್ಕಾರ"})

        # 5. Missing segment_id in TTSSegmentResult.from_dict
        with self.assertRaises(TTSValidationError):
            TTSSegmentResult.from_dict({"text": "ನಮಸ್ಕಾರ", "duration": 1.5})

        # 6. synthesize_segments fails fast if any segment lacks segment_id
        invalid_batch = [
            {"segment_id": 1, "text": "Valid segment 1"},
            {"text": "Missing ID segment 2"},
            {"segment_id": 3, "text": "Valid segment 3"}
        ]
        with self.assertRaises(TTSValidationError):
            self.tts_mock.synthesize_segments(invalid_batch, target_lang="hi")

        # 7. Valid segment IDs are preserved and work cleanly
        valid_res = self.tts_mock.synthesize_segment({"segment_id": 42, "text": "Valid ID"}, target_lang="hi")
        self.assertEqual(valid_res.segment_id, 42)


if __name__ == "__main__":
    unittest.main()

