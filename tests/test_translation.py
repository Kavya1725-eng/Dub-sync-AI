import os
import sys
import json
import tempfile
import unittest
from pathlib import Path

# Ensure UTF-8 output encoding for non-ASCII Devanagari and Kannada character printing on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.translator_service import (
    TranslatorService,
    TranslationError,
    InvalidTargetLanguageError,
    TranslationModelLoadError,
    TranslationExecutionError
)
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment


class TranslationServiceTestCase(unittest.TestCase):
    """
    Test suite for Module 4: Text Translation (NMT) Service using NLLB-200.
    
    Verifies:
    1. Input language: English.
    2. Target languages: Hindi ('hi') and Kannada ('kn').
    3. Explicit allow-list enforcement (rejecting arbitrary languages like 'fr', 'es', 'zh').
    4. Segment boundary and ID preservation across all translations.
    5. English source text retention (never discarding original text).
    6. Expected output JSON structure:
       {
         "segment_id": 1,
         "start": 0.0,
         "end": 2.8,
         "english": "Welcome everyone.",
         "translation": "...",
         "target_language": "hi"
       }
    7. Reusable model loading / caching.
    8. Configurable model and device parameters.
    9. CPU-only graceful execution and device fallback.
    10. Clear logging and error raising on failure.
    11. Real translation execution for Hindi ('hi') and Kannada ('kn').
    """

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_trans_test_"))
        # Initialize reusable translator service
        cls.translator = TranslatorService(
            model_name="facebook/nllb-200-distilled-600M",
            device="cpu",
            max_length=128,
            num_beams=2
        )
        # Preload model into cache once for the suite
        cls.translator.preload_model()

    @classmethod
    def tearDownClass(cls):
        # Clean up temporary test files
        for item in cls.temp_dir.glob("*"):
            try:
                if item.is_file():
                    item.unlink()
            except Exception:
                pass
        try:
            cls.temp_dir.rmdir()
        except Exception:
            pass

    def test_target_language_allowlist_validation(self):
        """Verify only allowed target languages ('hi', 'kn') are permitted."""
        # Valid languages and aliases
        self.assertEqual(self.translator.validate_target_language("hi"), "hi")
        self.assertEqual(self.translator.validate_target_language("HI"), "hi")
        self.assertEqual(self.translator.validate_target_language("hindi"), "hi")
        self.assertEqual(self.translator.validate_target_language("kn"), "kn")
        self.assertEqual(self.translator.validate_target_language("KN"), "kn")
        self.assertEqual(self.translator.validate_target_language("kannada"), "kn")

        # NLLB code mappings
        self.assertEqual(self.translator.get_nllb_target_code("hi"), "hin_Deva")
        self.assertEqual(self.translator.get_nllb_target_code("kn"), "kan_Knda")

    def test_arbitrary_target_languages_rejected(self):
        """Verify arbitrary/disallowed target languages raise InvalidTargetLanguageError."""
        disallowed_languages = ["fr", "es", "de", "zh", "ja", "ru", "arabic", "xyz", "", None]
        for lang in disallowed_languages:
            with self.assertRaises(InvalidTargetLanguageError):
                self.translator.validate_target_language(lang)

            with self.assertRaises(InvalidTargetLanguageError):
                self.translator.translate_text("Hello world", target_lang=lang)

            with self.assertRaises(InvalidTargetLanguageError):
                self.translator.translate_segments(
                    [{"segment_id": 1, "start": 0.0, "end": 2.0, "text": "Hello"}],
                    target_lang=lang
                )

    def test_reusable_model_loading(self):
        """Verify model cache reuses already loaded model instance without re-instantiation."""
        # Create a second service instance
        second_instance = TranslatorService(
            model_name="facebook/nllb-200-distilled-600M",
            device="cpu"
        )
        
        cache_key = f"{self.translator.model_name}:{self.translator.device}"
        self.assertIn(cache_key, TranslatorService._MODEL_CACHE)
        
        tok1, mod1 = self.translator._get_model_and_tokenizer()
        tok2, mod2 = second_instance._get_model_and_tokenizer()
        
        self.assertIs(tok1, tok2, "Tokenizer should be identical reused object from cache")
        self.assertIs(mod1, mod2, "Model should be identical reused object from cache")

    def test_cpu_device_fallback(self):
        """Verify that requesting CUDA on CPU-only environment falls back gracefully to CPU."""
        svc = TranslatorService(
            model_name="facebook/nllb-200-distilled-600M",
            device="cuda"
        )
        if not os.environ.get("FORCE_CUDA"):
            # When CUDA is not available, device should gracefully fall back to CPU
            import torch
            if not torch.cuda.is_available():
                self.assertEqual(svc.device, "cpu")

    def test_real_translation_hindi(self):
        """Verify real NLLB-200 translation from English to Hindi ('hi')."""
        english_text = "Welcome everyone."
        hindi_translation = self.translator.translate_text(english_text, target_lang="hi")
        
        self.assertIsInstance(hindi_translation, str)
        self.assertGreater(len(hindi_translation), 0)
        # Verify non-ASCII / Devanagari characters are present
        self.assertTrue(any(ord(c) > 127 for c in hindi_translation), "Hindi translation should contain Devanagari characters")

    def test_real_translation_kannada(self):
        """Verify real NLLB-200 translation from English to Kannada ('kn')."""
        english_text = "Welcome everyone."
        kannada_translation = self.translator.translate_text(english_text, target_lang="kn")
        
        self.assertIsInstance(kannada_translation, str)
        self.assertGreater(len(kannada_translation), 0)
        # Verify non-ASCII / Kannada characters are present
        self.assertTrue(any(ord(c) > 127 for c in kannada_translation), "Kannada translation should contain Kannada characters")

    def test_translate_segments_structure_and_boundary_preservation(self):
        """
        Verify that segment boundaries, IDs, original English text, and translated text
        are preserved with exact expected structure:
        {
          "segment_id": 1,
          "start": 0.0,
          "end": 2.8,
          "english": "Welcome everyone.",
          "translation": "...",
          "target_language": "hi"
        }
        """
        input_segments = [
            {
                "segment_id": 1,
                "start": 0.0,
                "end": 2.8,
                "text": "Welcome everyone."
            },
            {
                "segment_id": 2,
                "start": 2.8,
                "end": 6.5,
                "text": "Today we will demonstrate real-time AI video dubbing."
            },
            {
                "segment_id": 3,
                "start": 6.5,
                "end": 9.2,
                "text": "DubSync AI synchronizes speech and translation."
            }
        ]

        # Test for Hindi
        translated_hi = self.translator.translate_segments(input_segments, target_lang="hi")
        self.assertEqual(len(translated_hi), len(input_segments))

        for orig, res in zip(input_segments, translated_hi):
            # 1. Verify required keys exist
            self.assertIn("segment_id", res)
            self.assertIn("start", res)
            self.assertIn("end", res)
            self.assertIn("english", res)
            self.assertIn("translation", res)
            self.assertIn("target_language", res)

            # 2. Verify boundary and ID preservation
            self.assertEqual(res["segment_id"], orig["segment_id"])
            self.assertEqual(res["start"], orig["start"])
            self.assertEqual(res["end"], orig["end"])

            # 3. Verify original English text is retained
            self.assertEqual(res["english"], orig["text"])

            # 4. Verify target language code
            self.assertEqual(res["target_language"], "hi")

            # 5. Verify non-empty translation
            self.assertIsInstance(res["translation"], str)
            self.assertGreater(len(res["translation"]), 0)

        # Test for Kannada
        translated_kn = self.translator.translate_segments(input_segments, target_lang="kn")
        self.assertEqual(len(translated_kn), len(input_segments))

        for orig, res in zip(input_segments, translated_kn):
            self.assertEqual(res["segment_id"], orig["segment_id"])
            self.assertEqual(res["start"], orig["start"])
            self.assertEqual(res["end"], orig["end"])
            self.assertEqual(res["english"], orig["text"])
            self.assertEqual(res["target_language"], "kn")
            self.assertGreater(len(res["translation"]), 0)

    def test_translate_full_with_json_persistence(self):
        """Verify full translation result dataclass and JSON export."""
        input_segments = [
            TranscriptSegment(
                segment_id=1,
                start=0.0,
                end=2.5,
                text="Hello world."
            ),
            TranscriptSegment(
                segment_id=2,
                start=2.5,
                end=5.0,
                text="Welcome to the future."
            )
        ]

        out_json_path = str(self.temp_dir / "test_translation_output.json")
        result = self.translator.translate_full(
            segments=input_segments,
            target_lang="hi",
            output_json_path=out_json_path
        )

        self.assertIsInstance(result, TranslationResult)
        self.assertEqual(result.source_language, "en")
        self.assertEqual(result.target_language, "hi")
        self.assertEqual(result.target_language_name, "Hindi")
        self.assertEqual(result.nllb_code, "hin_Deva")
        self.assertEqual(len(result.segments), 2)
        self.assertIn("Hello world.", result.full_english)

        # Verify JSON file on disk
        self.assertTrue(os.path.isfile(out_json_path))
        with open(out_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["target_language"], "hi")
        self.assertEqual(len(data["segments"]), 2)
        self.assertEqual(data["segments"][0]["segment_id"], 1)
        self.assertEqual(data["segments"][0]["english"], "Hello world.")
        self.assertIn("translation", data["segments"][0])

        # Test deserialization from dict
        restored = TranslationResult.from_dict(data)
        self.assertEqual(len(restored.segments), 2)
        self.assertEqual(restored.segments[0].segment_id, 1)
        self.assertEqual(restored.segments[0].english, "Hello world.")

    def test_empty_and_whitespace_segments_handled_safely(self):
        """Verify empty and whitespace-only segments are handled without crashing."""
        segments = [
            {"segment_id": 1, "start": 0.0, "end": 1.0, "text": ""},
            {"segment_id": 2, "start": 1.0, "end": 2.0, "text": "   "},
            {"segment_id": 3, "start": 2.0, "end": 4.0, "text": "Valid text"}
        ]

        results = self.translator.translate_segments(segments, target_lang="hi")
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["translation"], "")
        self.assertEqual(results[1]["translation"], "")
        self.assertGreater(len(results[2]["translation"]), 0)
        self.assertEqual(results[0]["segment_id"], 1)
        self.assertEqual(results[1]["segment_id"], 2)
        self.assertEqual(results[2]["segment_id"], 3)


if __name__ == "__main__":
    unittest.main()
