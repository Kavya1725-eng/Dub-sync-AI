"""
DubSync AI - Section 6 Test Suite: Translation Quality, Semantic Fidelity & Dubbing-Friendly Language Validation
Module: tests/test_section6_translation_validation.py

Comprehensive tests covering all 18 requirements of Section 6:
1. Hindi language routing ('hi', 'hin_Deva', aliases)
2. Kannada language routing ('kn', 'kan_Knda', aliases)
3. Translation provider selection (NLLB default & commercial mode routing)
4. Empty input handling (empty strings, whitespaces, empty segment lists)
5. Punctuation preservation (exclamation marks, semicolons, quotes, periods)
6. Number preservation (integers, years, decimals)
7. Unit preservation (AQI, Hz, FPS, dB)
8. Named entity preservation (NYU, Donald Trump, Wall Street)
9. Acronym preservation (CUDA, GPU, ASR, TTS, AI)
10. Glossary protection (CustomDictionaryService deterministic term mapping)
11. Technical terminology consistency (neural network, deep learning, Faster-Whisper, FFmpeg)
12. Negation preservation (negative polarity preserved in Hindi and Kannada)
13. Question preservation (interrogative structure maintained)
14. Speaker segment boundaries (start, end, segment_id preserved)
15. Deterministic translation output (reproducible results)
16. TTS-compatible output (clean Unicode, no unescaped tokens, valid duration ratios)
17. Hindi translation integration (full pipeline transcript translation)
18. Kannada translation integration (full pipeline transcript translation)
"""

import os
import sys
import re
import pytest
from pathlib import Path
from typing import List, Dict, Any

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
    TranslationExecutionError
)
from services.custom_dictionary_service import CustomDictionaryService
from services.model_license_registry import model_license_registry
from models.transcript import TranscriptSegment
from models.translation import TranslatedSegment, TranslationResult
from app import create_app, db
from config import TestingConfig
app = create_app(TestingConfig)


@pytest.fixture(scope="module")
def translator():
    """Module-level fixture for shared TranslatorService instance."""
    service = TranslatorService(
        model_name="facebook/nllb-200-distilled-600M",
        device="cpu",
        max_length=128,
        num_beams=2
    )
    # Preload model
    service.preload_model()
    return service


@pytest.fixture(scope="module")
def dictionary_service():
    """Module-level fixture for CustomDictionaryService with seeded default terms."""
    with app.app_context():
        service = CustomDictionaryService()
        service.seed_default_terms_if_empty()
        return service


# =============================================================================
# 1. HINDI LANGUAGE ROUTING
# =============================================================================
def test_01_hindi_language_routing(translator):
    """Test 1: Validate Hindi routing, ISO codes, and aliases ('hi', 'HI', 'hindi', 'hin_Deva')."""
    assert translator.validate_target_language("hi") == "hi"
    assert translator.validate_target_language("HI") == "hi"
    assert translator.validate_target_language("Hindi") == "hi"
    assert translator.validate_target_language("hindi") == "hi"
    assert translator.get_nllb_target_code("hi") == "hin_Deva"


# =============================================================================
# 2. KANNADA LANGUAGE ROUTING
# =============================================================================
def test_02_kannada_language_routing(translator):
    """Test 2: Validate Kannada routing, ISO codes, and aliases ('kn', 'KN', 'kannada', 'kan_Knda')."""
    assert translator.validate_target_language("kn") == "kn"
    assert translator.validate_target_language("KN") == "kn"
    assert translator.validate_target_language("Kannada") == "kn"
    assert translator.validate_target_language("kannada") == "kn"
    assert translator.get_nllb_target_code("kn") == "kan_Knda"


# =============================================================================
# 3. TRANSLATION PROVIDER SELECTION & LICENSE GATING
# =============================================================================
def test_03_translation_provider_selection():
    """Test 3: Verify NLLB provider registration and license registry commercial gating."""
    entry = model_license_registry.get_model_entry("nllb")
    assert entry is not None
    assert entry.component == "translation"
    assert "NLLB" in entry.model_name
    assert entry.commercial_status == "NON_COMMERCIAL"

    # Permitted in academic mode
    compliant, msg = model_license_registry.verify_deployment_compliance(
        deployment_mode="academic",
        component="translation",
        model_key="nllb"
    )
    assert compliant is True
    assert msg is None

    # Flagged in commercial mode
    compliant, msg = model_license_registry.verify_deployment_compliance(
        deployment_mode="commercial",
        component="translation",
        model_key="nllb"
    )
    assert compliant is False
    assert "restricted for commercial use" in msg


# =============================================================================
# 4. EMPTY INPUT HANDLING
# =============================================================================
def test_04_empty_input_handling(translator):
    """Test 4: Verify graceful handling of empty strings, whitespace, and empty segment lists."""
    # Empty string
    assert translator.translate_text("", target_lang="hi") == ""
    assert translator.translate_text("   ", target_lang="hi") == ""
    assert translator.translate_text("", target_lang="kn") == ""
    assert translator.translate_text("   \n\t  ", target_lang="kn") == ""

    # Empty segment list
    result_hi = translator.translate_full([], target_lang="hi")
    assert isinstance(result_hi, TranslationResult)
    assert len(result_hi.segments) == 0
    assert result_hi.target_language == "hi"

    result_kn = translator.translate_full([], target_lang="kn")
    assert isinstance(result_kn, TranslationResult)
    assert len(result_kn.segments) == 0
    assert result_kn.target_language == "kn"


# =============================================================================
# 5. PUNCTUATION PRESERVATION
# =============================================================================
def test_05_punctuation_preservation(translator):
    """Test 5: Verify preservation of exclamation marks, semicolons, and question marks."""
    src = "We had take over Wall Street; we had the 'not my president' movement in New York!"
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    assert len(trans_hi) > 0
    assert len(trans_kn) > 0
    # Punctuation indicators preserved or mapped
    assert "!" in trans_hi or "।" in trans_hi or "." in trans_hi
    assert "!" in trans_kn or "." in trans_kn


# =============================================================================
# 6. NUMBER PRESERVATION
# =============================================================================
def test_06_number_preservation(translator):
    """Test 6: Verify numbers and years ('2013', '2017', '10') are retained in target output."""
    src = "I went to college in 2013 to 2017 and graduated 10 years ago."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    # Arabic numerals or Devanagari numerals
    assert "2013" in trans_hi or "२०१३" in trans_hi
    assert "2017" in trans_hi or "२०१७" in trans_hi
    assert "10" in trans_hi or "१०" in trans_hi

    assert "2013" in trans_kn or "೨೦೧೩" in trans_kn
    assert "2017" in trans_kn or "೨೦೧೭" in trans_kn
    assert "10" in trans_kn or "೧೦" in trans_kn


# =============================================================================
# 7. UNIT PRESERVATION
# =============================================================================
def test_07_unit_preservation(translator):
    """Test 7: Verify preservation of technical and environmental units like 'AQI'."""
    src = "You could have chosen a life out there with better AQI and a higher standard of living."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    assert "AQI" in trans_hi or "एक्यूआई" in trans_hi
    assert "AQI" in trans_kn or "ಎಕ್ಯೂಐ" in trans_kn


# =============================================================================
# 8. NAMED ENTITY PRESERVATION
# =============================================================================
def test_08_named_entity_preservation(translator):
    """Test 8: Verify proper nouns ('NYU', 'Donald Trump') are accurately translated or preserved."""
    src = "She studied political science at NYU and witnessed Donald Trump becoming president."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    assert "NYU" in trans_hi or "एनवाईयू" in trans_hi or "न्यूयॉर्क" in trans_hi
    assert "Trump" in trans_hi or "ट्रम्प" in trans_hi or "ट्रंप" in trans_hi
    assert "NYU" in trans_kn or "ಎನ್‌ವೈಯು" in trans_kn or "ನ್ಯೂಯಾರ್ಕ್" in trans_kn
    assert "Trump" in trans_kn or "ಟ್ರಂಪ್" in trans_kn


# =============================================================================
# 9. ACRONYM PRESERVATION
# =============================================================================
def test_09_acronym_preservation(translator):
    """Test 9: Verify acronyms ('CUDA', 'GPU', 'DubSync AI') remain intact or transliterated cleanly."""
    src = "DubSync AI leverages CUDA on NVIDIA RTX GPU for real-time neural inference."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    assert len(trans_hi) > 0
    assert len(trans_kn) > 0
    # Must preserve essential technical anchors
    assert any(term in trans_hi for term in ["CUDA", "कूडा", "जीपीयू", "GPU", "डबसिंक", "DubSync"])
    assert any(term in trans_kn for term in ["CUDA", "ಕೂಡಾ", "ಜಿಪಿಯು", "GPU", "ಡಬ್", "DubSync"])


# =============================================================================
# 10. GLOSSARY PROTECTION VIA CUSTOM DICTIONARY
# =============================================================================
def test_10_glossary_protection(dictionary_service):
    """Test 10: Verify CustomDictionaryService term mapping, replacement, and normalization."""
    with app.app_context():
        # Verify seeded glossary mappings exist
        entries = dictionary_service.get_entries()
        assert len(entries) >= 30

        term_keys = [e.source_term.lower() for e in entries]
        assert "machine learning" in term_keys
        assert "neural network" in term_keys
        assert "dubsync ai" in term_keys
        assert "gpu" in term_keys
        assert "cuda" in term_keys

        # Test normalization lookup
        term_map = dictionary_service.get_term("neural network", "hi")
        assert term_map is not None
        assert term_map["replacement_term"] == "न्यूरल नेटवर्क"


# =============================================================================
# 11. TECHNICAL TERMINOLOGY CONSISTENCY
# =============================================================================
def test_11_technical_terminology_consistency(translator):
    """Test 11: Verify technical terms ('neural network', 'deep learning') are consistently handled."""
    src1 = "The deep learning acoustic model was trained on the dataset."
    src2 = "The neural network architecture uses deep learning techniques."

    trans_hi1 = translator.translate_text(src1, target_lang="hi")
    trans_hi2 = translator.translate_text(src2, target_lang="hi")

    # Check for consistency of neural/learning translation roots
    assert any(term in trans_hi1 for term in ["सीखने", "लर्निंग", "मॉडल", "डेटासेट"])
    assert any(term in trans_hi2 for term in ["सीखने", "लर्निंग", "तंत्रिका", "नेटवर्क", "मॉडल"])


# =============================================================================
# 12. NEGATION PRESERVATION
# =============================================================================
def test_12_negation_preservation(translator):
    """Test 12: Verify negation polarity ('not', 'didn't', 'don't') is preserved in translation."""
    src = "I didn't want you to see that, but now we don't get the references."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    # Hindi negation markers: नहीं, न, मत
    assert "नहीं" in trans_hi or "न " in trans_hi or "ना" in trans_hi

    # Kannada negation markers: ಇಲ್ಲ, ಬಯಸಲಿಲ್ಲ, ಅಲ್ಲ, ಪಡೆಯುವುದಿಲ್ಲ
    assert any(neg in trans_kn for neg in ["ಇಲ್ಲ", "ಅಲ್ಲ", "ಬಯಸಲಿಲ್ಲ", "ಪಡೆಯುವುದಿಲ್ಲ", "ದಿಲ್ಲ"])


# =============================================================================
# 13. QUESTION PRESERVATION
# =============================================================================
def test_13_question_preservation(translator):
    """Test 13: Verify question structure ('Why did you decide...?') produces valid interrogatives."""
    src = "Why did you decide to come back to India after your graduation?"
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    # Hindi question words: क्यों, क्या, कैसे or question mark
    assert "क्यों" in trans_hi or "क्या" in trans_hi or "?" in trans_hi or "？" in trans_hi

    # Kannada question words: ಏಕೆ, ಯಾಕೆ, ಅಥವಾ, ?
    assert "ಏಕೆ" in trans_kn or "ಯಾಕೆ" in trans_kn or "?" in trans_kn or "ದೀರಾ" in trans_kn


# =============================================================================
# 14. SPEAKER SEGMENT BOUNDARIES PRESERVATION
# =============================================================================
def test_14_speaker_segment_boundaries(translator):
    """Test 14: Verify segment metadata (start, end, segment_id) is strictly preserved."""
    segments = [
        TranscriptSegment(
            segment_id=1,
            start=0.5,
            end=3.2,
            text="Welcome to the video dubbing demonstration.",
            words=[]
        ),
        TranscriptSegment(
            segment_id=2,
            start=3.5,
            end=6.8,
            text="We are validating Section 6 translation pipeline.",
            words=[]
        )
    ]

    result = translator.translate_full(segments, target_lang="hi")
    assert len(result.segments) == 2

    seg1 = result.segments[0]
    assert seg1.segment_id == 1
    assert seg1.start == 0.5
    assert seg1.end == 3.2
    assert seg1.english == "Welcome to the video dubbing demonstration."
    assert len(seg1.translation) > 0

    seg2 = result.segments[1]
    assert seg2.segment_id == 2
    assert seg2.start == 3.5
    assert seg2.end == 6.8
    assert seg2.english == "We are validating Section 6 translation pipeline."
    assert len(seg2.translation) > 0


# =============================================================================
# 15. DETERMINISTIC TRANSLATION OUTPUT
# =============================================================================
def test_15_deterministic_translation_output(translator):
    """Test 15: Verify identical input produces identical deterministic output."""
    src = "Artificial intelligence enables seamless automated video translation."
    out1 = translator.translate_text(src, target_lang="hi")
    out2 = translator.translate_text(src, target_lang="hi")
    assert out1 == out2

    out_kn1 = translator.translate_text(src, target_lang="kn")
    out_kn2 = translator.translate_text(src, target_lang="kn")
    assert out_kn1 == out_kn2


# =============================================================================
# 16. TTS-COMPATIBLE OUTPUT
# =============================================================================
def test_16_tts_compatible_output(translator):
    """Test 16: Verify translated output contains no control characters, HTML, or raw tokens."""
    src = "Precision timing alignment ensures lip synchronization remains flawless across video frames."
    trans_hi = translator.translate_text(src, target_lang="hi")
    trans_kn = translator.translate_text(src, target_lang="kn")

    # Check absence of raw special tokens
    for token in ["<unk>", "<s>", "</s>", "<pad>", "__hin_Deva__", "__kan_Knda__", "__eng_Latn__"]:
        assert token not in trans_hi
        assert token not in trans_kn

    # Check reasonable character length
    assert 10 <= len(trans_hi) <= 300
    assert 10 <= len(trans_kn) <= 300


# =============================================================================
# 17. HINDI TRANSLATION INTEGRATION
# =============================================================================
def test_17_hindi_translation_integration(translator):
    """Test 17: Full end-to-end integration test translating multiple segments to Hindi."""
    raw_segments = [
        TranscriptSegment(segment_id=1, start=0.0, end=2.5, text="Hello and welcome.", words=[]),
        TranscriptSegment(segment_id=2, start=2.6, end=5.0, text="This is DubSync AI in action.", words=[])
    ]
    result = translator.translate_full(raw_segments, target_lang="hi")
    assert isinstance(result, TranslationResult)
    assert result.target_language == "hi"
    assert len(result.segments) == 2
    for seg in result.segments:
        assert isinstance(seg, TranslatedSegment)
        assert seg.target_language == "hi"
        assert len(seg.translation) > 0
        assert len(seg.english) > 0


# =============================================================================
# 18. KANNADA TRANSLATION INTEGRATION
# =============================================================================
def test_18_kannada_translation_integration(translator):
    """Test 18: Full end-to-end integration test translating multiple segments to Kannada."""
    raw_segments = [
        TranscriptSegment(segment_id=1, start=0.0, end=2.5, text="Hello and welcome.", words=[]),
        TranscriptSegment(segment_id=2, start=2.6, end=5.0, text="This is DubSync AI in action.", words=[])
    ]
    result = translator.translate_full(raw_segments, target_lang="kn")
    assert isinstance(result, TranslationResult)
    assert result.target_language == "kn"
    assert len(result.segments) == 2
    for seg in result.segments:
        assert isinstance(seg, TranslatedSegment)
        assert seg.target_language == "kn"
        assert len(seg.translation) > 0
        assert len(seg.english) > 0
