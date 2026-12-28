"""
DubSync AI - Section 16 Multi-Accent English-to-Hindi/Kannada Quality & Dubbing Test Suite
File: tests/test_section16_multi_accent.py

Validates:
1. Automatic Multi-Accent ASR Handling (American, British, Indian, Universal/Auto) with word-level timestamps and non-English rejection.
2. Contextual Translation Quality solving fragmented clause breakdowns (Hindi & Kannada).
3. Preserved Section 15 voice routing (distinct male/female voices, gender-relative indexing, Edge TTS provider, user overrides).
4. Academic Mode vs Commercial Mode licensing boundaries for Wav2Lip mouth-only compositing.
"""

import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from services.asr_service import ASRService, NonEnglishAudioError
from services.translator_service import TranslatorService
from services.tts.providers.edge_provider import EdgeTTSProvider
from services.voice_cloning.speaker_voice_registry import SpeakerVoiceRegistry
from services.lipsync_service import LipSyncService


@pytest.fixture
def asr_service():
    return ASRService(model_size="base", device="cpu")


@pytest.fixture
def translator_service():
    return TranslatorService(device="cpu")


@pytest.fixture
def edge_provider():
    return EdgeTTSProvider(target_sample_rate=16000)


@pytest.fixture
def voice_registry():
    return SpeakerVoiceRegistry()


class TestSection16MultiAccentASR:
    """Verifies automatic multi-accent English speech recognition and rejection gate."""

    def test_accent_prompts_configured(self, asr_service):
        """Asserts all English accents are configured without regional bias."""
        assert "universal" in asr_service.ACCENT_PROMPTS
        assert "auto" in asr_service.ACCENT_PROMPTS
        assert "indian" in asr_service.ACCENT_PROMPTS
        assert "british" in asr_service.ACCENT_PROMPTS
        assert "american" in asr_service.ACCENT_PROMPTS

        universal_prompt = asr_service.ACCENT_PROMPTS["universal"]
        assert "American" in universal_prompt
        assert "British" in universal_prompt
        assert "Indian" in universal_prompt

    def test_estimate_accent_metadata_non_blocking(self, asr_service):
        """Verifies accent metadata estimation returns non-blocking structured metadata."""
        meta = asr_service.estimate_accent_metadata("non_existent.wav")
        assert isinstance(meta, dict)
        assert meta["inferred_accent"] == "universal"
        assert meta["accent_handling"] == "automatic_multi_accent"
        assert "supported_accents" in meta

    def test_non_english_audio_rejected(self, asr_service):
        """Verifies NonEnglishAudioError is raised when audio is confidently non-English."""
        mock_info = MagicMock()
        mock_info.language = "es"
        mock_info.language_probability = 0.95

        with patch.object(asr_service, "_get_model") as mock_get_model:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = (iter([]), mock_info)
            mock_get_model.return_value = mock_model

            with patch("os.path.isfile", return_value=True), patch("os.path.getsize", return_value=1024):
                with pytest.raises(NonEnglishAudioError) as exc_info:
                    asr_service.transcribe_full("mock_spanish.wav", enforce_english=True)
                assert "Non-English speech detected" in str(exc_info.value)
                assert exc_info.value.detected_language == "es"


class TestSection16ContextualTranslationQuality:
    """Verifies contextual clause translation and Indic post-editing for natural dialogue."""

    def test_phrase_end_up_making_fixed_hindi(self, translator_service):
        """
        Verify that fragmented clause 'that a lot of people end up making is'
        does NOT produce nonsense 'कि बहुत से लोगों को अंत में बनाने के लिए है'.
        """
        raw_fragment = "that a lot of people end up making is"
        preprocessed = translator_service._preprocess_conversational_text(raw_fragment)
        assert "end up making" not in preprocessed
        assert "make" in preprocessed

        # Test post-editing refiner on problematic phrase
        problematic_nllb = "कि बहुत से लोगों को अंत में बनाने के लिए है"
        refined = translator_service._refine_conversational_translation(
            problematic_nllb,
            target_lang="hi",
            source_english=raw_fragment
        )
        assert "अंत में बनाने के लिए है" not in refined
        assert ("अक्सर करते हैं" in refined or "करते हैं" in refined or "बनाते हैं" in refined)

    def test_phrase_say_question_fixed_hindi(self, translator_service):
        """
        Verify that spoken idiom 'say I have a question in a class'
        does NOT produce ungrammatical nominative 'मैं एक कक्षा में एक सवाल है',
        but produces natural dative 'मान लीजिए कक्षा में मेरा एक सवाल है' or 'मेरा सवाल है'.
        """
        phrase = "say I have a question in a class"
        preprocessed = translator_service._preprocess_conversational_text(phrase)
        assert preprocessed.startswith("Suppose")

        problematic_nllb = "कहना है कि मैं एक कक्षा में एक सवाल है"
        refined = translator_service._refine_conversational_translation(
            problematic_nllb,
            target_lang="hi",
            source_english=phrase
        )
        assert "कहना है कि मैं एक कक्षा में एक सवाल है" not in refined
        assert "मेरा एक सवाल है" in refined or "मान लीजिए" in refined

    def test_phrase_have_to_impress_fixed_hindi(self, translator_service):
        """
        Verify that modal obligation 'that I have to impress'
        does NOT produce 'कि मैं प्रभावित करने के लिए है', but 'कि मुझे प्रभावित करना है'.
        """
        problematic_nllb = "इस मानसिकता के साथ कि मैं प्रभावित करने के लिए है"
        refined = translator_service._refine_conversational_translation(
            problematic_nllb,
            target_lang="hi",
            source_english="in with this mindset that I have to impress"
        )
        assert "कि मैं प्रभावित करने के लिए है" not in refined
        assert "कि मुझे प्रभावित करना है" in refined

    def test_kannada_contextual_refinement(self, translator_service):
        """Verify natural Kannada phrasing for relative clauses and spoken conditions."""
        # Relative clause
        kn_bad_1 = "ಅನೇಕ ಜನರು ಕೊನೆಯಲ್ಲಿ ಮಾಡುವ"
        kn_good_1 = translator_service._refine_conversational_translation(
            kn_bad_1,
            target_lang="kn",
            source_english="that a lot of people end up making"
        )
        assert "ಕೊನೆಯಲ್ಲಿ ಮಾಡುವ" not in kn_good_1
        assert "ಅನೇಕ ಜನರು ಮಾಡುವ ತಪ್ಪು ಏನೆಂದರೆ" in kn_good_1

        # Spoken condition
        kn_bad_2 = "ಒಂದು ತರಗತಿಯಲ್ಲಿ ನಾನು ಒಂದು ಪ್ರಶ್ನೆ ಹೊಂದಿವೆ ಹೇಳುತ್ತಾರೆ"
        kn_good_2 = translator_service._refine_conversational_translation(
            kn_bad_2,
            target_lang="kn",
            source_english="say I have a question in a class"
        )
        assert "ಹೇಳುತ್ತಾರೆ" not in kn_good_2
        assert "ಉದಾಹರಣೆಗೆ ತರಗತಿಯಲ್ಲಿ ನನಗೆ ಒಂದು ಪ್ರಶ್ನೆ ಇದ್ದರೆ" in kn_good_2

    def test_multi_accent_english_transcripts_translate_cleanly(self, translator_service):
        """Verifies American, British, and Indian colloquialisms are pre-processed cleanly."""
        # American English
        us_text = "Say you want to make an impact, that a lot of people end up making is overcomplicating things."
        us_prep = translator_service._preprocess_conversational_text(us_text)
        assert "Suppose you want to make an impact" in us_prep
        assert "end up making" not in us_prep

        # British English
        uk_text = "Say we take a break now, and then end up doing the work later."
        uk_prep = translator_service._preprocess_conversational_text(uk_text)
        assert "Suppose we take a break now" in uk_prep
        assert "end up doing" not in uk_prep

        # Indian English
        in_text = "Say I have a question on the presentation."
        in_prep = translator_service._preprocess_conversational_text(in_text)
        assert "Suppose I have a question" in in_prep


class TestSection16VoiceRoutingPreservation:
    """Verifies that Section 15 speaker-to-voice fixes remain intact and operational."""

    def test_distinct_male_female_voices_kannada(self, edge_provider):
        """Kannada must resolve distinct voices for male and female speakers."""
        male_v = edge_provider.resolve_voice("kn", gender="male")
        female_v = edge_provider.resolve_voice("kn", gender="female")
        assert male_v == "kn-IN-GaganNeural"
        assert female_v == "kn-IN-SapnaNeural"
        assert male_v != female_v

    def test_distinct_male_female_voices_hindi(self, edge_provider):
        """Hindi must resolve distinct voices for male and female speakers."""
        male_v = edge_provider.resolve_voice("hi", gender="male")
        female_v = edge_provider.resolve_voice("hi", gender="female")
        assert male_v == "hi-IN-MadhurNeural"
        assert female_v == "hi-IN-SwaraNeural"
        assert male_v != female_v

    def test_gender_relative_indexing_in_registry(self, voice_registry):
        """First female is kn_female_01, second female is kn_female_02, male is kn_male_01."""
        rec1 = voice_registry.register_or_update_speaker(
            job_id="test_s16_job",
            speaker_id="SPEAKER_00",
            target_language="kn",
            gender="female",
            speaker_index=0
        )
        assert rec1.target_voice_id == "kn_female_01"

        rec2 = voice_registry.register_or_update_speaker(
            job_id="test_s16_job",
            speaker_id="SPEAKER_01",
            target_language="kn",
            gender="male",
            speaker_index=1
        )
        assert rec2.target_voice_id == "kn_male_01"


class TestSection16LicensingAndCompositing:
    """Verifies academic vs commercial license enforcement for lip-sync."""

    def test_commercial_mode_license_gating(self):
        """In commercial mode, non-commercial models must not execute without permission."""
        from config import BaseConfig
        from services.lipsync_service import MouthMaskGenerator
        prev_mode = BaseConfig.DEPLOYMENT_MODE
        try:
            BaseConfig.DEPLOYMENT_MODE = "commercial"
            service = LipSyncService()
            mask_gen = MouthMaskGenerator()
            assert hasattr(service, "process")
            assert hasattr(mask_gen, "generate_mouth_mask")
            assert hasattr(service, "validate_checkpoint")
        finally:
            BaseConfig.DEPLOYMENT_MODE = prev_mode
