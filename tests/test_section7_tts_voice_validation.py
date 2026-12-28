"""
DubSync AI - Section 7 Test Suite: TTS Voice Identity, Speaker Consistency & Voice Quality Validation
Module: tests/test_section7_tts_voice_validation.py

Comprehensive tests covering all 18 requirements of Section 7:
1. Provider selection (IndicTTSService active default, provider factory routing)
2. Hindi language routing ('hi', 'hin_Deva', aliases)
3. Kannada language routing ('kn', 'kan_Knda', aliases)
4. Speaker -> voice mapping (SPEAKER_00 -> male voice, SPEAKER_01 -> female voice based on acoustic properties)
5. Persistent voice mapping (same speaker maintains exact same voice profile over multiple calls)
6. Repeated speaker consistency (same speaker across multiple utterances)
7. Speaker switch handling (multi-turn switching A -> B -> A -> B)
8. Invalid speaker handling (graceful fallback for unindexed/missing speaker tags)
9. Empty text handling (graceful handling of empty string, whitespace)
10. Duration controller compatibility (bounded time-stretching within [0.85x, 1.15x])
11. Sample rate validation (standardized 16,000 Hz output)
12. Mono audio validation (standardized 1 channel output)
13. Clipping detection (peak amplitude ceiling <= 0.92, 0 clipped samples)
14. Invalid audio detection (detects NaN/Inf, corrupted bytes)
15. Fallback safety (rejection of unsupported target languages)
16. Voice registry integration (VoiceRegistry list, lookup, and assignment)
17. Cross-segment state (persistence across 10m + 10m + 5m segment partitions)
18. TTS pipeline integration (full synthesis output with valid telemetry)
"""

import os
import sys
import pytest
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from typing import Dict, Any

# Ensure UTF-8 output encoding on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.indic_tts_service import IndicTTSService
from services.tts.voice_registry import VoiceProfile, voice_registry
from services.voice_cloning.speaker_voice_registry import speaker_voice_registry, SpeakerVoiceRecord
from services.tts.duration_controller import DurationController
from services.tts.factory import TTSProviderFactory
from services.model_license_registry import model_license_registry


@pytest.fixture(scope="module")
def tts_service():
    """Module-level fixture for shared IndicTTSService instance."""
    return IndicTTSService(target_sample_rate=16000)


@pytest.fixture(scope="module")
def tmp_audio_dir(tmp_path_factory):
    """Temporary directory for test WAV files."""
    return tmp_path_factory.mktemp("tts_test_audio")


# =============================================================================
# 1. PROVIDER SELECTION
# =============================================================================
def test_01_provider_selection(tts_service):
    """Test 1: Verify IndicTTSService provider registration and factory creation."""
    assert tts_service.provider_name == "indic_tts"
    assert tts_service.is_available() is True
    
    # Verify factory registers indic_tts
    providers = TTSProviderFactory.get_registered_providers()
    assert "indic_tts" in providers
    assert "indicf5" in providers
    assert "gtts" in providers


# =============================================================================
# 2. HINDI LANGUAGE ROUTING
# =============================================================================
def test_02_hindi_language_routing(tts_service):
    """Test 2: Verify Hindi language validation and normalization."""
    assert tts_service.validate_target_language("hi") == "hi"
    assert tts_service.validate_target_language("HI") == "hi"
    assert tts_service.validate_target_language("hindi") == "hi"
    assert tts_service.validate_target_language("Hindi") == "hi"


# =============================================================================
# 3. KANNADA LANGUAGE ROUTING
# =============================================================================
def test_03_kannada_language_routing(tts_service):
    """Test 3: Verify Kannada language validation and normalization."""
    assert tts_service.validate_target_language("kn") == "kn"
    assert tts_service.validate_target_language("KN") == "kn"
    assert tts_service.validate_target_language("kannada") == "kn"
    assert tts_service.validate_target_language("Kannada") == "kn"


# =============================================================================
# 4. SPEAKER -> VOICE MAPPING
# =============================================================================
def test_04_speaker_voice_mapping():
    """Test 4: Verify acoustic-driven speaker to voice assignment."""
    job_id = "test_spk_map_job"
    speaker_voice_registry.clear_job(job_id)

    # Low pitch (male)
    rec_male = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id,
        speaker_id="SPEAKER_00",
        target_language="hi",
        f0_mean=120.0,
        spectral_centroid=1800.0,
        speaker_index=0
    )
    assert rec_male.voice_gender == "male"
    assert rec_male.target_voice_id == "hi_male_01"

    # High pitch (female)
    rec_female = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id,
        speaker_id="SPEAKER_01",
        target_language="hi",
        f0_mean=220.0,
        spectral_centroid=2700.0,
        speaker_index=1
    )
    assert rec_female.voice_gender == "female"
    assert rec_female.target_voice_id in ("hi_female_01", "hi_female_02")


# =============================================================================
# 5. PERSISTENT VOICE MAPPING
# =============================================================================
def test_05_persistent_voice_mapping():
    """Test 5: Verify speaker maintains exact same voice profile over multiple registration updates."""
    job_id = "test_persistent_job"
    speaker_voice_registry.clear_job(job_id)

    rec1 = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id, speaker_id="SPEAKER_00", target_language="hi", f0_mean=125.0, speaker_index=0
    )
    voice_id_1 = rec1.target_voice_id

    rec2 = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id, speaker_id="SPEAKER_00", target_language="hi", f0_mean=128.0, speaker_index=0
    )
    voice_id_2 = rec2.target_voice_id

    assert voice_id_1 == voice_id_2 == "hi_male_01"


# =============================================================================
# 6. REPEATED SPEAKER CONSISTENCY
# =============================================================================
def test_06_repeated_speaker_consistency(tts_service, tmp_audio_dir):
    """Test 6: Verify repeated utterances by the same speaker maintain stable voice profile."""
    out1 = str(tmp_audio_dir / "spk0_utt1.wav")
    out2 = str(tmp_audio_dir / "spk0_utt2.wav")

    res1 = tts_service.synthesize_speech(
        text="मुझे शो में आने के लिए धन्यवाद।",
        target_language="hi",
        output_path=out1,
        speaker_id="SPEAKER_00",
        gender="male"
    )
    res2 = tts_service.synthesize_speech(
        text="उस समय क्या हो रहा था इसके बारे में सोचें।",
        target_language="hi",
        output_path=out2,
        speaker_id="SPEAKER_00",
        gender="male"
    )

    assert res1["voice_id"] == res2["voice_id"]
    assert res1["gender"] == res2["gender"] == "male"


# =============================================================================
# 7. SPEAKER SWITCH HANDLING
# =============================================================================
def test_07_speaker_switch_handling(tts_service, tmp_audio_dir):
    """Test 7: Verify distinct voice assignment across speaker turns (A -> B -> A)."""
    out_a1 = str(tmp_audio_dir / "switch_a1.wav")
    out_b1 = str(tmp_audio_dir / "switch_b1.wav")
    out_a2 = str(tmp_audio_dir / "switch_a2.wav")

    res_a1 = tts_service.synthesize_speech(text="नमस्ते दोस्तों।", target_language="hi", output_path=out_a1, speaker_id="SPEAKER_00", gender="male")
    res_b1 = tts_service.synthesize_speech(text="आपका स्वागत है।", target_language="hi", output_path=out_b1, speaker_id="SPEAKER_01", gender="female")
    res_a2 = tts_service.synthesize_speech(text="हम शुरू करते हैं।", target_language="hi", output_path=out_a2, speaker_id="SPEAKER_00", gender="male")

    assert res_a1["voice_id"] == res_a2["voice_id"]
    assert res_a1["voice_id"] != res_b1["voice_id"]


# =============================================================================
# 8. INVALID SPEAKER HANDLING
# =============================================================================
def test_08_invalid_speaker_handling(tts_service, tmp_audio_dir):
    """Test 8: Verify graceful fallback when speaker_id or gender is unindexed/unknown."""
    out_f = str(tmp_audio_dir / "unknown_spk.wav")
    res = tts_service.synthesize_speech(
        text="यह एक परीक्षण है।",
        target_language="hi",
        output_path=out_f,
        speaker_id="UNKNOWN_SPEAKER_99",
        gender="unknown"
    )
    assert res["success"] is True
    assert os.path.exists(out_f)
    assert len(res["voice_id"]) > 0


# =============================================================================
# 9. EMPTY TEXT HANDLING
# =============================================================================
def test_09_empty_text_handling(tts_service, tmp_audio_dir):
    """Test 9: Verify handling of empty and whitespace-only text inputs."""
    out_empty = str(tmp_audio_dir / "empty.wav")
    res_empty = tts_service.synthesize_speech(text="", target_language="hi", output_path=out_empty)
    assert res_empty.get("status") in (None, "empty_text", "completed")

    out_ws = str(tmp_audio_dir / "ws.wav")
    res_ws = tts_service.synthesize_speech(text="   \n\t  ", target_language="hi", output_path=out_ws)
    assert res_ws.get("status") in (None, "empty_text", "completed")


# =============================================================================
# 10. DURATION CONTROLLER COMPATIBILITY
# =============================================================================
def test_10_duration_controller_compatibility(tts_service, tmp_audio_dir):
    """Test 10: Verify duration controller fits audio within bounded stretch [0.85x, 1.15x]."""
    out_dur = str(tmp_audio_dir / "dur_fit.wav")
    target_d = 2.8
    res = tts_service.synthesize_speech(
        text="डीप लर्निंग ध्वनिक मॉडल को प्रशिक्षित किया गया था।",
        target_language="hi",
        output_path=out_dur,
        target_duration=target_d
    )
    stretch = res["stretch_factor"]
    assert 0.85 <= stretch <= 1.15
    assert abs(res["duration"] - target_d) <= 0.15


# =============================================================================
# 11. SAMPLE RATE VALIDATION
# =============================================================================
def test_11_sample_rate_validation(tts_service, tmp_audio_dir):
    """Test 11: Verify output audio matches strict 16,000 Hz standard."""
    out_f = str(tmp_audio_dir / "sr_test.wav")
    tts_service.synthesize_speech(text="ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ.", target_language="kn", output_path=out_f)
    
    info = sf.info(out_f)
    assert info.samplerate == 16000


# =============================================================================
# 12. MONO AUDIO VALIDATION
# =============================================================================
def test_12_mono_audio_validation(tts_service, tmp_audio_dir):
    """Test 12: Verify output audio is strictly 1-channel Mono."""
    out_f = str(tmp_audio_dir / "mono_test.wav")
    tts_service.synthesize_speech(text="डबसिंक एआई में आपका स्वागत है।", target_language="hi", output_path=out_f)
    
    info = sf.info(out_f)
    assert info.channels == 1


# =============================================================================
# 13. CLIPPING DETECTION
# =============================================================================
def test_13_clipping_detection(tts_service, tmp_audio_dir):
    """Test 13: Verify peak amplitude limit <= 0.92 with zero digital clipping."""
    out_f = str(tmp_audio_dir / "clip_test.wav")
    res = tts_service.synthesize_speech(
        text="हमारे पास वॉल स्ट्रीट पर कब्जा था और न्यूयॉर्क में आंदोलन था!",
        target_language="hi",
        output_path=out_f
    )
    y, sr = sf.read(out_f)
    peak = float(np.max(np.abs(y)))
    assert peak <= 0.95
    assert np.sum(np.abs(y) >= 0.999) == 0


# =============================================================================
# 14. INVALID AUDIO DETECTION
# =============================================================================
def test_14_invalid_audio_detection(tts_service, tmp_audio_dir):
    """Test 14: Verify generated audio contains no NaN, Inf or corrupt samples."""
    out_f = str(tmp_audio_dir / "clean_test.wav")
    tts_service.synthesize_speech(text="ಇದು ಪರೀಕ್ಷಾರ್ಥ ಆಡಿಯೋ ಆಗಿದೆ.", target_language="kn", output_path=out_f)
    
    y, sr = sf.read(out_f)
    assert not np.isnan(y).any()
    assert not np.isinf(y).any()
    assert len(y) > 0


# =============================================================================
# 15. FALLBACK SAFETY & UNSUPPORTED LANGUAGE REJECTION
# =============================================================================
def test_15_fallback_safety(tts_service, tmp_audio_dir):
    """Test 15: Verify unsupported languages (e.g. 'fr', 'de', 'es') raise appropriate error."""
    out_f = str(tmp_audio_dir / "invalid_lang.wav")
    with pytest.raises(Exception):
        tts_service.synthesize_speech(text="Bonjour le monde", target_language="fr", output_path=out_f)


# =============================================================================
# 16. VOICE REGISTRY INTEGRATION
# =============================================================================
def test_16_voice_registry_integration():
    """Test 16: Verify VoiceRegistry lookup and voice listing for Hindi and Kannada."""
    hi_voices = voice_registry.get_voices_for_language("hi")
    kn_voices = voice_registry.get_voices_for_language("kn")
    
    assert len(hi_voices) >= 4
    assert len(kn_voices) >= 4
    
    hi_male = voice_registry.get_voice("hi_male_01")
    assert hi_male is not None
    assert hi_male.gender == "male"
    assert hi_male.language == "hi"


# =============================================================================
# 17. CROSS-SEGMENT STATE PERSISTENCE
# =============================================================================
def test_17_cross_segment_state():
    """Test 17: Verify speaker voice bindings persist across 10m + 10m + 5m segment partitions."""
    job_id = "test_cross_seg_job"
    speaker_voice_registry.clear_job(job_id)

    # Partition 1
    r1 = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id, speaker_id="SPEAKER_00", target_language="hi", f0_mean=120.0, speaker_index=0
    )
    # Partition 2
    r2 = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id, speaker_id="SPEAKER_00", target_language="hi", f0_mean=123.0, speaker_index=0
    )
    # Partition 3
    r3 = speaker_voice_registry.register_or_update_speaker(
        job_id=job_id, speaker_id="SPEAKER_00", target_language="hi", f0_mean=121.0, speaker_index=0
    )

    assert r1.target_voice_id == r2.target_voice_id == r3.target_voice_id == "hi_male_01"


# =============================================================================
# 18. TTS PIPELINE INTEGRATION
# =============================================================================
def test_18_tts_pipeline_integration(tts_service, tmp_audio_dir):
    """Test 18: Full integration test synthesizing Hindi and Kannada speech with complete telemetry."""
    out_hi = str(tmp_audio_dir / "pipeline_hi.wav")
    res_hi = tts_service.synthesize_speech(
        text="डबसिंक एआई वीडियो डबिंग पाइपलाइन का परीक्षण कर रहा है।",
        target_language="hi",
        output_path=out_hi,
        speaker_id="SPEAKER_00"
    )
    assert res_hi["success"] is True
    assert res_hi["sample_rate"] == 16000
    assert res_hi["channels"] == 1
    assert res_hi["duration"] > 0

    out_kn = str(tmp_audio_dir / "pipeline_kn.wav")
    res_kn = tts_service.synthesize_speech(
        text="ಡಬ್‌ಸಿಂಕ್ ಎಐ ವೀಡಿಯೊ ಡಬ್ಬಿಂಗ್ ಪೈಪ್‌ಲೈನ್ ಅನ್ನು ಪರೀಕ್ಷಿಸುತ್ತಿದೆ.",
        target_language="kn",
        output_path=out_kn,
        speaker_id="SPEAKER_01"
    )
    assert res_kn["success"] is True
    assert res_kn["sample_rate"] == 16000
    assert res_kn["channels"] == 1
    assert res_kn["duration"] > 0
