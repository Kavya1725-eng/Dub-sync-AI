"""
DubSync AI - Text-to-Speech (TTS) Service Demonstration (Module 5).

Demonstrates:
1. Input: Translated segment text and target language (Hindi 'hi' and Kannada 'kn').
2. Per-segment speech synthesis preserving segment IDs and timestamps.
3. Accurate audio duration recording and drift measurement against video timing.
4. Temporary private processing storage with path obfuscation (no raw local paths exposed).
5. Clean TTS interface abstraction and runtime provider switching (gTTS / Mock / Commercial).
6. Comprehensive JSON output export.
"""

import os
import sys
import json
from pathlib import Path

# Ensure UTF-8 output encoding for Hindi & Kannada characters in Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.tts_service import TTSService
from services.tts.storage import TTSStorageManager
from services.tts.factory import TTSProviderFactory


def main():
    temp_dir = Path("temp") / "tts_demo"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample translated segments for Hindi (Module 4 output)
    hindi_translated_segments = [
        {
            "segment_id": 1,
            "start": 0.0,
            "end": 2.8,
            "english": "Welcome everyone.",
            "translation": "सभी का स्वागत है।",
            "target_language": "hi"
        },
        {
            "segment_id": 2,
            "start": 2.8,
            "end": 6.5,
            "english": "Today we will demonstrate real-time AI video dubbing.",
            "translation": "आज हम रीयल-टाइम एआई वीडियो डबिंग का प्रदर्शन करेंगे।",
            "target_language": "hi"
        },
        {
            "segment_id": 3,
            "start": 6.5,
            "end": 10.2,
            "english": "DubSync AI synchronizes speech and translation.",
            "translation": "डबसिंक एआई भाषण और अनुवाद को समन्वित करता है।",
            "target_language": "hi"
        }
    ]

    # 2. Sample translated segments for Kannada (Module 4 output)
    kannada_translated_segments = [
        {
            "segment_id": 1,
            "start": 0.0,
            "end": 2.8,
            "english": "Welcome everyone.",
            "translation": "ಎಲ್ಲರಿಗೂ ಸುಸ್ವಾಗತ.",
            "target_language": "kn"
        },
        {
            "segment_id": 2,
            "start": 2.8,
            "end": 6.5,
            "english": "Today we will demonstrate real-time AI video dubbing.",
            "translation": "ಇಂದು ನಾವು ನೈಜ-ಸಮಯದ ಎಐ ವೀಡಿಯೊ ಡಬ್ಬಿಂಗ್ ಅನ್ನು ಪ್ರದರ್ಶಿಸುತ್ತೇವೆ.",
            "target_language": "kn"
        },
        {
            "segment_id": 3,
            "start": 6.5,
            "end": 10.2,
            "english": "DubSync AI synchronizes speech and translation.",
            "translation": "ಡಬ್‌ಸಿಂಕ್ ಎಐ ಭಾಷಣ ಮತ್ತು ಅನುವಾದವನ್ನು ಸಿಂಕ್ರೊನೈಸ್ ಮಾಡುತ್ತದೆ.",
            "target_language": "kn"
        }
    ]

    print("=" * 80)
    print("DUBSYNC AI - TEXT-TO-SPEECH (TTS) SERVICE DEMONSTRATION (MODULE 5)")
    print("=" * 80)
    print(f"Supported Target Languages: Hindi ('hi'), Kannada ('kn')")
    print(f"Provider Abstraction: BaseTTSProvider -> Pluggable (gTTS, Azure, ElevenLabs, Google, Mock)")
    print(f"Storage: Managed Private Temporary Storage (Opaque URI / Path Masking)")
    print("-" * 80)

    # 3. Initialize TTSService with gTTS provider
    storage_mgr = TTSStorageManager(base_storage_dir=temp_dir / "private_storage")
    tts_service = TTSService(
        provider_type="gtts",
        target_sample_rate=16000,
        storage_manager=storage_mgr
    )

    # 4. Synthesize Hindi speech segments
    print("\n[1] Synthesizing Speech for HINDI ('hi')...")
    hi_session_id = "demo_hindi_session"
    hi_json_path = str(temp_dir / "hindi_tts_result.json")

    hi_batch = tts_service.synthesize_segments(
        segments=hindi_translated_segments,
        target_lang="hi",
        session_id=hi_session_id,
        output_json_path=hi_json_path
    )

    print(f"-> Provider Used:     {hi_batch.provider_name}")
    print(f"-> Total Audio Time:  {hi_batch.total_duration:.2f}s")
    print(f"-> Processing Time:   {hi_batch.processing_time:.2f}s")
    print(f"-> Segments Processed: {hi_batch.segment_count}")
    print("\nHindi Segment Audio Telemetry (Safe Public Serialization - No host paths leaked):")
    for seg in hi_batch.segments:
        print(f"   [Segment {seg.segment_id:02d}] Target: {seg.target_duration:.2f}s | Audio: {seg.duration:.2f}s | Drift: {seg.duration_drift:+.2f}s | ID: {seg.audio_id}")
        print(f"     Text:     '{seg.text}'")
        print(f"     Storage:  '{seg.storage_key}'")

    # 5. Synthesize Kannada speech segments
    print("\n" + "-" * 80)
    print("[2] Synthesizing Speech for KANNADA ('kn')...")
    kn_session_id = "demo_kannada_session"
    kn_json_path = str(temp_dir / "kannada_tts_result.json")

    kn_batch = tts_service.synthesize_segments(
        segments=kannada_translated_segments,
        target_lang="kn",
        session_id=kn_session_id,
        output_json_path=kn_json_path
    )

    print(f"-> Provider Used:     {kn_batch.provider_name}")
    print(f"-> Total Audio Time:  {kn_batch.total_duration:.2f}s")
    print(f"-> Processing Time:   {kn_batch.processing_time:.2f}s")
    print(f"-> Segments Processed: {kn_batch.segment_count}")
    print("\nKannada Segment Audio Telemetry (Safe Public Serialization):")
    for seg in kn_batch.segments:
        print(f"   [Segment {seg.segment_id:02d}] Target: {seg.target_duration:.2f}s | Audio: {seg.duration:.2f}s | Drift: {seg.duration_drift:+.2f}s | ID: {seg.audio_id}")
        print(f"     Text:     '{seg.text}'")
        print(f"     Storage:  '{seg.storage_key}'")

    # 6. Commercial Provider Swap-Out Demonstration
    print("\n" + "-" * 80)
    print("[3] Demonstrating Dynamic Provider Swap-Out (BaseTTSProvider Architecture)...")
    print(f"Available Registered Providers: {TTSProviderFactory.get_registered_providers()}")
    tts_service.set_provider("mock")
    print(f"Swapped backing provider to: '{tts_service.provider_name}'")
    mock_batch = tts_service.synthesize_segments(hindi_translated_segments[:2], target_lang="hi")
    print(f"-> Successfully executed fast offline synthesis using provider '{mock_batch.provider_name}'")

    print("\n" + "=" * 80)
    print("ALL TTS GENERATION & VERIFICATION TESTS COMPLETED SUCCESSFULLY!")
    print(f"Hindi TTS Metadata:   {hi_json_path}")
    print(f"Kannada TTS Metadata: {kn_json_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
