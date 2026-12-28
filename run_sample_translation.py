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

from services.translator_service import TranslatorService


def main():
    temp_dir = Path("temp") / "translation_demo"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample input speech segments from ASR transcription
    sample_segments = [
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
            "end": 10.2,
            "text": "DubSync AI synchronizes speech and translation."
        }
    ]

    print("=" * 70)
    print("DUBSYNC AI - NLLB-200 NEURAL TRANSLATION SERVICE DEMONSTRATION")
    print("=" * 70)
    print(f"Input Segments Count: {len(sample_segments)}")
    print(f"Source Language: English ('en' / 'eng_Latn')")
    print(f"Supported Targets: Hindi ('hi'), Kannada ('kn')")
    print("-" * 70)

    # 2. Initialize reusable TranslatorService
    translator = TranslatorService(
        model_name="facebook/nllb-200-distilled-600M",
        device="cpu",
        max_length=256,
        num_beams=2
    )

    # 3. Translate to Hindi ('hi')
    print("\n[1] Translating speech segments to HINDI ('hi' -> 'hin_Deva')...")
    hi_json_path = str(temp_dir / "hindi_translation.json")
    hi_result = translator.translate_full(
        segments=sample_segments,
        target_lang="hi",
        output_json_path=hi_json_path
    )

    print(f"-> Hindi translation completed in {hi_result.duration:.2f}s")
    print(f"-> Full English: \"{hi_result.full_english}\"")
    print(f"-> Full Hindi:   \"{hi_result.full_translation}\"")
    print("\nHindi Segment Structure:")
    print(json.dumps(hi_result.to_segments_list(), indent=2, ensure_ascii=False))

    # 4. Translate to Kannada ('kn')
    print("\n" + "-" * 70)
    print("[2] Translating speech segments to KANNADA ('kn' -> 'kan_Knda')...")
    kn_json_path = str(temp_dir / "kannada_translation.json")
    kn_result = translator.translate_full(
        segments=sample_segments,
        target_lang="kn",
        output_json_path=kn_json_path
    )

    print(f"-> Kannada translation completed in {kn_result.duration:.2f}s")
    print(f"-> Full English: \"{kn_result.full_english}\"")
    print(f"-> Full Kannada: \"{kn_result.full_translation}\"")
    print("\nKannada Segment Structure:")
    print(json.dumps(kn_result.to_segments_list(), indent=2, ensure_ascii=False))

    print("\n" + "=" * 70)
    print("All translation outputs successfully validated and saved!")
    print(f"Hindi output saved to:   {hi_json_path}")
    print(f"Kannada output saved to: {kn_json_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
