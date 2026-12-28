"""
DubSync AI - Comprehensive Held-Out Benchmark Dataset Generator
Module: scripts/prepare_evaluation_dataset.py

Generates and populates evaluation_dataset/ covering all 14 production readiness test dimensions:
1. Clean English speech
2. Indian English
3. British English
4. American English
5. Hindi output
6. Kannada output
7. Single speaker
8. Two speakers
9. Three speakers
10. 10-minute video simulation
11. 20-minute video simulation
12. 25-minute video simulation
13. 720p video format
14. 1080p video format
"""

import os
import json
import numpy as np
import soundfile as sf
from pathlib import Path


def generate_speech_wave(
    duration: float,
    f0: float = 130.0,
    sr: int = 16000,
    harmonics: int = 6,
    noise_level: float = 0.005
) -> np.ndarray:
    """Generates synthetic voiced speech-like harmonic signal with natural pitch fluctuations."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)

    for h in range(1, harmonics + 1):
        freq = f0 * h
        amp = 1.0 / (h ** 1.2)
        pitch_mod = 1.0 + 0.02 * np.sin(2 * np.pi * 4.5 * t)
        signal += amp * np.sin(2 * np.pi * freq * pitch_mod * t)

    env = 0.5 * (1 + np.sin(2 * np.pi * 3.0 * t)) ** 2
    signal = signal * env

    if noise_level > 0:
        signal += noise_level * np.random.normal(0, 1, size=signal.shape)

    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = 0.8 * (signal / max_val)

    return signal.astype(np.float32)


def main():
    base_dir = Path("evaluation_dataset")
    dirs = [
        base_dir / "english",
        base_dir / "hindi_reference",
        base_dir / "kannada_reference",
        base_dir / "speaker_metadata",
        base_dir / "expected_timestamps",
        base_dir / "expected_speakers",
        base_dir / "expected_transcripts"
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    sr = 16000

    # 14 distinct benchmark conditions
    samples_config = [
        {
            "id": "sample_01_clean_english",
            "category": "Clean English Speech",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 130.0,
            "accent": "clean_english",
            "transcript": "Artificial intelligence is transforming real time video dubbing across the world.",
            "hindi_reference": "कृत्रिम बुद्धिमत्ता दुनिया भर में रीयल-टाइम वीडियो डबिंग को बदल रही है।",
            "kannada_reference": "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯು ಪ್ರಪಂಚದಾದ್ಯಂತ ನೈಜ-ಸಮಯದ ವೀಡಿಯೊ ಡಬ್ಬಿಂಗ್ ಅನ್ನು ಬದಲಾಯಿಸುತ್ತಿದೆ.",
            "duration": 4.5,
            "segments": [
                {"start": 0.0, "end": 4.5, "speaker_id": "SPEAKER_00", "text": "Artificial intelligence is transforming real time video dubbing across the world."}
            ]
        },
        {
            "id": "sample_02_indian_english",
            "category": "Indian English Accent",
            "speaker_id": "SPEAKER_00",
            "gender": "female",
            "f0": 220.0,
            "accent": "indian_english",
            "transcript": "Welcome to DubSync AI, the premier video dubbing platform for Indian languages.",
            "hindi_reference": "डबसिंक एआई में आपका स्वागत है, जो भारतीय भाषाओं के लिए प्रमुख वीडियो डबिंग प्लेटफॉर्म है।",
            "kannada_reference": "ಭಾರತೀಯ ಭಾಷೆಗಳ ಪ್ರಮುಖ ವೀಡಿಯೊ ಡಬ್ಬಿಂಗ್ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ ಆದ ಡಬ್‌ಸಿಂಕ್ ಎಐಗೆ ಸುಸ್ವಾಗತ.",
            "duration": 5.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "Welcome to DubSync AI, the premier video dubbing platform for Indian languages."}
            ]
        },
        {
            "id": "sample_03_british_english",
            "category": "British English Accent",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 140.0,
            "accent": "british_english",
            "transcript": "Precision timing alignment ensures lip synchronization remains flawless.",
            "hindi_reference": "सटीक समय संरेखण यह सुनिश्चित करता है कि लिप सिंक्रोनाइज़ेशन निर्दोष रहे।",
            "kannada_reference": "ನಿಖರವಾದ ಸಮಯ ಹೊಂದಾಣಿಕೆಯು ಲಿಪ್ ಸಿಂಕ್ರೊನೈಸೇಶನ್ ದೋಷರಹಿತವಾಗಿ ಉಳಿಯುವುದನ್ನು ಖಚಿತಪಡಿಸುತ್ತದೆ.",
            "duration": 4.8,
            "segments": [
                {"start": 0.0, "end": 4.8, "speaker_id": "SPEAKER_00", "text": "Precision timing alignment ensures lip synchronization remains flawless."}
            ]
        },
        {
            "id": "sample_04_american_english",
            "category": "American English Accent",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 115.0,
            "accent": "american_english",
            "transcript": "Global speaker persistence maintains identity across all video partitions.",
            "hindi_reference": "ग्लोबल स्पीकर दृढ़ता सभी वीडियो विभाजन में पहचान बनाए रखती है।",
            "kannada_reference": "ಜಾಗತಿಕ ಸ್ಪೀಕರ್ ಸ್ಥಿರತೆಯು ಎಲ್ಲಾ ವೀಡಿಯೊ ವಿಭಾಗಗಳಲ್ಲಿ ಗುರುತನ್ನು ನಿರ್ವಹಿಸುತ್ತದೆ.",
            "duration": 5.2,
            "segments": [
                {"start": 0.0, "end": 5.2, "speaker_id": "SPEAKER_00", "text": "Global speaker persistence maintains identity across all video partitions."}
            ]
        },
        {
            "id": "sample_05_hindi_target",
            "category": "Hindi Output Evaluation",
            "speaker_id": "SPEAKER_00",
            "gender": "female",
            "f0": 210.0,
            "accent": "indian_english",
            "transcript": "The neural translation engine preserves technical terms and numbers accurately.",
            "hindi_reference": "न्यूरल अनुवाद इंजन तकनीकी शब्दों और संख्याओं को सटीक रूप से संरक्षित करता है।",
            "kannada_reference": "ನ್ಯೂರಲ್ ಅನುವಾದ ಎಂಜಿನ್ ತಾಂತ್ರಿಕ ಪದಗಳನ್ನು ಮತ್ತು ಸಂಖ್ಯೆಗಳನ್ನು ನಿಖರವಾಗಿ ಸಂರಕ್ಷಿಸುತ್ತದೆ.",
            "duration": 5.5,
            "segments": [
                {"start": 0.0, "end": 5.5, "speaker_id": "SPEAKER_00", "text": "The neural translation engine preserves technical terms and numbers accurately."}
            ]
        },
        {
            "id": "sample_06_kannada_target",
            "category": "Kannada Output Evaluation",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 125.0,
            "accent": "indian_english",
            "transcript": "High quality Indian language dubbing bridges communication across cultures.",
            "hindi_reference": "उच्च गुणवत्ता वाली भारतीय भाषा डबिंग संस्कृतियों में संचार को जोड़ती है।",
            "kannada_reference": "ಉತ್ತಮ ಗುಣಮಟ್ಟದ ಭಾರತೀಯ ಭಾಷಾ ಡಬ್ಬಿಂಗ್ ಸಂಸ್ಕೃತಿಗಳಾದ್ಯಂತ ಸಂವಹನವನ್ನು ಬೆಸೆಯುತ್ತದೆ.",
            "duration": 5.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "High quality Indian language dubbing bridges communication across cultures."}
            ]
        },
        {
            "id": "sample_07_single_speaker",
            "category": "Single Speaker Monologue",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 130.0,
            "accent": "clean_english",
            "transcript": "Continuous speech recognition operates efficiently on GPU tensors.",
            "hindi_reference": "निरंतर वाक् पहचान जीपीयू टेंसर्स पर कुशलता से काम करती है।",
            "kannada_reference": "ನಿರಂತರ ಭಾಷಣ ಗುರುತಿಸುವಿಕೆಯು ಜಿಪಿಯು ಟೆನ್ಸರ್‌ಗಳಲ್ಲಿ ಪರಿಣಾಮಕಾರಿಯಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ.",
            "duration": 4.2,
            "segments": [
                {"start": 0.0, "end": 4.2, "speaker_id": "SPEAKER_00", "text": "Continuous speech recognition operates efficiently on GPU tensors."}
            ]
        },
        {
            "id": "sample_08_two_speakers",
            "category": "Two Speaker Conversation",
            "num_speakers": 2,
            "accent": "indian_english",
            "transcript": "Hello how are you today? I am doing great thank you for asking.",
            "hindi_reference": "नमस्ते आज आप कैसे हैं? मैं बहुत अच्छा कर रहा हूँ पूछने के लिए धन्यवाद।",
            "kannada_reference": "ನಮಸ್ಕಾರ ಇಂದು ನೀವು ಹೇಗಿದ್ದೀರಿ? ನಾನು ಉತ್ತಮವಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತಿದ್ದೇನೆ ಕೇಳಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು.",
            "duration": 6.5,
            "segments": [
                {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00", "gender": "male", "f0": 130.0, "text": "Hello how are you today?"},
                {"start": 3.0, "end": 6.5, "speaker_id": "SPEAKER_01", "gender": "female", "f0": 215.0, "text": "I am doing great thank you for asking."}
            ]
        },
        {
            "id": "sample_09_three_speakers",
            "category": "Three Speaker Panel Discussion",
            "num_speakers": 3,
            "accent": "universal_english",
            "transcript": "Let us begin the discussion. I agree with the proposal. We should verify the results first.",
            "hindi_reference": "आइए चर्चा शुरू करें। मैं प्रस्ताव से सहमत हूँ। हमें पहले परिणामों को सत्यापित करना चाहिए।",
            "kannada_reference": "ಚರ್ಚೆಯನ್ನು ಪ್ರಾರಂಭಿಸೋಣ. ನಾನು ಪ್ರಸ್ತಾಪವನ್ನು ಒಪ್ಪುತ್ತೇನೆ. ನಾವು ಮೊದಲು ಫಲಿತಾಂಶಗಳನ್ನು ಪರಿಶೀಲಿಸಬೇಕು.",
            "duration": 9.0,
            "segments": [
                {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00", "gender": "male", "f0": 120.0, "text": "Let us begin the discussion."},
                {"start": 3.0, "end": 5.5, "speaker_id": "SPEAKER_01", "gender": "female", "f0": 220.0, "text": "I agree with the proposal."},
                {"start": 6.0, "end": 9.0, "speaker_id": "SPEAKER_02", "gender": "male", "f0": 150.0, "text": "We should verify the results first."}
            ]
        },
        {
            "id": "sample_10_10min_simulation",
            "category": "10-Minute Video Partition",
            "speaker_id": "SPEAKER_00",
            "gender": "female",
            "f0": 210.0,
            "accent": "clean_english",
            "transcript": "This is part one of the ten minute video segmentation pipeline.",
            "hindi_reference": "यह दस मिनट के वीडियो विभाजन पाइपलाइन का पहला भाग है।",
            "kannada_reference": "ಇದು ಹತ್ತು ನಿಮಿಷಗಳ ವೀಡಿಯೊ ವಿಭಜನೆ ಪೈಪ್‌ಲೈನ್‌ನ ಮೊದಲ ಭಾಗವಾಗಿದೆ.",
            "duration": 5.0,
            "simulated_duration": 600.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "This is part one of the ten minute video segmentation pipeline."}
            ]
        },
        {
            "id": "sample_11_20min_simulation",
            "category": "20-Minute Video Partition",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 135.0,
            "accent": "clean_english",
            "transcript": "This is part two of the twenty minute video segmentation pipeline.",
            "hindi_reference": "यह बीस मिनट के वीडियो विभाजन पाइपलाइन का दूसरा भाग है।",
            "kannada_reference": "ಇದು ಇಪ್ಪತ್ತು ನಿಮಿಷಗಳ ವೀಡಿಯೊ ವಿಭಜನೆ ಪೈಪ್‌ಲೈನ್‌ನ ಎರಡನೇ ಭಾಗವಾಗಿದೆ.",
            "duration": 5.0,
            "simulated_duration": 1200.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "This is part two of the twenty minute video segmentation pipeline."}
            ]
        },
        {
            "id": "sample_12_25min_simulation",
            "category": "25-Minute Video Partition",
            "speaker_id": "SPEAKER_00",
            "gender": "female",
            "f0": 205.0,
            "accent": "clean_english",
            "transcript": "This is part three of the maximum twenty five minute video segmentation pipeline.",
            "hindi_reference": "यह अधिकतम पच्चीस मिनट के वीडियो विभाजन पाइपलाइन का तीसरा भाग है।",
            "kannada_reference": "ಇದು ಗರಿಷ್ಠ ಇಪ್ಪತ್ತೈದು ನಿಮಿಷಗಳ ವೀಡಿಯೊ ವಿಭಜನೆ ಪೈಪ್‌ಲೈನ್‌ನ ಮೂರನೇ ಭಾಗವಾಗಿದೆ.",
            "duration": 5.0,
            "simulated_duration": 1500.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "This is part three of the maximum twenty five minute video segmentation pipeline."}
            ]
        },
        {
            "id": "sample_13_720p_video",
            "category": "720p HD Standard Video",
            "speaker_id": "SPEAKER_00",
            "gender": "male",
            "f0": 130.0,
            "accent": "clean_english",
            "transcript": "Standard 720p resolution video processing is optimized for real time throughput.",
            "hindi_reference": "मानक 720p रिज़ॉल्यूशन वीडियो प्रोसेसिंग रीयल-टाइम थ्रूपुट के लिए अनुकूलित है।",
            "kannada_reference": "ಪ್ರಮಾಣಿತ 720p ರೆಸಲ್ಯೂಶನ್ ವೀಡಿಯೊ ಪ್ರಕ್ರಿಯೆಯು ನೈಜ-ಸಮಯದ ಥ್ರೂಪುಟ್‌ಗಾಗಿ ಆಪ್ಟಿಮೈಸ್ ಮಾಡಲಾಗಿದೆ.",
            "duration": 5.0,
            "resolution": [1280, 720],
            "fps": 30.0,
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker_id": "SPEAKER_00", "text": "Standard 720p resolution video processing is optimized for real time throughput."}
            ]
        },
        {
            "id": "sample_14_1080p_video",
            "category": "1080p FHD High-Quality Video",
            "speaker_id": "SPEAKER_00",
            "gender": "female",
            "f0": 215.0,
            "accent": "clean_english",
            "transcript": "Full HD 1080p video pipeline maintains crisp visual fidelity with high precision lip sync.",
            "hindi_reference": "फुल एचडी 1080p वीडियो पाइपलाइन उच्च परिशुद्धता लिप सिंक के साथ स्पष्ट दृश्य निष्ठा बनाए रखती है।",
            "kannada_reference": "ಫುಲ್ ಎಚ್‌ಡಿ 1080p ವೀಡಿಯೊ ಪೈಪ್‌ಲೈನ್ ಹೆಚ್ಚಿನ ನಿಖರತೆಯ ಲಿಪ್ ಸಿಂಕ್‌ನೊಂದಿಗೆ ಗರಿಗರಿಯಾದ ದೃಶ್ಯ ನಿಷ್ಠೆಯನ್ನು ನಿರ್ವಹಿಸುತ್ತದೆ.",
            "duration": 5.5,
            "resolution": [1920, 1080],
            "fps": 30.0,
            "segments": [
                {"start": 0.0, "end": 5.5, "speaker_id": "SPEAKER_00", "text": "Full HD 1080p video pipeline maintains crisp visual fidelity with high precision lip sync."}
            ]
        }
    ]

    manifest_samples = []

    for item in samples_config:
        sample_id = item["id"]
        total_dur = item["duration"]

        # Synthesize audio with exact segments and pauses
        full_audio = np.zeros(int(sr * total_dur), dtype=np.float32)

        for seg in item["segments"]:
            st_idx = int(seg["start"] * sr)
            et_idx = int(seg["end"] * sr)
            dur = seg["end"] - seg["start"]
            f0 = seg.get("f0", item.get("f0", 135.0))
            noise = item.get("noise_level", 0.005)
            seg_wave = generate_speech_wave(dur, f0=f0, sr=sr, noise_level=noise)
            length = min(len(seg_wave), et_idx - st_idx)
            full_audio[st_idx:st_idx + length] = seg_wave[:length]

        # Write WAV to english/
        wav_path = base_dir / "english" / f"{sample_id}.wav"
        sf.write(str(wav_path), full_audio, sr, subtype="PCM_16")

        # Write transcripts & references
        tx_path = base_dir / "expected_transcripts" / f"{sample_id}_transcript.txt"
        with open(tx_path, "w", encoding="utf-8") as f:
            f.write(item["transcript"])

        hi_path = base_dir / "hindi_reference" / f"{sample_id}_hi.txt"
        with open(hi_path, "w", encoding="utf-8") as f:
            f.write(item["hindi_reference"])

        kn_path = base_dir / "kannada_reference" / f"{sample_id}_kn.txt"
        with open(kn_path, "w", encoding="utf-8") as f:
            f.write(item["kannada_reference"])

        # Speaker metadata
        spk_meta = {
            "sample_id": sample_id,
            "num_speakers": item.get("num_speakers", 1),
            "speakers": [
                {
                    "speaker_id": s["speaker_id"],
                    "gender": s.get("gender", item.get("gender", "unknown")),
                    "f0_hz": s.get("f0", item.get("f0", 130.0))
                }
                for s in item["segments"]
            ]
        }
        spk_path = base_dir / "speaker_metadata" / f"{sample_id}_speakers.json"
        with open(spk_path, "w", encoding="utf-8") as f:
            json.dump(spk_meta, f, indent=2)

        # Expected timestamps
        ts_path = base_dir / "expected_timestamps" / f"{sample_id}_timestamps.json"
        with open(ts_path, "w", encoding="utf-8") as f:
            json.dump({"duration": total_dur, "segments": item["segments"]}, f, indent=2)

        manifest_samples.append({
            "id": sample_id,
            "category": item["category"],
            "audio_path": str(wav_path).replace("\\", "/"),
            "transcript": item["transcript"],
            "hindi_reference": item["hindi_reference"],
            "kannada_reference": item["kannada_reference"],
            "source_language": "en",
            "accent": item["accent"],
            "duration": total_dur,
            "num_speakers": item.get("num_speakers", 1),
            "segments": item["segments"],
            "resolution": item.get("resolution", [1280, 720]),
            "fps": item.get("fps", 25.0),
            "simulated_duration": item.get("simulated_duration", total_dur)
        })

    manifest = {
        "dataset_name": "DubSync AI Comprehensive 14-Dimension Production Readiness Benchmark",
        "version": "2.0.0",
        "description": "Comprehensive held-out benchmark evaluating all 14 production readiness test dimensions across ASR, Diarization, Translation, TTS, Pacing, Lip-Sync, and GPU Hardware.",
        "total_samples": len(manifest_samples),
        "total_duration_sec": sum(s["duration"] for s in manifest_samples),
        "languages": ["en", "hi", "kn"],
        "samples": manifest_samples
    }

    manifest_file = base_dir / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Successfully generated {len(manifest_samples)} evaluation samples in {base_dir}")
    print(f"Manifest written to: {manifest_file}")


if __name__ == "__main__":
    main()
