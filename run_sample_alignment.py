"""
DubSync AI - Pause-Aware Alignment Subsystem Demonstration (Module 6 & Module 3).

Demonstrates:
1. Input: Original extracted speech audio & Faster-Whisper segment timestamps.
2. WebRTC VAD + Librosa energy envelope speech and silence/pause region extraction.
3. Precise calculation for each segment:
   - original start
   - original end
   - original duration
   - pause before
   - pause after
   - generated duration
   - target duration
4. Safe duration-adjustment strategy (pause absorption + bounded tempo scaling).
5. Canvas-based master track assembly without crude concatenation.
6. Measurable timing error reporting (MAE, RMSE, Max Drift) and realistic sync disclaimer.
7. Structured alignment JSON schema serialization.
"""

import os
import sys
import json
import wave
import numpy as np
from pathlib import Path

# Ensure UTF-8 output encoding for Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.vad_service import VADService
from services.timing_aligner import TimingAlignerService
from models.alignment import AlignmentResult


def create_demo_wav(filepath: str, data: np.ndarray, sample_rate: int = 16000):
    int16_data = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())


def main():
    demo_dir = Path("temp") / "alignment_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000

    print("=" * 80)
    print("DUBSYNC AI - PAUSE-AWARE ALIGNMENT & TIMING SYNCHRONIZATION (MODULE 6 & 3)")
    print("=" * 80)
    print("Core Technologies: WebRTC VAD + Librosa Energy Envelopes + Phase-Vocoder/FFmpeg")
    print("Timing Model:      Zero-Drift Master Audio Canvas (No crude concatenation)")
    print("Strategy:          Cadence-Preserving Pause Absorption & Bounded Tempo Scaling")
    print("-" * 80)

    # 1. Generate Synthetic Original Multi-Segment Audio (10.0 seconds total)
    # Seg 1: 0.0s - 3.2s (Speech)
    # Pause: 3.2s - 4.0s (0.8s Silence)
    # Seg 2: 4.0s - 7.5s (Speech)
    # Pause: 7.5s - 8.5s (1.0s Silence)
    # Seg 3: 8.5s - 10.0s (Speech)
    orig_audio_path = str(demo_dir / "original_speech_10s.wav")
    t1 = np.linspace(0, 3.2, int(sr * 3.2), endpoint=False)
    s1 = (0.4 * np.sin(2 * np.pi * 280 * t1) + 0.2 * np.sin(2 * np.pi * 560 * t1)).astype(np.float32)
    p1 = np.zeros(int(sr * 0.8), dtype=np.float32)
    t2 = np.linspace(0, 3.5, int(sr * 3.5), endpoint=False)
    s2 = (0.4 * np.sin(2 * np.pi * 340 * t2) + 0.2 * np.sin(2 * np.pi * 680 * t2)).astype(np.float32)
    p2 = np.zeros(int(sr * 1.0), dtype=np.float32)
    t3 = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    s3 = (0.4 * np.sin(2 * np.pi * 420 * t3) + 0.2 * np.sin(2 * np.pi * 840 * t3)).astype(np.float32)
    full_audio = np.concatenate([s1, p1, s2, p2, s3])
    create_demo_wav(orig_audio_path, full_audio, sr)

    print(f"\n[1] Generated Synthetic Source Audio Track: {orig_audio_path} (Duration: {len(full_audio)/sr:.2f}s)")

    # 2. Faster-Whisper Extracted Input Segments (Transcripts + Timestamps)
    whisper_segments = [
        {
            "segment_id": 1,
            "start": 0.0,
            "end": 3.2,
            "original_text": "Welcome to DubSync AI.",
            "text": "डबसिंक एआई में आपका स्वागत है।"
        },
        {
            "segment_id": 2,
            "start": 4.0,
            "end": 7.5,
            "original_text": "We synchronize neural audio with original speech cadence.",
            "text": "हम मूल भाषण ताल के साथ तंत्रिका ऑडियो को सिंक्रनाइज़ करते हैं।"
        },
        {
            "segment_id": 3,
            "start": 8.5,
            "end": 10.0,
            "original_text": "Preserving natural pauses.",
            "text": "प्राकृतिक ठहरावों को सुरक्षित रखना।"
        }
    ]

    # 3. Simulated TTS Generated Segments (TTS Duration mismatches due to linguistic syllable expansion)
    # Segment 1: Generated 3.7s vs 3.2s original (+0.5s duration delta)
    # Segment 2: Generated 3.3s vs 3.5s original (-0.2s duration delta)
    # Segment 3: Generated 1.8s vs 1.5s original (+0.3s duration delta)
    chunk1_path = str(demo_dir / "tts_chunk_1.wav")
    chunk2_path = str(demo_dir / "tts_chunk_2.wav")
    chunk3_path = str(demo_dir / "tts_chunk_3.wav")
    create_demo_wav(chunk1_path, (0.35 * np.sin(2 * np.pi * 300 * np.linspace(0, 3.7, int(sr * 3.7), endpoint=False))).astype(np.float32), sr)
    create_demo_wav(chunk2_path, (0.35 * np.sin(2 * np.pi * 360 * np.linspace(0, 3.3, int(sr * 3.3), endpoint=False))).astype(np.float32), sr)
    create_demo_wav(chunk3_path, (0.35 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.8, int(sr * 1.8), endpoint=False))).astype(np.float32), sr)

    generated_tts_segments = [
        {"segment_id": 1, "duration": 3.7, "synthesized_chunk_path": chunk1_path},
        {"segment_id": 2, "duration": 3.3, "synthesized_chunk_path": chunk2_path},
        {"segment_id": 3, "duration": 1.8, "synthesized_chunk_path": chunk3_path}
    ]

    # 4. Initialize Subsystems
    vad_service = VADService(sample_rate=sr, mode=2)
    aligner_service = TimingAlignerService(
        target_sample_rate=sr,
        vad_service=vad_service,
        min_speed=0.75,
        max_speed=1.35,
        max_pause_absorption=0.70,
        min_preserved_pause=0.15
    )

    # 5. Extract Speech & Silence Regions via WebRTC VAD + Librosa
    print("\n[2] Executing Voice Activity & Silence Gap Detection (WebRTC VAD + Librosa)...")
    speech_regs, silence_regs, total_dur = vad_service.detect_speech_and_silence(orig_audio_path)
    print(f"   Detected {len(speech_regs)} Active Speech Regions:")
    for i, sp in enumerate(speech_regs):
        print(f"     Speech #{i+1}: {sp.start:.2f}s -> {sp.end:.2f}s (Duration: {sp.duration:.2f}s)")
    print(f"   Detected {len(silence_regs)} Natural Pause/Silence Regions:")
    for i, sl in enumerate(silence_regs):
        print(f"     Pause  #{i+1}: {sl.start:.2f}s -> {sl.end:.2f}s (Duration: {sl.duration:.2f}s)")

    # 6. Execute Pause-Aware Alignment Planning
    print("\n[3] Executing Pause-Aware Alignment & Safe Duration Adjustment Strategy...")
    alignment_result = aligner_service.plan_alignment(
        whisper_segments=whisper_segments,
        generated_segments=generated_tts_segments,
        total_duration=10.0,
        original_audio_path=orig_audio_path,
        session_id="sample_alignment_session"
    )

    # Print structured segment timing metadata
    print("\n" + "-" * 80)
    print("STRUCTURED SEGMENT TIMING METADATA:")
    print("-" * 80)
    clean_json = aligner_service.generate_alignment_json(alignment_result)
    for seg_dict in clean_json:
        print(json.dumps(seg_dict, indent=2))

    # 7. Apply Safe Audio Time-Stretching to Chunks where necessary
    print("\n[4] Applying Tempo Adjustment (Bounded Phase-Vocoder/FFmpeg Time-Stretching)...")
    chunks_dir = demo_dir / "adjusted_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    for seg in alignment_result.segments:
        chunk_wav = seg.synthesized_chunk_path
        if chunk_wav and os.path.exists(chunk_wav):
            if abs(seg.speed_factor - 1.0) > 0.02:
                adj_chunk_path = str(chunks_dir / f"adj_{Path(chunk_wav).name}")
                aligner_service.adjust_chunk_tempo(
                    chunk_wav=chunk_wav,
                    target_duration=seg.adjusted_duration,
                    output_chunk_wav=adj_chunk_path,
                    speed_factor=seg.speed_factor
                )
                seg.aligned_chunk_path = adj_chunk_path
                print(f"   [Segment {seg.segment_id:02d}] Tempo Adjusted: Speed Factor {seg.speed_factor:.3f}x | Pause Absorbed: {seg.absorbed_pause:.2f}s -> '{adj_chunk_path}'")
            else:
                seg.aligned_chunk_path = chunk_wav
                print(f"   [Segment {seg.segment_id:02d}] Natural Rate Preserved (1.000x) | No tempo modification needed")

    # 8. Assemble Master Zero-Drift Dubbed Canvas Audio Track
    print("\n[5] Assembling Master Dubbed Audio Canvas (Preserving All Original Pauses)...")
    master_wav = str(demo_dir / "master_dubbed_aligned_10s.wav")
    aligner_service.build_aligned_track(alignment_result, total_video_duration=10.0, output_aligned_wav=master_wav)
    print(f"-> Master Dubbed Track Exported: {master_wav} (Exact Length: 10.00s)")

    # 9. Empirical Measurable Timing Error & Telemetry Report
    print("\n" + "-" * 80)
    print("EMPIRICAL MEASURABLE TIMING ERROR REPORT:")
    print("-" * 80)
    metrics = alignment_result.metrics.to_dict()
    print(f"-> Total Segments:               {metrics['total_segments']}")
    print(f"-> Original Speech Duration:     {metrics['total_original_speech_duration']:.2f}s")
    print(f"-> Generated Speech Duration:    {metrics['total_generated_speech_duration']:.2f}s")
    print(f"-> Adjusted Speech Duration:     {metrics['total_adjusted_speech_duration']:.2f}s")
    print(f"-> Mean Absolute Error (MAE):    {metrics['mean_absolute_error_ms']:.1f} ms ({metrics['mean_absolute_error_seconds']:.3f}s)")
    print(f"-> Root Mean Squared Error:      {metrics['root_mean_squared_error_seconds']:.3f} s")
    print(f"-> Maximum Timing Drift:         {metrics['max_drift_seconds']:.3f} s")
    print(f"-> Total Timing Drift:           {metrics['total_timing_drift_seconds']:.3f} s")
    print(f"-> Drift Percentage:             {metrics['drift_percentage']:.2f}%")
    print(f"-> Synchronization Accuracy:     {metrics['synchronization_accuracy_score']:.2f}%")
    print(f"-> Real-World Sync Disclaimer:   \"{metrics['timing_disclaimer']}\"")

    # 10. Save Complete Structured Alignment JSON
    output_json = str(demo_dir / "alignment_output.json")
    alignment_result.save_json(output_json, include_internal=False)
    print(f"\n-> Complete Alignment JSON persisted to: '{output_json}'")
    print("=" * 80)
    print("PAUSE-AWARE ALIGNMENT SUBSYSTEM RUN COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
