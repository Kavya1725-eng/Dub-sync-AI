# DubSync AI — Emergency Production E2E Implementation Plan

**Document ID:** `reports/FINAL_E2E_IMPLEMENTATION_PLAN.md`  
**Date:** October 3, 2026  
**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, PyTorch CUDA 12.4, Compute 8.6)  
**Objective:** Unified General-Purpose End-to-End Automatic Video Dubbing System (English -> Hindi / Kannada)

---

## 1. Architectural Component Inspection & Reuse Matrix

| CURRENT_COMPONENT | CURRENT_MODEL | REUSE_OR_REPLACE | REASON | MODEL_SOURCE | LICENSE | GPU_SUPPORT |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Video Ingestion & Validation** | OpenCV / FFprobe Stream Inspection (`VideoSplitterService`, `AudioExtractorService`) | **REUSE** | Strictly validates container, stream decodability, duration $\le 25$ min, and partitions videos into 0–10m, 10–20m, 20–25m segments. | Local FFmpeg 7.1 / OpenCV | LGPL-2.1+ / Apache-2.0 | CPU (FFmpeg multi-threaded) |
| **Audio Extraction** | FFmpeg 16kHz Mono PCM WAV (`AudioExtractorService`) | **REUSE** | Fast, lossless extraction of standardized 16kHz 16-bit mono audio required by downstream ML models. | FFmpeg 7.1 Binary | LGPL-2.1+ | CPU |
| **Speech Recognition (ASR)** | Faster-Whisper (`base` / `medium`) with word/segment timestamps + VAD (`ASRService`) | **REUSE & ENHANCE** | Highly accurate transcription with exact word & segment timestamps; CTranslate2 FP16 on CUDA with English language gating. | `SYSTRAN/faster-whisper` (HuggingFace) | MIT / Apache-2.0 | ✅ CUDA FP16 (RTX 3050) |
| **Speaker Diarization** | Local Acoustic Clustering + Energy/Spectral Profiler (`SpeakerDiarizationService`) | **REUSE & ENHANCE** | Robust multi-speaker segmentation (1, 2, 3, 4+ speakers) without requiring gated HuggingFace tokens at runtime; outputs `SPEAKER_00`, `SPEAKER_01`, etc. | Internal DSP / `scikit-learn` | BSD-3-Clause | ✅ CUDA Accelerated |
| **Speaker Voice Classification** | Acoustic F0 Fundamental Frequency + Formant Pitch Profiler (`SpeakerClassifierService`) | **REUSE** | Classifies vocal acoustic characteristics (pitch, formant resonances) strictly from audio waveforms (never from visual appearance/gender). | Local DSP / Librosa | ISC / MIT | ✅ CUDA / CPU |
| **Global Speaker Identity & Registry** | `VoiceCloneRegistry` & `VoiceProfileService` | **REUSE** | Maps acoustic speakers to persistent `GLOBAL_SPEAKER_00`, `GLOBAL_SPEAKER_01` across scene cuts and 10-minute segment boundaries. | DubSync Core Service | Proprietary / Apache-2.0 | N/A (Memory / DB) |
| **Translation Normalization** | `CustomDictionaryService` | **REUSE** | Protects named entities, brands, numbers, technical terms, and custom user terms before neural translation. | Local Registry | MIT | CPU |
| **Neural Translation** | NLLB-200-Distilled-600M (`TranslatorService`) with IndicTrans2 Fallback | **REUSE** | State-of-the-art translation from English into Hindi (`hi`) and Kannada (`kn`) preserving segment boundaries and timestamps. | `facebook/nllb-200-distilled-600M` | CC-BY-NC-4.0 (Research) / MIT Adapter | ✅ CUDA FP16 / CTranslate2 |
| **Target Speech Synthesis (TTS)** | Pluggable Multi-Voice Indic TTS (`TTSService`, `IndicTTSService`, `gTTS`, `KokoroProvider`) | **REUSE** | Generates target-language speech per speaker turn with consistent voice assignments (Hindi/Kannada male & female voices). | Local Providers / gTTS / AI4Bharat | Apache-2.0 / MIT | ✅ CUDA / CPU |
| **Timing Alignment & Pause Preservation** | `DurationController`, `TimingAlignerService`, `AudioAssemblyService` | **REUSE** | Full master canvas assembly maintaining exact speech start/end, pause preservation, and bounded tempo adjustment (0.8x–1.25x). | DubSync Core DSP | MIT / BSD-3-Clause | CPU (librosa / pydub / FFmpeg) |
| **Visual Face Tracking** | `VisualSpeakerTrackingService` with Multi-Face Trajectory Builder | **REUSE & ENHANCE** | Tracks visual face bounding boxes (`FACE_TRACK_00`, `FACE_TRACK_01`, etc.) across video frames, camera cuts, and zoom changes. | OpenCV DNN / Haar Cascade | Apache-2.0 / BSD | ✅ CUDA / CPU |
| **Active Speaker Association** | Temporal Overlap & Voice-to-Face Spatial Matcher (`VisualSpeakerTrackingService`) | **REUSE** | Maps acoustic speaker turns (`SPEAKER_00`) to visual face tracks based on temporal speech evidence, not appearance. | DubSync Core Service | MIT | CPU |
| **Neural Lip Synchronization** | Wav2Lip-SD-GAN (`LipSyncService` / `Wav2LipProvider`) | **REUSE & ENHANCE** | Real neural pixel synthesis modifying only the active speaker's mouth region while keeping background and inactive faces untouched. | Local Checkpoint (`Wav2Lip-SD-GAN.pt`) | Academic/Non-Commercial | ✅ CUDA FP16 (RTX 3050) |
| **Global Master Timeline** | `GlobalTimelineService` | **REUSE** | Orchestrates global timestamps, partition slicing (0-10m, 10-20m, 20-25m), and output segment generation. | DubSync Core Service | MIT | N/A |
| **Final Video/Audio Verification Gate** | `validate_final_audio_file` & `validate_final_video_file` (`DubbingPipelineService`) | **REUSE** | Independent FFprobe streams probe and full FFmpeg packet decode test to guarantee playable, synchronized, non-corrupted MP4 outputs. | FFprobe / FFmpeg 7.1 | LGPL-2.1+ | CPU |

---

## 2. Execution Pipeline Workflow

```
[Uploaded English Video (<=25 min)]
               │
               ▼
   [Audio Extraction: 16kHz PCM]
               │
               ▼
   [Faster-Whisper ASR + VAD] ──> Extracts English Segments + Timestamps
               │
               ├────────────────────────────────────────┐
               ▼                                        ▼
 [Acoustic Diarization & Speaker ID]        [Visual Multi-Face Tracking]
               │                                        │
               ▼                                        ▼
   [Voice Profile Classification]          [Camera Cut & Track Smoothing]
               │                                        │
               ├────────────────────────────────────────┘
               ▼
 [Active Speaker-to-Face Association]
               │
               ▼
 [Custom Dictionary & Text Normalization]
               │
               ▼
 [Neural Translation: English -> Hindi/Kannada]
               │
               ▼
 [Speaker-Consistent TTS Generation (Per-Speaker Voice)]
               │
               ▼
 [Duration Alignment & Pause Preservation on Master Canvas]
               │
               ▼
 [HARD SAFETY GATE: Physical Aligned Audio Verification (FINAL_AUDIO_VERIFIED)]
               │
               ▼
 [Selective Neural Lip-Sync (Active Mouth Region Only)]
               │
               ▼
 [Dynamic Partitioning & Output Generation: segment_01.mp4, segment_02.mp4, dubbed_complete.mp4]
               │
               ▼
 [Final Independent Audio/Video Validation Gate]
               │
               ▼
          [COMPLETED]
```

---

## 3. Memory & GPU Management Strategy

1. **GPU Allocation (6 GB VRAM RTX 3050):**
   - ASR (Faster-Whisper): Loads in FP16 on CUDA (~1.2 GB VRAM), unloads/clears cache after transcription.
   - Translation (NLLB-200 / IndicTrans2): Executes in FP16 (~1.8 GB VRAM), cleans up.
   - Wav2Lip-SD-GAN Neural Lip Sync: Runs in batched mode (batch_size=16 to 48) on CUDA (~2.2 GB VRAM).
2. **Explicit VRAM Safeguards:**
   - Call `torch.cuda.empty_cache()` between pipeline stages.
   - Guard against simultaneous heavy model residency.
   - Graceful fallback logging if VRAM pressure exceeds threshold.

---

## 4. Implementation Steps

1. **Verify `VisualSpeakerTrackingService`:** Ensure multi-track handling seamlessly integrates with active speaker detection and handles scene cuts without resetting `GLOBAL_SPEAKER` identities.
2. **Verify `DubbingPipelineService` & Orchestrator:** Ensure end-to-end execution path processes arbitrary uploaded videos with all 14 stages, pause preservation, multi-speaker voice assignment, and 10-10-5 segmentation.
3. **Execute Full E2E Video Dubbing on `two_person_test.mp4`:** Run the real end-to-end pipeline with target language Hindi (`hi`) and verify full completion, neural lip sync, and segment creation.
4. **Execute Full E2E Video Dubbing on Second Real Video (`Screen Recording 2026-10-02 133317.mp4`):** Confirm generalizability across different videos without hardcoding.
5. **Run PyTest Test Suite:** Confirm all 277+ unit and integration tests pass.
6. **Generate Final Deliverables:** Produce `reports/FINAL_E2E_PRODUCTION_VALIDATION.md` and `reports/FINAL_E2E_PRODUCTION_METRICS.json`.
