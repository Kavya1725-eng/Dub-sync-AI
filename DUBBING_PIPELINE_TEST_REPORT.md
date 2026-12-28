# DubSync AI — End-to-End Dubbing Pipeline Test & Verification Report

**Date:** October 1, 2026  
**Pipeline Orchestrator:** `services/dubbing_pipeline.py`  
**Pipeline Verification Status:** **PASSED (100% End-to-End Verified)**  

---

## 1. Executive Summary

The central orchestration service (`services/dubbing_pipeline.py`) has been implemented and successfully integrated with all existing DubSync AI specialized services. The pipeline enforces strict stage sequencing, independent verification gates, atomic metadata persistence, event broadcasting, and isolated per-job storage management.

A live, unmocked end-to-end pipeline run was executed against real English lecture media (`temp/asr_demo/lecture_sample.mp4`), advancing through all 12 stages to produce a verified lip-synchronized output MP4 (`outputs/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/dubbed_hi_lecture_sample.mp4`).

---

## 2. Implementation & Modified Files

| File | Type | Changes & Description |
|---|---|---|
| `services/dubbing_pipeline.py` | **New / Central Orchestrator** | Coordinates the entire dubbing lifecycle. Enforces language gating (English only), stage updates, independent audio and video validation gates, neural Wav2Lip invocation, metadata persistence, event broadcasting, and scratch cleanups. |
| `models/job.py` | **Model Enhancement** | Added `processing_metadata_json: TEXT` column with `get_processing_metadata()` and `set_processing_metadata()` dictionary helpers. |
| `database/db.py` | **Database Migration** | Added `processing_metadata_json` column into SQLite auto-migration schema to ensure backward and forward compatibility. |
| `services/__init__.py` | **Export** | Registered and exported `DubbingPipelineService`, `PipelineStage`, and all pipeline-specific domain exceptions. |
| `routes/api_routes.py` | **Async Dispatch** | Refactored `async_run_pipeline` in API routes to dispatch processing strictly through `DubbingPipelineService(app).run(job_id)` with zero pipeline logic inside Flask route handlers. |
| `tests/test_dubbing_pipeline.py` | **Comprehensive Test Suite** | 20-scenario automated test suite covering success, early rejections, failures at every stage, gate protections, concurrent isolation, and cleanup. |
| `scripts/verify_real_dubbing_pipeline.py` | **Verification Runner** | Real-world unmocked pipeline test harness. |

---

## 3. End-to-End Pipeline Architecture & Lifecycle

```mermaid
graph TD
    A[1. Uploaded Video MP4] --> B[2. Video & Media Validation]
    B --> C[3. Audio Extraction 16kHz Mono WAV]
    C --> D[4. Faster-Whisper ASR & Language Gating]
    D -- Non-English --> D_Fail[FAIL: Non-English Audio Rejected]
    D -- English Confirmed --> E[5. NLLB-200 Machine Translation]
    E --> F[6. WebRTC VAD & Librosa Pause Detection]
    F --> G[7. TTS Speech Synthesis]
    G --> H[8. TimingAligner & Bounded Tempo Correction]
    H --> I[9. AudioAssemblyService Master Audio Assembly]
    I --> J{10. Hard Safety Gate: FINAL_AUDIO_VERIFIED}
    J -- Audio Failed / Drifted --> J_Fail[FAIL: Wav2Lip Blocked]
    J -- FFprobe & FFmpeg Decode PASS --> K[11. Neural Wav2Lip Lip Synchronization]
    K --> L{12. Hard Safety Gate: Final MP4 Validation}
    L -- Video/Audio Corrupt --> L_Fail[FAIL: Job Marked FAILED]
    L -- FFprobe & FFmpeg Decode PASS --> M[13. Metadata Persistence & Status: COMPLETED]
    M --> N[14. Scratch Directory Cleanup]
```

---

## 4. Pipeline Stages & Progress Mapping

| Stage Name | Canonical Constant | Progress Value | Metric Basis |
|---|---|---|---|
| **QUEUED** | `QUEUED` | 0% | Initial state upon job creation |
| **UPLOADING** | `UPLOADING` | 5% | Upload validation & size probe |
| **EXTRACTING_AUDIO** | `EXTRACTING_AUDIO` | 15% | FFmpeg 16kHz mono WAV extraction |
| **TRANSCRIBING** | `TRANSCRIBING` | 30% | Faster-Whisper segment duration & word alignments |
| **TRANSLATING** | `TRANSLATING` | 45% | NLLB-200 segment translation to Hindi/Kannada |
| **DETECTING_PAUSES** | `DETECTING_PAUSES` | 55% | WebRTC VAD + Librosa speech/silence segment metrics |
| **GENERATING_SPEECH** | `GENERATING_SPEECH` | 65% | TTS audio generation per translated chunk |
| **ALIGNING_AUDIO** | `ALIGNING_AUDIO` | 75% | Cadence alignment & master WAV timeline assembly |
| **LIP_SYNC** | `LIP_SYNC` | 85% – 95% | Wav2Lip processed video frames / total frames |
| **FINALIZING** | `FINALIZING` | 98% | FFprobe stream probe & FFmpeg decode verification |
| **COMPLETED** | `COMPLETED` | 100% | Full pipeline success & metadata persisted |
| **FAILED** | `FAILED` | Retained (0%) | Failure captured with user-safe error message |

---

## 5. Real End-to-End Execution Results (Unmocked)

### Input Media & Job Parameters
- **Source Video:** `temp/asr_demo/lecture_sample.mp4`
- **File Size:** `134,209 bytes`
- **Input Resolution & FPS:** `640x360 @ 25.0 FPS`
- **Original Duration:** `7.000 seconds`
- **Job ID:** `bc5e6010-e3a5-4106-86fe-b8bb386bfd05`
- **Target Language:** `Hindi (hi -> hin_Deva)`

---

### Stage-by-Stage Telemetry

#### Stage 1: Ingestion & Validation
- **Status:** Passed
- **Probed Duration:** 7.00s (within 0.05s – 1500s limits)
- **Container / Codec:** H.264 / AAC

#### Stage 2: Audio Extraction
- **Status:** Passed
- **Output File:** `temp/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/extracted_audio_bc5e6010-e3a5-4106-86fe-b8bb386bfd05.wav`
- **Format:** 16,000 Hz, Mono, PCM 16-bit

#### Stage 3: ASR & Language Gating
- **Model:** Faster-Whisper `base` (int8 on CPU)
- **Detected Language:** `en` (English)
- **Language Confidence:** `100.0%`
- **Transcript Segment Count:** `1`
- **Source Text:** `"Welcome to this DubSync AI demonstration, showcasing automated speech dubbing and lip synchronization."`

#### Stage 4: Translation
- **Model:** `facebook/nllb-200-distilled-600M` (device: `cpu`)
- **Translated Segment Count:** `1`
- **Hindi Translation:** `"Dubsync एआई प्रदर्शन में आपका स्वागत है, जो स्वचालित भाषण डबिंग और होंठ सिंक्रनाइज़ेशन प्रदर्शित करता है।"`
- **Translation Elapsed Time:** `8.98s`

#### Stage 5: Pause & Speech Detection
- **VAD Provider:** WebRTC VAD + Librosa
- **Speech Regions Detected:** `2`
- **Silence Regions Detected:** `2`
- **Total Silence Duration:** `0.16s`

#### Stage 6: Speech Synthesis (TTS)
- **TTS Provider:** `gTTS`
- **TTS Segment Count:** `1`
- **Synthesized Audio Duration:** `6.84s`
- **Audio Format:** 16kHz mono WAV

#### Stage 7: Timing Alignment & Master Audio Assembly
- **Assembly Service:** `AudioAssemblyService` + `TimingAligner`
- **Final Master Audio File:** `temp/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/final_aligned_audio.wav`
- **Storage URI:** `private://audio/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/final_aligned_audio_hi.wav`
- **Final Master Audio Duration:** `7.000s`
- **Mean Absolute Timing Error (MAE):** `100.0ms`
- **Maximum Timing Error:** `100.0ms`
- **Detected Audio Overlaps:** `0`
- **Synchronization Accuracy Score:** `98.56%`

#### Stage 8: Independent Final Audio Validation Gate
- **Gate Status:** `FINAL_AUDIO_VERIFIED == TRUE`
- **Validation Checks Passed:**
  1. File existence & size check (`224,044 bytes > 0`)
  2. Audio stream probe (Codec: `pcm_s16le`, Sample Rate: `16000Hz`, Channels: `1`)
  3. Duration tolerance check (`7.000s` vs `7.000s`, Drift: `0.000s`)
  4. FFmpeg independent full decode test (`ffmpeg -v error -i ... -f null -` exited with code 0)

#### Stage 9: Neural Lip Synchronization (Wav2Lip)
- **Model Checkpoint:** `models/checkpoints/Wav2Lip-SD-GAN.pt`
- **Device:** `cpu`
- **Neural Mode:** Real Neural TorchScript forward pass (No Fallback)
- **Total Video Frames:** `175`
- **Faces Detected & Blended:** `175 / 175`
- **Inference Time:** `12.70s`
- **Visual Synthesis:** Blended mouth region tensor multiplexed with aligned WAV

#### Stage 10: Independent Final MP4 Validation Gate
- **Output Video Path:** `outputs/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/dubbed_hi_lecture_sample.mp4`
- **File Size:** `241,522 bytes`
- **Validation Results:**
  - `has_video`: `True` (Codec: `h264`, Resolution: `640x360`, FPS: `25.0`, Frame Count: `175`)
  - `has_audio`: `True` (Codec: `aac`, Sample Rate: `44100Hz`, Channels: `1`)
  - `duration`: `7.024s`
  - `decode_test_passed`: `True` (FFmpeg decode passed with 0 errors)
  - `is_valid`: `True`

#### Stage 11: Completion & Cleanup
- **Job Status:** `COMPLETED`
- **Job Progress:** `100%`
- **Current Step:** `Completed (lip-synchronized output) - Ready for Playback / Download`
- **Total Processing Duration:** `37.90 seconds`
- **Scratch Cleanup:** Temporary WAVs/AVIs removed; final master MP4 and WAV preserved.

---

## 6. Automated Test Suite Results

The dedicated test suite `tests/test_dubbing_pipeline.py` executes 20 rigorous test scenarios:

| # | Test Name | Scenario Description | Status |
|---|---|---|---|
| 1 | `test_1_successful_complete_pipeline` | Happy path execution reaches `COMPLETED` and produces all artifacts | **PASSED** |
| 2 | `test_2_invalid_video` | Rejection of missing, empty, or duration-exceeding (>25 min) videos | **PASSED** |
| 3 | `test_3_non_english_video` | Early rejection when source language detection is not English | **PASSED** |
| 4 | `test_4_invalid_target_language` | Rejection of unsupported target languages (only `hi` and `kn` allowed) | **PASSED** |
| 5 | `test_5_asr_failure` | Proper exception handling and job failure on ASR failure | **PASSED** |
| 6 | `test_6_translation_failure` | Proper exception handling and job failure on translation failure | **PASSED** |
| 7 | `test_7_tts_failure` | Proper exception handling on TTS speech synthesis failure | **PASSED** |
| 8 | `test_8_alignment_failure` | Error handling when timing alignment encounters unresolvable error | **PASSED** |
| 9 | `test_9_final_audio_assembly_failure` | Job marked FAILED when audio assembly cannot produce WAV | **PASSED** |
| 10 | `test_10_final_audio_validation_failure` | Corrupted master audio triggers `FINAL_AUDIO_VERIFIED = FALSE` | **PASSED** |
| 11 | `test_11_wav2lip_blocked_when_final_audio_invalid` | Wav2Lip is NEVER invoked if audio fails verification | **PASSED** |
| 12 | `test_12_wav2lip_starts_only_after_final_audio_verified` | Wav2Lip is invoked ONLY AFTER `FINAL_AUDIO_VERIFIED == TRUE` is committed | **PASSED** |
| 13 | `test_13_wav2lip_failure` | Wav2Lip exception marks job FAILED and never COMPLETED | **PASSED** |
| 14 | `test_14_final_mp4_validation_failure` | Corrupted/unreadable output MP4 marks job FAILED | **PASSED** |
| 15 | `test_15_completed_blocked_when_output_does_not_exist` | Pipeline never marks COMPLETED if output file is missing on disk | **PASSED** |
| 16 | `test_16_metadata_persistence` | Metadata JSON is persisted with all timing and stage telemetry | **PASSED** |
| 17 | `test_17_progress_updates` | Stage progress and event broker messages update monotonically | **PASSED** |
| 18 | `test_18_job_failure_state` | Failed jobs record user-safe error messages without leaking paths | **PASSED** |
| 19 | `test_19_concurrent_job_isolation` | Multiple concurrent jobs execute in isolated temporary scratch directories | **PASSED** |
| 20 | `test_20_cleanup_after_failure` | Intermediate scratch files are purged even after stage failures | **PASSED** |

**Test Summary:** `20 passed in 21.72s (100% pass rate)`

---

## 7. Persisted Metadata Schema Verification

The `DubbingJob.processing_metadata_json` column stores complete operational telemetry:

```json
{
  "job_id": "bc5e6010-e3a5-4106-86fe-b8bb386bfd05",
  "user_id": 1,
  "original_filename": "lecture_sample.mp4",
  "source_accent": "indian",
  "target_language": "hi",
  "device": "cpu",
  "started_at": "2026-10-01T16:59:55.924115+00:00",
  "original_duration": 7.0,
  "detected_language": "en",
  "transcript_segment_count": 1,
  "translated_segment_count": 1,
  "speech_regions_count": 2,
  "silence_regions_count": 2,
  "tts_segment_count": 1,
  "tts_provider": "gtts",
  "tts_total_duration": 6.84,
  "aligned_segment_count": 1,
  "timing_metrics": {
    "total_segments": 1,
    "total_target_duration": 6.94,
    "total_generated_duration": 6.84,
    "mean_absolute_timing_error_ms": 100.0,
    "number_of_overlaps_detected": 0,
    "synchronization_accuracy_score": 98.56,
    "final_audio_duration": 7.0,
    "target_language": "hi",
    "storage_uri": "private://audio/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/final_aligned_audio_hi.wav",
    "audio_verification_status": "verified"
  },
  "final_audio_verified": true,
  "audio_validation": {
    "file_path": "temp/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/final_aligned_audio.wav",
    "exists": true,
    "size_bytes": 224044,
    "sample_rate": 16000,
    "channels": 1,
    "duration": 7.0,
    "is_playable": true,
    "decode_test_passed": true,
    "codec": "pcm_s16le"
  },
  "lipsync_result": {
    "output_video_path": "outputs/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/dubbed_hi_lecture_sample.mp4",
    "is_fallback": false,
    "sync_type": "lip_synchronized",
    "total_frames": 175,
    "processed_frames": 175,
    "fps": 25.0,
    "duration_seconds": 7.0,
    "processing_time_seconds": 12.701
  },
  "final_video_validation": {
    "file_path": "outputs/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/dubbed_hi_lecture_sample.mp4",
    "exists": true,
    "size_bytes": 241522,
    "has_video": true,
    "has_audio": true,
    "video_codec": "h264",
    "audio_codec": "aac",
    "resolution": [640, 360],
    "fps": 25.0,
    "frame_count": 175,
    "duration": 7.024,
    "is_valid": true,
    "decode_test_passed": true
  },
  "completed_at": "2026-10-01T17:00:33.825131+00:00",
  "total_processing_seconds": 37.902,
  "output_storage_identifier": "outputs/bc5e6010-e3a5-4106-86fe-b8bb386bfd05/dubbed_hi_lecture_sample.mp4"
}
```

---

## 8. Conclusion

The DubSync AI end-to-end dubbing orchestration pipeline is fully implemented, strictly gated, and independently verified. All 20 test cases pass, and the live pipeline executes real neural Wav2Lip synthesis on master aligned audio to produce validated output videos.
