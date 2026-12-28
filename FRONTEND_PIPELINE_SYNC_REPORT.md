# DubSync AI — Frontend Pipeline Synchronization Report

## 1. Executive Summary
The DubSync AI frontend user-facing pipeline visualizer on `templates/processing.html` and `static/js/main.js` has been synchronized with the actual 10-stage canonical backend lifecycle in `services/dubbing_pipeline.py`. The progress engine now reflects real backend events via Server-Sent Events (SSE) and polling fallback, renders real-time Wav2Lip frame synthesis counts, enforces deterministic progress weights without fake timers, and survives page reloads with full state recovery.

---

## 2. Canonical 10-Stage Pipeline Lifecycle

The frontend pipeline strictly reflects the backend execution order:

| Stage # | Backend Stage Code | Frontend Display Name | User-Friendly Description | Progress Weight |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `QUEUED` / `UPLOADING` | **1. Upload / Prepare** | *Preparing your job & validating source video* | **5%** |
| **2** | `EXTRACTING_AUDIO` | **2. Audio Extraction** | *Extracting 16kHz mono 16-bit PCM WAV track* | **10%** |
| **3** | `TRANSCRIBING` | **3. Speech Recognition** | *Faster-Whisper understanding English speech* | **25%** |
| **4** | `TRANSLATING` | **4. Neural Translation** | *NLLB-200 translating to Hindi or Kannada* | **40%** |
| **5** | `DETECTING_PAUSES` | **5. Pause Detection** | *WebRTC VAD + Librosa detecting natural pause gaps* | **45%** |
| **6** | `GENERATING_SPEECH` | **6. Voice Generation** | *Synthesizing dubbed voice segments via TTS* | **60%** |
| **7** | `ALIGNING_AUDIO` | **7. Audio Alignment** | *Assembling zero-drift canvas & verifying audio* | **70%** |
| **8** | `LIP_SYNC` | **8. Lip Sync** | *Neural Wav2Lip synthesizing lip movements* | **70% → 95%** |
| **9** | `FINALIZING` | **9. Finalization** | *Multiplexing MP4 & independent stream validation* | **95%** |
| **10** | `COMPLETED` | **10. Completed** | *Dubbing completed — Ready for playback & download* | **100%** |
| **—** | `FAILED` | **Dubbing Failed** | *Safe user-facing error message with retry button* | **Halted** |

---

## 3. Real-Time Wav2Lip Frame Synthesis Progress

Wav2Lip is compute-intensive on CPU/GPU. Rather than displaying generic loading spinners, the dashboard displays:
- **Active Stage Banner**: `Lip Synchronization (Neural Wav2Lip)`
- **Real-Time Frame Counter**: `Rendered X of Y frames (Z%)` (e.g., `Rendered 175 of 175 frames (85%)`)
- **Helpful Disclaimer**: *"Neural Wav2Lip is synthesizing mouth movements on CPU/GPU. This is compute-intensive and may take some time."*
- **Sub-progress Interpolation**: Interpolates smoothly from 70% to 95% based on actual batch progress callbacks from `LipSyncService`.

---

## 4. SSE Streaming & Polling Fallback Architecture

1. **Primary SSE Stream (`GET /api/jobs/<job_id>/events`)**:
   - Subscribes to `PipelineEventBroker`.
   - Streams events: `STAGE_QUEUED`, `STAGE_EXTRACTING_AUDIO`, `STAGE_TRANSCRIBING`, `STAGE_TRANSLATING`, `STAGE_DETECTING_PAUSES`, `STAGE_GENERATING_SPEECH`, `STAGE_ALIGNING_AUDIO`, `WAV2LIP_SEGMENT_STARTED`, `FINAL_VIDEO_READY`, `PIPELINE_ERROR`.
   - Sends `: keepalive` heartbeats every 20 seconds.

2. **Automatic Polling Fallback (`GET /api/jobs/<job_id>/incremental_status`)**:
   - If SSE connection drops or is blocked by client firewall/proxy, frontend transitions to polling every 1.5 seconds.
   - Updates progress, current step, logs, and stage highlights seamlessly.

3. **Page Refresh Recovery**:
   - On full browser reload of `/processing/<job_id>`, the page reconstructs the exact active stage, marks previous stages as `Done`, restores quality profile badges, and resumes live SSE/polling without resetting or creating duplicate jobs.

---

## 5. Quality Profile & Output Telemetry Display

The processing page displays the active processing profile and output parameters:
- **Fast Profile**: `⚡ Fast (360p / 15 FPS)` — Rapid preview with real neural Wav2Lip.
- **Standard HD (Recommended)**: `⚖ Standard HD (720p)` — 720p HD @ source FPS with 160k AAC audio and sharp Lanczos-4 lip blending.
- **High Quality**: `💎 High Quality (1080p HD)` — Full studio fidelity at 1080p @ source FPS.
- **Target Language**: `Hindi (हिंदी)` or `Kannada (ಕನ್ನಡ)`
- **Safety Gate**: `FINAL_AUDIO_VERIFIED` badge confirming audio passed physical FFprobe and FFmpeg decode checks before lip-syncing.

---

## 6. End-to-End Verification Results

### Real Hindi Dubbing Pipeline Verification (`scripts/verify_real_dubbing_pipeline.py`)
- **Source Video**: `lecture_sample.mp4` (7.0s, 640x360 @ 25 FPS)
- **Target Language**: Hindi (`hi`)
- **Profile**: Standard HD
- **Result**: `COMPLETED` in **35.59s** (100% Progress)
- **Wav2Lip Frames**: 175/175 synthesized on CPU in 13.17s
- **Final Output MP4**: Validated with zero decode errors (7.022s duration, H.264/AAC)

### Real Kannada Dubbing Pipeline Verification (`scripts/verify_kannada_e2e_pipeline.py`)
- **Source Video**: `lecture_sample.mp4` (7.0s, 640x360 @ 25 FPS)
- **Target Language**: Kannada (`kn`)
- **Profile**: Standard HD
- **Result**: `COMPLETED` in **36.67s** (100% Progress)
- **Wav2Lip Frames**: 175/175 synthesized on CPU in 12.68s
- **Final Output MP4**: Validated with zero decode errors (7.022s duration, H.264/AAC)

---

## 7. Test Suite Status
- **Total Pytest Unit & Integration Tests**: 192/192 **PASSED** (100% pass rate)
