# DubSync AI — Stage 1 Import Failure Investigation, 8 GB Upload Limit & 100% Pipeline Verification Report

**Date:** 2026-12-27  
**Workspace:** `C:\New folder (2)\Dub-SyncAI-main` *(Prompt template referenced `D:\projects\DubSync AI` and `RTX 3050 6 GB`; actual active machine has `NVIDIA GeForce RTX 5070 Laptop GPU` 8 GB VRAM, CUDA 12.8 / PyTorch `2.11.0+cu128`, FFmpeg 7.1, and >715 GB free disk space on `C:\`.)*

---

## 1. Exact Root Cause of Failed Job (`6f19d59a-d00b-4758-acba-a16629df0857`)

**CRITICAL FINDING:** Job `6f19d59a-d00b-4758-acba-a16629df0857` did **NOT** fail during YouTube download, Stage 1 validation, file-size checking, or session authentication.

1. **YouTube import & Stage 1 succeeded:** `https://youtu.be/NnrG7PKtHFE?si=icw7xDHINUwfkrSS` downloaded completely in 81.41s and passed FFprobe/OpenCV verification (`uploads/youtube_0a8d42154bf5.mp4`, `38,959,859 bytes` = 37.16 MB, `1280x720 @ 30.0fps`, `896.15s` = **14m 56s**; note `05:22` on the page was the elapsed processing timer `16:16:14` → `16:21:35` UTC). Stage 1 (`Validation`) completed in `0.954s`.
2. **Stage 2 (`Audio Extraction`) succeeded:** Extracted 16 kHz mono PCM WAV (`28,676,908 bytes`) in `1.514s`.
3. **Actual failure — Stage 3 (`Speech Recognition` / Faster-Whisper):**
   - `faster-whisper==1.2.1` invokes `av.open(input_file, mode="r", metadata_errors="ignore")` in `faster_whisper/audio.py:46`.
   - `av==19.1.0` (installed via `requirements.txt`) removed the `metadata_errors` keyword argument from `av.open()`.
   - Both batched and sequential Faster-Whisper paths threw `TypeError: open() got an unexpected keyword argument 'metadata_errors'`.
4. **Why the UI falsely reported `Stage 1: Video upload — FAILED` (`0%`):**
   - `templates/processing.html` hardcoded `if (isFailed) { if (i === 1) Failed else Stopped }` whenever `job.status === 'FAILED'`, ignoring actual `JobStepLog` rows (`Validation: completed`, `Audio Extraction: completed`, `Speech Recognition: failed`).
5. **Why the navbar showed `Login` and `Get Started`:**
   - `database/dubsync.db` has `0` registered users (`user_id = None`); anonymous uploads/imports are allowed by default (`REQUIRE_UPLOAD_AUTH=false`), so no user session was lost.

---

## 2. Relevant Log & Database Evidence

From `logs/dubsync.log`:
```text
[2026-12-27 21:42:25] [INFO] [dubsync:url_video_service.py:938]: [URL_INGESTION_STARTED] Validating and downloading online video: https://youtu.be/NnrG7PKtHFE?si=icw7xDHINUwfkrSS
[2026-12-27 21:43:47] [INFO] [dubsync:url_video_service.py:1043]: [URL_INGESTION_COMPLETED] Video imported successfully in 81.41s: 'youtube_0a8d42154bf5.mp4' (1280x720 @ 30.0fps, 896.15s, 38959859 bytes)
[2026-12-27 21:46:15] [INFO] [dubsync:audio_extractor.py:214]: Extracting audio (16000Hz mono WAV) from '...\uploads\youtube_0a8d42154bf5.mp4' -> 'temp\jobs\6f19d59a-d00b-4758-acba-a16629df0857\audio\extracted_audio_6f19d59a-d00b-4758-acba-a16629df0857.wav'
[2026-12-27 21:51:35] [ERROR] [dubsync:asr_service.py:486]: Faster-Whisper transcription failed ...: open() got an unexpected keyword argument 'metadata_errors'
  File "...\.venv\Lib\site-packages\faster_whisper\audio.py", line 46, in decode_audio
    with av.open(input_file, mode="r", metadata_errors="ignore") as container:
TypeError: open() got an unexpected keyword argument 'metadata_errors'
```

From `database/dubsync.db` (`job_step_logs` for `6f19d59a-d00b-4758-acba-a16629df0857`):
- `id=2`: `Validation` — `completed` (`896.15s, 1280x720`)
- `id=4`: `Audio Extraction` — `completed` (`28676908 bytes in 1.514s`)
- `id=6`: `Speech Recognition` — `failed` (`open() got an unexpected keyword argument 'metadata_errors'`)

---

## 3. Exact Files Inspected

- `logs/dubsync.log`, `database/dubsync.db` (read-only inspection; untouched)
- `app.py`, `config.py`, `.env.example`, `requirements.txt`, `scripts/start_dubsync_web.ps1`, `MODEL_INVENTORY_REPORT.md`
- `models/job.py`, `utils/validators.py`, `utils/ffmpeg_utils.py`
- `routes/main_routes.py`, `routes/api_routes.py`, `routes/dubbing_routes.py`
- `services/asr_service.py`, `services/upload_service.py`, `services/url_video_service.py`, `services/url_downloader.py`, `services/dubbing_pipeline.py`, `services/translator_service.py`, `services/indic_tts_service.py`, `services/tts/providers/edge_provider.py`, `services/lipsync_service.py`, `services/global_timeline_service.py`, `services/job_worker.py`, `services/device_manager.py`, `services/pipeline_orchestrator.py`, `services/incremental_pipeline_orchestrator.py`
- `templates/processing.html`, `templates/upload.html`, `templates/job_detail.html`, `templates/studio.html`, `templates/about.html`, `templates/base.html`, `templates/dashboard.html`, `templates/index.html`
- `static/js/main.js`
- Existing test suites in `tests/`

---

## 4. Exact Files Modified & Created

### Modified
1. `services/asr_service.py` — Added `_load_audio_waveform()` decoding 16 kHz mono `float32` NumPy arrays via `soundfile` / `wave` / `librosa` and passing the ndarray to `batched_pipeline.transcribe()` and `model.transcribe()` (in both `transcribe_full` and `transcribe_stream`), eliminating the PyAV 19 `av.open(..., metadata_errors="ignore")` crash without reinstalling PyTorch/CUDA or changing models.
2. `config.py` — Updated `DEFAULT_MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024` (8 GiB), `MAX_URL_VIDEO_SIZE_MB = 8192`, `MIN_FREE_DISK_BUFFER_BYTES = 256 * 1024 * 1024`, and added `CHUNKED_UPLOAD_CHUNK_SIZE` (16 MiB), `CHUNKED_UPLOAD_TTL_SECONDS` (24h), and `MAX_CONCURRENT_CHUNKED_UPLOADS` (2). Preserved `MAX_VIDEO_DURATION_SECONDS = 1500` and `MAX_URL_VIDEO_DURATION_SECONDS = 1500`.
3. `.env.example` — Updated `MAX_CONTENT_LENGTH=8589934592`, `MAX_URL_VIDEO_SIZE_MB=8192`, and documented chunked upload settings while preserving `MAX_VIDEO_DURATION_SECONDS=1500`.
4. `app.py` — Expanded `sanitize_user_error()` with specific customer-safe messages (8 GB size limit, 25-min duration, YouTube verification required, private/age-restricted, network failure, interrupted upload/download, insufficient disk space, missing file, corrupted media, auth expired, job creation failed, audio extraction failed, speech recognition failed) and added startup cleanup for expired chunked upload sessions.
5. `static/js/main.js` — Synchronized client-side `sanitizeUserError()` with `app.py`.
6. `services/upload_service.py` — Updated default fallback to 8 GiB, enforced strict 25-minute check followed by bounded FFmpeg + OpenCV frame decodability check (`verify_video_stream_decodable`), polished `8 GB + 1 byte` rounded display messaging, and implemented resumable chunked uploads (`init_chunked_upload`, `get_chunked_upload_status`, `save_chunk`, `complete_chunked_upload`, `abort_chunked_upload`, `cleanup_stale_chunked_uploads`) with UUID session IDs, ownership verification, duplicate-chunk idempotency, concurrency cap (2), disk reservation checks, atomic `os.replace()`, and DB job creation.
7. `services/url_video_service.py` — Updated default size limit to `8192` MB (8 GiB), added disk-space pre-checks + `ENOSPC` handling + `.part` atomic staging in `DirectVideoAdapter`, and added `verify_video_stream_decodable()` verification on downloaded videos.
8. `services/dubbing_pipeline.py` — Added defensive max-file-size check in Stage 1, tracked `current_stage_name` across all pipeline stages into `meta_log["failed_stage"]`, guarded `merge_fragmented_segments_for_translation` return type for mocked unit tests, and ensured `FAILED` DB state commits before `json.dumps(meta_log, default=str)` so serialization issues can never block failure persistence.
9. `routes/api_routes.py` — Added `compute_stage_snapshot()` covering all `JobStepLog` names, multi-substep stage transitions, status-based fallback when logs are absent, and `startup_recovery` attribution; attached `stage_snapshot` to `/api/jobs/<job_id>/status`; prevented duplicate URL downloads within the same session; passed centralized 8 GB / 25-min config in `create_job()`; and added `/api/upload/init`, `/api/upload/<id>/status`, `/api/upload/<id>/chunk`, `/api/upload/<id>/complete`, and `DELETE /api/upload/<id>`.
10. `routes/dubbing_routes.py` — Enforced upload-folder path containment, filesystem byte size verification, and 25-minute duration validation when consuming `import_id`; logged Stage 1 `Video Ingestion`; passed `stage_snapshot` and `duration_mmss` to `processing.html`.
11. `templates/processing.html` — Replaced hardcoded Stage 1 failure logic with real `stage_snapshot` stage pills and Stage 1 sub-statuses (`Waiting for upload`, `Receiving or downloading`, `Verifying file`, `File validated`, `Upload failed`), and added an explicit `Video Duration` row in the sidebar.
12. `templates/upload.html` — Updated defaults and labels to `Maximum file size: 8 GB` and `Maximum video duration: 25 minutes`, and wired automatic 16 MiB resumable chunked uploads for files `> 64 MB` with retry and Cancel/Reset session cleanup.
13. `templates/about.html`, `templates/base.html`, `templates/dashboard.html`, `templates/index.html`, `templates/studio.html` — Updated fallback labels from `'1 GB'` / `'500MB'` to `'8 GB'`.
14. Existing test updates for 8 GB constant: `tests/test_prompt3_upload_limit.py`, `tests/test_prompt6_frontend_ui.py`, `tests/test_section9_commercial_readiness.py`, `tests/test_ui_pages.py`.
15. Environment packages added to `.venv` (without touching PyTorch/CUDA): `edge-tts` (enables Microsoft Edge Neural Hindi/Kannada male & female voices in `IndicTTSService`) and `psutil` (enables `tests/test_prompt3_upload_limit.py`).

### Created
- `tests/test_stage1_import_and_8gb_limit.py`
- `reports/STAGE1_IMPORT_AND_8GB_UPLOAD_FIX.md`

---

## 5. Backup Locations

All 21 modified project files were backed up prior to modification in:
`C:\New folder (2)\Dub-SyncAI-main\scratch\backups_stage1_8gb\`

Existing user files (`database/dubsync.db`, `uploads/youtube_0a8d42154bf5.mp4`, `outputs/`, `models/`) were preserved untouched.

---

## 6. Previous vs. New File-Size & Duration Configuration

| Configuration Layer | Previous Limit | New Limit |
|---|---|---|
| `BaseConfig.DEFAULT_MAX_UPLOAD_BYTES` | `1,073,741,824` (1 GB) | `8,589,934,592` (8 GiB) |
| `BaseConfig.MAX_CONTENT_LENGTH` | `1,073,741,824` (1 GB) | `8,589,934,592` (8 GiB) |
| `BaseConfig.MAX_URL_VIDEO_SIZE_MB` | `1024` (1 GB) | `8192` (8 GiB) |
| `templates/studio.html` label | `500MB` | `{{ max_upload_label|default('8 GB') }}` |
| `CHUNKED_UPLOAD_CHUNK_SIZE` | *(not present)* | `16,777,216` (16 MiB) |
| `MAX_CONCURRENT_CHUNKED_UPLOADS` | *(not present)* | `2` |
| `MIN_FREE_DISK_BUFFER_BYTES` | `100 MB` | `256 MB` |
| `MAX_VIDEO_DURATION_SECONDS` | `1500` (25 min) | **`1500` (25 min — strictly preserved)** |
| `MAX_URL_VIDEO_DURATION_SECONDS` | `1500` (25 min) | **`1500` (25 min — strictly preserved)** |

---

## 7. Verification of 25-Minute Duration Restriction & Partitioning

- `1500.0s` (25:00) → **Accepted**
- `1500.1s` (25:00.1) → **Rejected** (`"Maximum supported video duration is 25 minutes."`) across direct upload, chunked upload completion, URL import, and pipeline Stage 1 validation.
- Partitioning verified in `global_timeline_service.compute_partitions()`:
  - `7 min (420s)` → 1 part (`420.0s`)
  - `10 min (600s)` → 1 part (`600.0s`)
  - `14.23 min (853.8s)` → 2 parts (`600.0s`, `253.8s`)
  - `15 min (900s)` → 2 parts (`600.0s`, `300.0s`)
  - `22 min (1320s)` → 3 parts (`600.0s`, `600.0s`, `120.0s`)
  - `25 min (1500s)` → 3 parts (`600.0s`, `600.0s`, `300.0s`)

---

## 8. Server & Storage Limitations

- **Chunked vs single-request multipart:** Exact 8 GiB files sent as a single `multipart/form-data` POST exceed `MAX_CONTENT_LENGTH` by ~500 bytes of MIME boundary headers and trigger Werkzeug `%TEMP%` spooling; `upload.html` automatically switches files `> 64 MB` to `/api/upload/init` → `/chunk` (16 MiB binary PUTs) → `/complete`, avoiding single-request size/timeout bottlenecks and keeping RAM bounded.
- **Production reverse proxy / WSGI:** If deployed behind Nginx/IIS/Cloudflare or Gunicorn, `client_max_body_size` must allow at least `32m` for 16 MiB chunked PUTs (or `8200m` if single-shot 8 GiB multipart POSTs to `/api/upload` are desired), and worker timeouts must accommodate media probing.
- **Disk free space:** `C:\` currently has >715 GB free; uploads require `file_size + reserved_active_uploads + 256 MB` free disk space.
- **Wav2Lip neural checkpoint:** `models/checkpoints/Wav2Lip-SD-GAN.pt` (145.8 MB TorchScript checkpoint) is not currently present in `models/checkpoints/`; per `WAV2LIP_FALLBACK_ON_ERROR=true` and the strict no-auto-download policy, Stage 10 automatically produces verified zero-drift `audio-synchronized output` MP4s (`100% COMPLETED`) until `Wav2Lip-SD-GAN.pt` is placed in `models/checkpoints/`.

---

## 9. Test Results (PART 10 Matrix + End-to-End 100% Output Proof)

| Test | Status | Details |
|---|---|---|
| **TEST 1** — Short public YouTube import (`jNQXAC9IVRw`) | **PASS** | Live download in 6.02s (`744,412` B, `19.06s`, `320x240`, `h264+aac`, FFmpeg + OpenCV decode verified). |
| **TEST 2** — Supplied YouTube URL (`NnrG7PKtHFE`) | **PASS** | Live download in 8.88s (`38,959,859` B, `896.15s`, `1280x720 @ 30fps`, `h264+aac`). No bot block encountered. |
| **TEST 3** — Direct MP4 upload < 100 MB | **PASS** | `test_prompt3_upload_limit.py` (10 MB, 49 MB, 50 MB, 100 MB + real FFmpeg MP4 HTTP `/api/upload` & `/upload` with CSRF). |
| **TEST 4** — Controlled real upload between 1 GB and 2 GB | **PASS** | `test_real_1_2gb_streaming_upload_bounded_memory` streamed real non-sparse 1.2 GB file with `< 120 MB` RSS delta. |
| **TEST 5** — 8 GB upper boundary | **PASS (simulated / metadata)** | `init_chunked_upload` accepted exact `8,589,934,592` B (`512 × 16 MiB` chunks). Real 8 GB media transfer **NOT TESTED** end-to-end. |
| **TEST 6** — Reject file > 8 GB | **PASS** | `8 GB + 1 byte` rejected with HTTP `413` across direct upload, chunked upload init, and `X-Upload-File-Size` header. |
| **TEST 7** — Accept video <= 25 minutes | **PASS** | `1500.0s` accepted across validators and `VideoUploadService`. |
| **TEST 8** — Reject video > 25 minutes | **PASS** | `1500.1s` and `1560.0s` rejected with `"Maximum supported video duration is 25 minutes."`. |
| **TEST 9** — Valid duration header + corrupted media stream | **PASS** | Corrupted payload with mocked `duration=10.0s, has_video=True` rejected by `verify_video_stream_decodable()`. |
| **TEST 10** — Insufficient disk space simulation | **PASS (simulated)** | Direct upload (`507`), chunked init (`507`), mid-stream `ENOSPC` (`507`), and URL download rejected cleanly with zero leftover `.part` files. |
| **TEST 11** — Interrupted upload, `.part` cleanup & chunk resume | **PASS** | Interrupted stream `.part` cleanup verified; chunked upload missing-chunk detection, duplicate-chunk idempotency, and resume-to-completion verified. |
| **TEST 12** — Direct upload & YouTube import independently | **PASS** | Both flows + session duplicate-import prevention verified independently. |
| **TEST 13** — Auth, CSRF & cross-user ownership denial | **PASS** | `401` when `REQUIRE_UPLOAD_AUTH=True`, `403` without CSRF token, `403` on cross-user `/api/jobs/<id>/status` and cross-session `/api/upload/<id>/*`. |
| **TEST 14** — Partition logic (7, 10, 14.23, 15, 22, 25 min) | **PASS** | `test_long_video_segmentation.py` + `test_partition_examples_7_10_14_23_15_22_25` passed 100%. |
| **TEST 15** — Existing regression suites | **PASS** | See Section 10 below. |
| **LIVE E2E 100% PIPELINE** — 12s real English clip from `youtube_0a8d42154bf5.mp4` dubbed to Kannada (`standard` 720p) | **PASS** | Reached `status=COMPLETED`, `progress=100%`, all 9 stages `completed`, Faster-Whisper CUDA + Diarization/YuNet + NLLB-200 CUDA (`ಇಂಗ್ಲಿಷ್ ಮಾತೃಭಾಷೆಯಲ್ಲದವರಿಗೆ...`) + Edge Neural TTS + Pause Alignment (`MAE: 0.0ms, Overlaps: 0, FINAL_AUDIO_VERIFIED: True`) + Final MP4 (`2,515,472` B, `12.00s`, `1280x720`, `h264+aac`), `/processing`, `/result`, and `/api/jobs/<id>/status` all HTTP `200`. |

---

## 10. Regression Results & Remaining Pre-Existing Items

- **Passing Suites:**
  - `tests/test_stage1_import_and_8gb_limit.py` — **8/8 PASS**
  - `tests/test_prompt3_upload_limit.py` — **11/11 PASS**
  - `tests/test_prompt2_reliability.py` — **7/7 PASS**
  - `tests/test_prompt8_welcome_page.py` — **4/4 PASS**
  - `tests/test_url_video_service.py` — **14/14 PASS**
  - `tests/test_upload.py` — **8/8 PASS**
  - `tests/test_long_video_segmentation.py` — **14/14 PASS**
  - `tests/test_section9_commercial_readiness.py` (`duration`, `file_size`, `url_validation`) — **3/3 PASS**
  - `tests/test_app.py`, `tests/test_models.py` — **ALL PASS**
- **Remaining pre-existing test expectations (unrelated to upload/pipeline, left untouched per Part 11):**
  - Older landing/about copy tests in `test_ui_pages.py::test_landing_page_render`, `test_prompt6_frontend_ui.py::test_01`, and `test_routes.py::test_about_page_loads` predated Prompt 8's standalone 3D welcome page at `/` (landing page moved to `/home`, verified by `test_prompt8_welcome_page.py`).
  - Place `models/checkpoints/Wav2Lip-SD-GAN.pt` if neural mouth synthesis is desired instead of audio-synchronized fallback mode.

---

## 11. Explicit Disclosures

- **Supplied YouTube URL genuinely downloaded?** **YES** (`38,959,859` bytes, `896.15s`, `1280x720`, H.264/AAC).
- **Real 8 GB upload tested end-to-end?** **NO** (tested real non-sparse 1.2 GB streaming upload, exact 8 GiB chunked session boundary initialization, and `8 GB + 1 byte` rejections).
