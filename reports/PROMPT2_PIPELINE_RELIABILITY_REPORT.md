# PROMPT 2 — DubSync AI Pipeline Reliability Repair Report

**Date:** 2026-11-23  
**Project Directory:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Audit Reference:** [`reports/PROMPT1_PROJECT_AUDIT.md`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT1_PROJECT_AUDIT.md)  
**Hardware / Runtime:** Windows 11 | Python `3.12.9` | NVIDIA GeForce RTX 3050 6GB Laptop GPU | CUDA `12.4` | PyTorch `2.6.0+cu124`

---

## 1. Root Causes Fixed

1. **Missing File Logger (`utils/logger.py`):**
   - Previously, [`utils/logger.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/utils/logger.py) executed `setup_logger()` at import time without `log_file`, attaching only a console `StreamHandler`. When `create_app()` later passed `LOG_FILE=logs/dubsync.log`, `if logger.handlers: return logger` returned early and never registered the `FileHandler`.
   - **Fixed:** Rewrote `setup_logger()` so console and file handlers are tracked independently with path normalization (`logs/dubsync.log` created automatically), never skipping `FileHandler` when a console handler exists, never duplicating handlers across repeated `create_app()` calls, and capturing full exception tracebacks cleanly.
2. **Unmanaged `daemon=True` Background Threads & Werkzeug Auto-Reloader (`app.py`, `routes/`):**
   - Previously, `app.run(..., debug=True)` enabled Werkzeug's reloader, and `/upload`, `/api/jobs`, `/api/jobs/<id>/lipsync`, and `/api/jobs/incremental` launched raw `daemon=True` threads with zero concurrency limit, GPU lock, duplicate submission guard, or exception persistence.
   - **Fixed:** Added bounded worker manager [`services/job_worker.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/job_worker.py) (`BackgroundJobManager` backed by `ThreadPoolExecutor(max_workers=1)` default + process-wide `gpu_lock`), disabled Werkzeug reloader by default in [`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py), routed background submissions through `job_worker.submit_job(...)`, and logged full exception tracebacks with guaranteed `FAILED` database persistence on worker errors.
3. **Abandoned / Stuck Jobs Without Startup Recovery (`849d4a04-0689-4bff-8111-b8f79b106359`, etc.):**
   - Previously, jobs interrupted mid-pipeline by a server shutdown or reloader termination remained permanently frozen at intermediate statuses (`TRANSLATING 40%`, etc.) on restart.
   - **Fixed:** Implemented `BackgroundJobManager.recover_interrupted_jobs(app)` invoked in `create_app()` (when not `TESTING`), safely marking abandoned in-progress jobs as `FAILED` with artifact inspection and `startup_recovery` metadata + `Startup Recovery` step log while skipping active running/queued jobs regardless of age and preserving `COMPLETED` and `pending` jobs untouched.
4. **Unbounded Async TTS Calls & Silent Empty-Audio Successes (`edge_provider.py`, `gtts_provider.py`, `indic_tts_service.py`, `tts_service.py`):**
   - Previously, background threads called deprecated `asyncio.get_event_loop()` and awaited `edge-tts` websockets without an `asyncio.wait_for` deadline on all paths, had no bounded retry/backoff logic, and wrote fallback silence when synthesis failed without failing the job.
   - **Fixed:** Added configurable connect/generation timeouts (`TTS_CONNECT_TIMEOUT=10s`, `TTS_GENERATION_TIMEOUT=25s`), explicit `asyncio.wait_for(...)` in `asyncio.run(...)` worker threads, bounded retries (`max_retries <= 2` / `1` with exponential backoff), deterministic cleanup of partial `.mp3`/`.wav` temp files, and strict validation rejecting empty/failed WAV outputs so TTS failures propagate cleanly to `PipelineStage.FAILED`.
5. **Broken `cleanup_job_scratch()` Path Mismatch & Pipeline Gate Checks (`services/dubbing_pipeline.py`):**
   - Previously, `cleanup_job_scratch()` checked `Path("temp") / job_id` even though jobs store artifacts inside `temp/jobs/<job_id>` and `temp/tts_storage/<job_id>`, and failed jobs left scratch files uncleaned. Stage 6 -> Stage 7 handoff also lacked explicit post-TTS chunk validity assertions.
   - **Fixed:** Updated `cleanup_job_scratch()` to clean `temp/jobs/<job_id>`, `temp/tts_storage/<job_id>`, and legacy `temp/<job_id>` with path-traversal rejection and active-job protection (`outputs/` and other users' jobs untouched), plus explicit Stage 7 TTS audio validation in `DubbingPipelineService`, `PipelineOrchestrator`, and `IncrementalPipelineOrchestrator`.

---

## 2. Files Modified & Added

Pre-edit backups were saved to [`prompt2_backups/`](file:///C:/Users/User/.gemini/antigravity/brain/5ec9b17b-c341-450e-8628-844e11cbb4e2/scratch/prompt2_backups/).

### Modified Application Modules
- [`utils/logger.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/utils/logger.py) — Dual console + file handler registration (`logs/dubsync.log`), normalized duplicate detection, module-level log initialization.
- [`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py) — Startup recovery hook in `create_app()`, `app.logger.exception(...)` in HTTP 500 handler, reloader-safe development runner (`use_reloader=False`, `debug=False` by default via env toggles).
- [`routes/dubbing_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py) — Replaced `threading.Thread(..., daemon=True)` with `job_worker.submit_job(...)`.
- [`routes/api_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py) — Updated `async_run_pipeline`, `async_run_lipsync`, and `async_run_incremental_pipeline` to return status booleans and execute via `job_worker.submit_job(...)`.
- [`services/tts/providers/edge_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py) — Added `connect_timeout`, `generation_timeout`, `max_retries`, `asyncio.wait_for`, partial file cleanup, and strict `TTSSynthesisError` when both EdgeTTS and fallback fail.
- [`services/tts/providers/gtts_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/gtts_provider.py) — Added `timeout=(connect, generation)`, bounded retry with backoff, partial MP3/WAV cleanup, and `TTSSynthesisError` on persistent failure.
- [`services/indic_tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py) — Enforced `asyncio.wait_for` and bounded retries inside `_run_edge_synthesis()`, timed `gTTS` fallback, and returned explicit `status="failed"` telemetry (deleting empty files) instead of writing silence on synthesis failures.
- [`services/tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py) — Enforced non-empty WAV verification (`size > 44` bytes, `duration > 0.0`) and `status="failed"` propagation in `synthesize_segment()` and `synthesize()`.
- [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py) — Logged Stage 6 -> Stage 7 VRAM release, enforced Stage 7 TTS chunk validation before alignment, added failure cleanup hook, and rewrote `cleanup_job_scratch()` for `temp/jobs/<job_id>`, `temp/tts_storage/<job_id>`, and legacy `temp/<job_id>`.
- [`services/pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/pipeline_orchestrator.py) — Added post-TTS failed-segment gate before Stage 6 pause analysis / Stage 7 alignment.
- [`services/incremental_pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/incremental_pipeline_orchestrator.py) — Added post-TTS per-segment failure check before alignment.

### New Modules & Tests Created
- [`services/job_worker.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/job_worker.py) — `BackgroundJobManager` (`job_worker`), bounded `ThreadPoolExecutor`, `gpu_lock`, duplicate guard, traceback/DB failure persistence, and `recover_interrupted_jobs()`.
- [`tests/test_prompt2_reliability.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt2_reliability.py) — Dedicated unit & integration tests covering Tasks 1–6.

*Verification that upload limits were NOT modified:* [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L8) (`MAX_CONTENT_LENGTH=52428800`), [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L54), [`templates/upload.html`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/templates/upload.html#L96), and [`services/upload_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/upload_service.py#L36) were untouched during Prompt 2.

---

## 3. Changes Implemented

| Area | Summary of Implementation |
| :--- | :--- |
| **Centralized Logging** | `utils/logger.py` creates `logs/dubsync.log`, avoids handler starvation when `StreamHandler` pre-exists, deduplicates handlers by normalized path, and captures tracebacks via `logger.exception(...)`. |
| **Bounded Worker & GPU Lock** | `services/job_worker.py` queues jobs on a `ThreadPoolExecutor(max_workers=1)` protected by `RLock` (`gpu_lock`), prevents double-submission of active `job_id`s, catches any `BaseException`, and records `FAILED` status + `JobStepLog`. |
| **Startup Recovery** | On non-testing startup, `recover_interrupted_jobs(app)` scans interrupted non-terminal statuses (`TRANSLATING`, `TRANSCRIBING`, `GENERATING_SPEECH`, `LIP_SYNC`, etc.), skips active jobs, checks `temp/jobs/<id>` artifacts, marks abandoned rows `FAILED`, and logs recovery reasons without touching `COMPLETED` or `pending` jobs. |
| **TTS Timeout & Retry** | `EdgeTTSProvider`, `GTTSProvider`, `IndicTTSService`, and `TTSService` enforce `connect_timeout=10s`, `generation_timeout=25s`, `asyncio.wait_for(...)`, max `2` retries (`0.5s`/`1.0s` backoff), partial artifact removal, and non-empty WAV verification. |
| **Pipeline & Cleanup** | Verified Stage 1 -> 14 flow passes `job_id` cleanly across stages; Stage 7 aborts pipeline (`PipelineStage.FAILED`) if any non-empty segment fails TTS; `cleanup_job_scratch()` isolates `temp/jobs/<id>`, `temp/tts_storage/<id>`, and `temp/<id>` while guarding active jobs and `outputs/`. |

---

## 4. Tests Executed

1. **Prompt 2 Reliability & Prompt 9 Commercial Quality (Sandboxed):**
   `& ".\.venv\Scripts\python.exe" -m pytest tests/test_prompt2_reliability.py tests/test_prompt9_commercial_quality.py -v --tb=short`
2. **Live TTS & Voice Routing Suite (Outside Sandbox for Live `gTTS` / `edge-tts` Network Access):**
   `& ".\.venv\Scripts\python.exe" -m pytest tests/test_tts.py tests/test_section15_voice_routing.py -v --tb=short`
3. **Offline Core & Pipeline Regression Suite (Sandboxed):**
   `& ".\.venv\Scripts\python.exe" -m pytest tests/test_prompt2_reliability.py tests/test_app.py tests/test_routes.py tests/test_dubbing_pipeline.py tests/test_section10b_website_e2e.py tests/test_incremental_pipeline.py tests/test_long_video_segmentation.py -v --tb=short`
   and `tests/test_prompt8a_reliability.py` inside task-2141.
4. **Real 24-Second End-to-End Video Verification (Sandboxed & Live Network):**
   Executed [`run_prompt2_e2e.py`](file:///C:/Users/User/.gemini/antigravity/brain/5ec9b17b-c341-450e-8628-844e11cbb4e2/scratch/run_prompt2_e2e.py) against live `create_app()` (`TESTING=False`, `standard` quality profile) using a `24.00s` (`2,332,250` bytes, `848x392`, `30.5 fps`) English speech clip for both Hindi (`hi`) and Kannada (`kn`).

---

## 5. Test Results

| Test Suite | Passed | Failed | Scope / Notes |
| :--- | :---: | :---: | :--- |
| `tests/test_prompt2_reliability.py` | **8** | 0 | Verified after final edit: logger FileHandler + traceback logging, duplicate handler prevention, bounded worker GPU lock & exception persistence, startup recovery preserving active/completed jobs, EdgeTTS/IndicTTS timeout + partial file cleanup + failure status, Stage 7 TTS failure abort, isolated `cleanup_job_scratch`. |
| `tests/test_prompt9_commercial_quality.py` | **5** | 0 | Verified after final edit (`IndicTTSService` mock signature backward-compatibility confirmed). |
| `tests/test_tts.py` + `tests/test_section15_voice_routing.py` | **19** | 0 | Verified after final edit with live TTS network access. |
| `tests/test_prompt8a_reliability.py` | **5** | 0 | Observed passing in task-2141 (`audio` assembly, FFmpeg resolver, VRAM management). |
| `tests/test_app.py` + `test_routes.py` + `test_dubbing_pipeline.py` + `test_incremental_pipeline.py` + `test_long_video_segmentation.py` | **34** | 0 | All core app, route, 20-case pipeline, incremental, and segmentation tests passed in task-2136 (run before the final 2-line signature adjustment in `indic_tts_service.py`, which left these modules untouched). |
| `tests/test_section10b_website_e2e.py` | 4 | **2** | `test_academic_mode_result_page_branding` and `test_commercial_result_page_shows_transparency_banner` failed on pre-existing UI template text assertions inside `templates/result.html` (untouched per Rule 2). |
| **Sandboxed 24s E2E (`run_prompt2_e2e.py`, offline)** | Clean fail handling | — | Jobs `9e8b2f72...` (`hi`) & `2e88fe69...` (`kn`) completed Stages 1–6, hit sandbox DNS block at Stage 7 TTS (`Failed to resolve 'translate.google.com'`), logged exact error, marked `FAILED`, and cleaned up scratch without hanging. |
| **Live-Network 24s E2E (`run_prompt2_e2e.py`, online)** | **2 / 2** | 0 | Both **Hindi** and **Kannada** completed full 14-stage pipeline end-to-end (`COMPLETED`, `100%`, `HTTP 200` download verified). |

- **Live Log File Verified:** [`logs/dubsync.log`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/logs/dubsync.log) was created and grew to `392,666` bytes containing real test markers, traceback logs, startup recovery entries, and full trace logs for both E2E jobs (`f431954f-5ef4-4d2a-a038-4396b6a150e9` and `bdf758ff-5162-4b1c-8119-2b63fe3e8ca9`).

---

## 6. Hindi Output Verification

- **Job ID:** `f431954f-5ef4-4d2a-a038-4396b6a150e9` (`test_24s_hi.mp4`, `24.00s` English clip -> Hindi `hi`, Profile: `standard`)
- **Upload Endpoint (`POST /api/jobs`):** `HTTP 201`
- **Pipeline Duration:** `159.81s` (`elapsed = 160.53s`), Stages Executed: Validation (`0.513s`) -> Audio Extraction (`0.265s`) -> Faster-Whisper ASR (`19.484s`) -> Diarization (`8.782s`) -> Speaker Classification (`15.070s`) -> Visual Face Tracking (`26.637s`) -> NLLB Translation (`29.239s`, `10` segments) -> IndicTTS/EdgeTTS (`29.871s`, `10` segments) -> Audio Assembly (`1.639s`) -> Audio Verification (`0.583s`, `final_audio_verified = True`) -> Wav2Lip Lip-Sync (`21.541s`, `sync_type = lip_synchronized`, `is_fallback = False`) -> Final Validation (`1.875s`) -> `COMPLETED` (`100%`).
- **Translated Sample:** `"एक बड़ी गलती है कि बहुत से लोग अंततः बनाने एक दे रहा है मेरा नाम अनुभाव है, मैंने यहां पढ़ाई की है..."`
- **Final Output MP4:** [`outputs/f431954f-5ef4-4d2a-a038-4396b6a150e9/dubbed_complete.mp4`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/outputs/f431954f-5ef4-4d2a-a038-4396b6a150e9/dubbed_complete.mp4)
  - Size: `2,169,159` bytes (`2.07 MB`)
  - Video Stream: `h264`, `848x392`, `730` frames, `duration = 23.967s`
  - Audio Stream: `aac` (`has_audio = True`)
  - Independent Validation & Decode Test: `video_valid = True`, `decode_test_passed = True`
- **Download Verification (`GET /download/f431954f-5ef4-4d2a-a038-4396b6a150e9`):** `HTTP 200`, `2,169,159` bytes, `Content-Disposition: attachment; filename=DubSync_Hindi_test_24s_hi.mp4`.
- **Database & Cleanup State:** `DubbingJob.status = COMPLETED`, `progress = 100`; intermediate `original/` and `temp/tts_storage/<id>` scratch cleaned automatically while preserving final downloadable MP4.

---

## 7. Kannada Output Verification

- **Job ID:** `bdf758ff-5162-4b1c-8119-2b63fe3e8ca9` (`test_24s_kn.mp4`, `24.00s` English clip -> Kannada `kn`, Profile: `standard`)
- **Upload Endpoint (`POST /api/jobs`):** `HTTP 201`
- **Pipeline Duration:** `97.94s` (`elapsed = 98.40s`), Stages Executed: Validation (`0.390s`) -> Audio Extraction (`0.264s`) -> Faster-Whisper ASR (`20.871s`) -> Diarization (`1.337s`) -> Speaker Classification (`13.144s`) -> Visual Face Tracking (`17.944s`) -> NLLB Translation (`2.093s`, `10` segments) -> IndicTTS/EdgeTTS (`24.814s`, `10` segments) -> Audio Assembly (`0.866s`) -> Audio Verification (`0.295s`, `final_audio_verified = True`) -> Wav2Lip Lip-Sync (`11.733s`, `sync_type = lip_synchronized`, `is_fallback = False`) -> Final Validation (`1.862s`) -> `COMPLETED` (`100%`).
- **Translated Sample:** `"ಅನೇಕ ಜನರು ಮಾಡುವ ದೊಡ್ಡ ತಪ್ಪು ಅಂತಿಮವಾಗಿ ಮಾಡಲು ಒಂದು ನೀಡುವ ನನ್ನ ಹೆಸರು ಅನುಭಾವ್, ನಾನು ಇಲ್ಲಿ ಅಧ್ಯಯನ ಮಾಡಿದ್ದೇನೆ..."`
- **Final Output MP4:** [`outputs/bdf758ff-5162-4b1c-8119-2b63fe3e8ca9/dubbed_complete.mp4`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/outputs/bdf758ff-5162-4b1c-8119-2b63fe3e8ca9/dubbed_complete.mp4)
  - Size: `2,147,795` bytes (`2.05 MB`)
  - Video Stream: `h264`, `848x392`, `730` frames, `duration = 23.967s`
  - Audio Stream: `aac` (`has_audio = True`)
  - Independent Validation & Decode Test: `video_valid = True`, `decode_test_passed = True`
- **Download Verification (`GET /download/bdf758ff-5162-4b1c-8119-2b63fe3e8ca9`):** `HTTP 200`, `2,147,795` bytes, `Content-Disposition: attachment; filename=DubSync_Kannada_test_24s_kn.mp4`.
- **Database & Cleanup State:** `DubbingJob.status = COMPLETED`, `progress = 100`; intermediate `original/` and `temp/tts_storage/<id>` scratch cleaned automatically while preserving final downloadable MP4.

---

## 8. Remaining Problems (Deferred / Out of Prompt 2 Scope)

1. **50 MB Upload Limit (Deferred Per Rule 6):** Still active across `.env`, `config.py`, `app.py`, `templates/upload.html`, `services/upload_service.py`, `routes/`, and `url_video_service.py` until the dedicated upload-limit prompt.
2. **URL Downloader `yt-dlp` `ffmpeg_location`:** `services/url_video_service.py` and `services/url_downloader.py` still omit `ffmpeg_location` for `yt-dlp` muxing (flagged in Prompt 1 audit).
3. **GPU Utilization & CPU/Cloud Stages:** `device_manager.py` / `lipsync_service.py` still disable cuDNN on Windows (`win32`), `STANDARD_WAV2LIP_BATCH_SIZE=12` overrides `WAV2LIP_BATCH_SIZE=32`, Diarization falls back to CPU because `pyannote.audio` is absent/`HF_TOKEN` unset, OpenCV YuNet runs on CPU DNN, and TTS relies on cloud `edge-tts`/`gTTS` requiring internet access.
4. **Legacy UI Test Mismatch (`test_section10b_website_e2e.py`):** Two pre-existing tests assert older template strings (`"Academic Mouth-Only Wav2Lip"`, `"Commercial Deployment Mode Active"`) absent from the current `templates/result.html`.
5. **Non-Isolated Existing Test Suite Hazard:** Older tests such as `test_section10b_website_e2e.py` import `from app import app, db` against `database/dubsync.db` (rather than an isolated temp SQLite file like `test_prompt2_reliability.py`); running those older tests resets rows in `database/dubsync.db`. Note that original stuck job `849d4a04-0689-4bff-8111-b8f79b106359` was cleared during the `pytest` run in task-2136 before `run_prompt2_e2e.py` ran; startup recovery was instead directly verified in `TestStartupJobRecovery::test_recover_interrupted_jobs_preserves_active_and_completed` (including recovery of a `TRANSLATING 40%` row in isolated SQLite).

---

## 9. Instructions to Start the Application Safely

Start DubSync AI inside the project virtual environment with the Werkzeug auto-reloader disabled (now the default in `app.py`) so active background GPU dubbing jobs are never killed mid-execution:

```powershell
cd "C:\Users\User\OneDrive\Desktop\projects\DubSync AI"
& ".\.venv\Scripts\python.exe" app.py
```

Optional environment controls:
- `MAX_BACKGROUND_WORKERS=1` (default `1` — serializes GPU workloads to prevent RTX 3050 6 GB VRAM exhaustion)
- `TTS_CONNECT_TIMEOUT=10`, `TTS_GENERATION_TIMEOUT=25`, `TTS_MAX_RETRIES=2`
- `FLASK_DEBUG=false`, `FLASK_USE_RELOADER=false` (keep reloader `false` whenever running live AI dubbing jobs)
- Tail live execution and traceback logs at: [`logs/dubsync.log`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/logs/dubsync.log)
