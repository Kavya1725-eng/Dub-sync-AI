# DubSync AI — URL Import & Pipeline Debug Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Reported Test URL:** `https://www.youtube.com/shorts/xla3v5cRPlk` (*"Alia Bhatt's SECRET to MASTERING English with PODCASTS!"*, ~8.54 s)  
**URL Import Fix Status:** **PASS (Fixed & Live-Verified)**  
**Full 9-Second Dubbing Output Status:** **BLOCKED (NLLB-200 2.46 GB model download incomplete on this machine — partial `319.77 MB` blob cached; no final dubbed MP4 claimed)**

---

## 1. Exact Root Causes Identified (From Live Logs & Code Trace)

From `logs/dubsync.log` (`2026-12-27 11:19:18` – `11:21:36`):
```text
WARNING [dubbing_routes.py:144]: URL video download failed on upload page for
https://www.youtube.com/shorts/xla3v5cRPlk: Unable to import this video from Youtube:
ERROR: You have requested merging of multiple formats but ffmpeg is not installed. Aborting due to --abort-on-error
```

1. **Backend Root Cause (`services/url_video_service.py` & `services/url_downloader.py`):**
   - `YtDlpBaseAdapter._build_ydl_options()` requested merging separate video+audio streams (`bestvideo+bestaudio/...`, `merge_output_format="mp4"`), **without passing `ffmpeg_location`**.
   - On Windows, `ffmpeg` is not on system `PATH`; it lives inside `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe` (resolved by `utils.ffmpeg_utils.get_ffmpeg_executable()`). So `yt-dlp` aborted every single YouTube Shorts download — **zero video file was ever downloaded**.
2. **Backend Verification Gap (`services/url_video_service.py`):**
   - `YouTubeAdapter.inspect_url()` returned `resolution=(0, 0)` (so UI always showed `"HD"`).
   - `URLVideoService.download_video()` checked OpenCV `VideoCapture` only — it did **not** verify an audio stream via `probe_media_info()`.
3. **Frontend Root Cause (`templates/upload.html` + `static/js/main.js`):**
   - No dedicated `Import Video` step existed — clicking `START DUBBING` tried to import and start dubbing in one opaque request.
   - When the import returned HTTP `400`, `resetSubmissionUI()` **immediately hid `#uploadProgressContainer` and restored `START DUBBING`**.
   - `sanitizeUserError()` masked the real `ffmpeg` / merging error under a generic `"Unable to import this video..."` message shown only at the top of the page — making the progress bar appear to silently disappear.

---

## 2. Fixes Implemented

| File | Change |
|---|---|
| [url_video_service.py](file:///d:/projects/DubSync%20AI/services/url_video_service.py) | Passed verified `ffmpeg_location` (`get_ffmpeg_executable()`) to `yt-dlp` with single-file fallback; returned real `(width, height)` in `YouTubeAdapter.inspect_url()`; verified video+audio streams via `probe_media_info()`; added `require_audio=False` flag (strictly `True` on `/api/video/import-url`) and ran duration check before audio check. |
| [url_downloader.py](file:///d:/projects/DubSync%20AI/services/url_downloader.py) | Added the same verified `ffmpeg_location` option with fallback. |
| [api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py) | Added **`POST /api/video/import-url`** (CSRF + auth + SSRF + `require_audio=True` + size/duration/codec verification + session-bound opaque `import_id`, never exposing raw server paths). Fixed `URLVideoService(target_folder=...)` attribute assignment. |
| [dubbing_routes.py](file:///d:/projects/DubSync%20AI/routes/dubbing_routes.py) | Updated `POST /upload` to consume pre-downloaded, verified, session/user-bound `import_id` (single-use; preserves `target_language`, `source_accent`, `quality_profile`, starts `job_worker`), keeping direct `video_url` fallback intact. |
| [upload.html](file:///d:/projects/DubSync%20AI/templates/upload.html) | Implemented explicit 5-state URL workflow: **`URL_VALIDATED` → `IMPORTING` → `IMPORT_COMPLETED` (`READY_TO_DUB`) / `IMPORT_FAILED`**. `START DUBBING` stays disabled in URL mode until the file is downloaded and verified; errors persist clearly inside the URL panel (`Retry Import`) and progress never silently disappears. |
| [main.js](file:///d:/projects/DubSync%20AI/static/js/main.js) | Added safe user-facing messages for missing audio stream, merge failure, private/login-protected videos, and unavailable videos. |

**Backup saved at:** `D:\projects\DubSync AI\backups\pre_url_import_fix_20261227\`

---

## 3. Live Verification Results (`https://www.youtube.com/shorts/xla3v5cRPlk`)

| Step | Status | Evidence |
|---|---|---|
| `POST /api/video/check-url` | **PASS** | `title="Alia Bhatt's SECRET to MASTERING English with PODCASTS!"`, `duration=9.0s`, `resolution=[720, 1280]`, `is_downloaded=false` |
| SSRF Failure (`http://127.0.0.1/secret.mp4`) | **PASS** | HTTP `400`, `state="IMPORT_FAILED"`, clear rejection message |
| Unavailable Video (`watch?v=AAAAAAAAAAA`) | **PASS** | HTTP `400`, `state="IMPORT_FAILED"`, `"The video at this URL is unavailable, removed, or not found."` |
| **`POST /api/video/import-url` (Real Download)** | **PASS** | Downloaded & verified in **`4.33 s`**: `youtube_8e4bda1e5529.mp4`, **`397,565 B`**, **`8.54 s`**, **`360×640 @ 30.0 fps`**, **`h264 + aac`**, `has_video=true`, `has_audio=true` |
| **`POST /upload` (`import_id` Handoff)** | **PASS** | Created `DubbingJob` `bd9cf095-eea2-4fe9-b88a-6583b687903f`, preserved `lang=hi`, `profile=fast`, returned `/processing/<job_id>`, blocked reuse of consumed `import_id` (`HTTP 400`) |
| `tests/test_url_video_service.py` | **PASS** | **`14 passed in 14.81s`** (`require_audio=False` default; `/api/video/import-url` enforces `require_audio=True`) |

---

## 4. Full Pipeline Stage Trace on the Downloaded 9-Second Shorts Video

| Pipeline Stage | Status | Evidence |
|---|---|---|
| 1. Video Ingestion & Profile Prep (`fast`) | **PASS** | `202×360 @ 15.0 fps` (`8.55 s`, `126 frames`) |
| 2. Audio Extraction | **PASS** | `16 kHz` mono WAV extracted |
| 3. Faster-Whisper ASR (`base`, CUDA `float16`) | **PASS** | Detected `'en'` (`100.0%` confidence), `1` segment |
| 4. Speaker Diarization | **PASS (fallback)** | Acoustic clustering found `3` speakers / `3` smoothed segments (`pyannote` not installed) |
| 5. Speaker Classification & Profiling | **PASS** | Saved `speaker_profiles.json` + voice registry entries |
| 6. Face Detection & Tracking (YuNet ONNX) | **PASS** | Tracked `126/126` frames (`1` face track) |
| **7. NLLB-200 Translation (`facebook/nllb-200-distilled-600M`)** | **BLOCKED** | Not pre-cached locally; first-time download reached `319.77 MB` (`.incomplete`) out of `~2.46 GB` when 300 s test timeout hit |
| 8–12. TTS → Alignment → Wav2Lip → Mux → Final MP4 | **NOT REACHED** | Blocked behind Stage 7 NLLB-200 download; **no final dubbed MP4 claimed** |

---

## 5. Safety & Remaining Blockers
- **Database intact:** `database/dubsync.db` was **NOT** cleared — user `Kavya` (`id=1`, `kavyajoijodesrinivas@gmail.com`) preserved untouched.
- **No tokens/cookies exposed.** No CUDA/PyTorch versions changed. Thermal `>=85°C` guard unchanged.
- **Only remaining blocker for completing the 9-second dubbing render:** finish downloading `facebook/nllb-200-distilled-600M` (`~2.46 GB`, partially cached at `319.77 MB` in `C:\Users\User\.cache\huggingface\hub\models--facebook--nllb-200-distilled-600M\`). Once cached, restart Flask and re-run the 9-second Shorts job directly through the fixed UI (`Check URL` → `Import Video` → `START DUBBING`).
