# PROMPT 3 — DubSync AI Upload Limit Upgrade Report (50 MB to 1 GB)

**Date:** 2026-11-26  
**Project Directory:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Prior Reports:**  
- [`reports/PROMPT1_PROJECT_AUDIT.md`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT1_PROJECT_AUDIT.md)  
- [`reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md)  
**Hardware / Runtime:** Windows 11 | Python `3.12.9` | NVIDIA GeForce RTX 3050 6GB Laptop GPU | CUDA `12.4` | PyTorch `2.6.0+cu124`

---

## 1. Old 50 MB Restrictions Found

A full source, configuration, and template scan identified the following upload-size restrictions prior to modification:

| File | Original Line | Original Restriction |
| :--- | :---: | :--- |
| [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L8) | `8` | `MAX_CONTENT_LENGTH=52428800` (`50 MB`) |
| [`.env.example`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env.example#L17) | `17` | `MAX_CONTENT_LENGTH=52428800 # 50MB` |
| [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L54) | `54` | `MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 100 * 1024 * 1024))` (`100 MB` fallback, overridden to `50 MB` by `.env`) |
| [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L59) | `59` | `MAX_URL_VIDEO_SIZE_MB = int(os.getenv("MAX_URL_VIDEO_SIZE_MB", 50))` (`50 MB`) |
| [`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py#L140) | `118` | `@app.errorhandler(413)` hardcoded `"File size exceeds the 50MB maximum limit."` |
| [`routes/dubbing_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py#L140) | `134` | Fallback `max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024)` |
| [`routes/api_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py#L120) | `114`, `246`, `439` | Hardcoded fallbacks `50 * 1024 * 1024` (`/api/upload`, `/api/jobs`) and `100 * 1024 * 1024` (`/api/jobs/incremental`) |
| [`services/upload_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/upload_service.py#L60) | `36` | Default parameter `max_size_bytes: int = 50 * 1024 * 1024`; missing `avi` extension in `ALLOWED_EXTENSIONS` |
| [`services/url_video_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/url_video_service.py#L742) | `741` | Fallback `int(getattr(BaseConfig, "MAX_URL_VIDEO_SIZE_MB", 50)) * 1024 * 1024` |
| [`templates/upload.html`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/templates/upload.html#L96) | `96`, `318`, `358`, `475` | UI text `Up to <strong>50MB</strong>`, `MAX_SIZE_BYTES = 50 * 1024 * 1024`, and two hardcoded `50MB` JS alert strings |
| [`tests/test_ui_pages.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_ui_pages.py#L273) & [`tests/test_section9_commercial_readiness.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_section9_commercial_readiness.py#L244) | `273`, `244` | Legacy test assertions expecting `"50MB"` on `/upload` and `BaseConfig.MAX_URL_VIDEO_SIZE_MB == 50` |

A post-change repository scan across `.env`, `.env.example`, `config.py`, `app.py`, `routes/`, `services/`, `templates/`, and `utils/` confirmed **zero residual `50 MB` / `52428800` upload limits remain** in active code.

---

## 2. Updated 1 GB Configuration

All size limits now derive from centralized configuration set to **`1 GB = 1,073,741,824` bytes** (`1024 * 1024 * 1024`):

- **[`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L8-L10) & [`.env.example`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env.example#L17-L19):**
  - `MAX_CONTENT_LENGTH=1073741824`
  - `MAX_URL_VIDEO_SIZE_MB=1024`
  - Preserved `MAX_VIDEO_DURATION_SECONDS=1500` (25 minutes) and left all GPU/AI settings untouched.
- **[`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L53-L65) (`BaseConfig`):**
  - `DEFAULT_MAX_UPLOAD_BYTES = 1024 * 1024 * 1024` (`1,073,741,824` bytes)
  - `MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", DEFAULT_MAX_UPLOAD_BYTES))`
  - `UPLOAD_CHUNK_SIZE = int(os.getenv("UPLOAD_CHUNK_SIZE", 8 * 1024 * 1024))` (`8 MB`)
  - `MIN_FREE_DISK_BUFFER_BYTES = int(os.getenv("MIN_FREE_DISK_BUFFER_BYTES", 100 * 1024 * 1024))` (`100 MB` safety headroom)
  - `REQUIRE_UPLOAD_AUTH = os.getenv("REQUIRE_UPLOAD_AUTH", "false").lower() == "true"`
  - `WTF_CSRF_ENABLED = os.getenv("WTF_CSRF_ENABLED", "true").lower() == "true"` (`TestingConfig` retains `WTF_CSRF_ENABLED = False`)
  - `MAX_URL_VIDEO_SIZE_MB = int(os.getenv("MAX_URL_VIDEO_SIZE_MB", 1024))` (`1 GB`)
- **[`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py#L81-L150):**
  - Registered `@app.context_processor` injecting `max_upload_bytes` (`1073741824`), `max_upload_label` (`"1 GB"`), and `max_duration_minutes` (`25`).
  - Updated `@app.errorhandler(413)` to dynamically format `app.config["MAX_CONTENT_LENGTH"]` via `format_size_limit(...)`, returning JSON `{"success": false, "error": "File size exceeds the 1 GB maximum limit."}` with status `413`.
  - Registered session-bound `csrf_token()` Jinja global via `utils.security.generate_secure_token`.
- **[`routes/dubbing_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py#L144-L169) & [`routes/api_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py#L52-L72):**
  - Replaced all `50 * 1024 * 1024` and `100 * 1024 * 1024` fallbacks with `BaseConfig.MAX_CONTENT_LENGTH`, centralized `_build_api_upload_service()`, and propagated `upload_service.last_error_code` (`400`, `413`, `507`) and `VideoSizeLimitExceededError` (`413`).
- **[`services/url_video_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/url_video_service.py#L332-L347):**
  - Updated `MAX_URL_VIDEO_SIZE_MB` fallback from `50` to `1024` and formatted size-limit error strings using `format_size_limit(...)`.

---

## 3. Backend Streaming Upload Changes

Upgraded [`services/upload_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/upload_service.py) so uploads up to `1 GB` never buffer full payloads in RAM:

1. **Bounded Chunked Disk Streaming (`8 MB` buffer):**
   - Instead of calling `file.seek(0, SEEK_END)` unconditionally or buffering payload into memory, `VideoUploadService.validate_file()` inspects `expected_size` / `content_length` (or `O(1)` seek position only when `stream.seekable()` is True).
   - `process_and_save()` reads from `file.stream.read(self.chunk_size)` (`8 MB` per read) and writes incrementally into a hidden staging file `uploads/.<uuid>.<ext>.part`.
   - Each chunk increments `bytes_written` and aborts immediately if `bytes_written > self.max_size_bytes` (`413`), closing and deleting `.part`.
   - Upon full stream completion and size verification, `os.replace(part_path, stored_path)` atomically promotes the final video file into `uploads/` outside `static/`.
2. **Unified Format & MIME Validation:**
   - Added `"avi"` to `ALLOWED_EXTENSIONS` (`{"mp4", "mov", "webm", "mkv", "avi"}`) and `"video/x-msvideo"`, `"video/avi"` to `ALLOWED_MIME_TYPES`, matching [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L59) and [`templates/upload.html`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/templates/upload.html#L86).
   - Explicit non-video MIME types (e.g., `text/plain` disguised with `.mp4`) are rejected with HTTP `400`, while valid browser/test `video/*` subtypes and `application/octet-stream` remain supported.
3. **Werkzeug Multipart Spooling Behavior:**
   - Flask/Werkzeug's multipart parser automatically spools file upload parts exceeding ~`500 KB` into `tempfile.SpooledTemporaryFile` on OS temp disk before handing `FileStorage.stream` to the route handler, while our `8 MB` chunk loop writes sequentially to `uploads/` without ever invoking full-file `.read()`.
4. **Measured Process Memory Overhead (`psutil`):**
   - During sequential streaming uploads from `10 MB` up to `1,073,741,824` bytes (`1 GB`), process RSS grew by `+4.66 MB` on the first call (lazy module imports) and remained flat between **`+0.00 MB` and `+0.45 MB`** across `49 MB`, `50 MB`, `100 MB`, `500 MB`, `900 MB`, and `1 GB`.

---

## 4. Frontend Upload Validation and Progress Changes

Updated [`templates/upload.html`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/templates/upload.html) while preserving the existing dark SyncStudio visual design, layout, Bootstrap/glass-card components, and tabs:

- **Dynamic Server-Driven Limit Label & Constants:** Dropzone subtitle displays `Up to <strong>{{ max_upload_label|default('1 GB') }}</strong> and <strong>{{ max_duration_minutes|default(25) }} minutes</strong>`; JavaScript initializes `MAX_SIZE_BYTES = {{ max_upload_bytes|default(1073741824) }}` and formats selected sizes accurately in `KB`, `MB`, or `GB`.
- **Real `XMLHttpRequest` Upload Progress:** Replaced `fetch()` with `XMLHttpRequest` (`xhr.upload.addEventListener('progress', ...)`), driving `#uploadProgressContainer` (`#uploadProgressBar`, `#uploadProgressPercent`, `#uploadProgressBytes`, `#uploadProgressStatus`) strictly from actual browser byte transfer events (`ev.loaded / ev.total`) with no fake timers.
- **Best-Effort Client Duration Check + CSRF Headers:** Added `<video preload="metadata">` pre-validation warning for durations `> 1500s` (with backend FFprobe remaining authoritative), hidden `csrf_token` field, `X-CSRFToken`, and `X-Upload-File-Size` headers.

---

## 5. Duration Limit Verification

The **25-minute (`1500` seconds)** maximum video duration limit remains strictly enforced independently of the `1 GB` file size increase:

- `BaseConfig.MAX_VIDEO_DURATION_SECONDS = 1500` and `BaseConfig.MAX_URL_VIDEO_DURATION_SECONDS = 1500` were preserved unchanged in [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L10) and [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L60).
- Every uploaded file in `VideoUploadService.process_and_save()` is probed via `probe_media_info()` after streaming to disk; any video with `duration > 1500.0s` (verified with a `2 MB`, `26-minute / 1560s` test fixture) is rejected with HTTP `400` (`"Maximum supported video duration is 25 minutes."`) and immediately deleted from `uploads/`.
- Verified by `test_11_duration_limit`, `test_05_25min_ffprobe_upload_validation`, `test_direct_video_duration_exceeded_rejected`, and `test_05_edge_cases_corrupt_duration_disk_interrupted_auth_csrf`.

---

## 6. Error Handling and Cleanup Verification

| Scenario | Behavior Implemented & Verified | HTTP Status |
| :--- | :--- | :---: |
| **Missing / Empty (`0 B`) File** | Rejected before creating DB job or permanent file | `400` |
| **Invalid Extension (`.exe`, `.sh`, `.txt`)** | Rejected before disk write via extension whitelist | `400` |
| **Disallowed MIME (`text/plain` on `.mp4`)** | Rejected with `Invalid video content type` | `400` |
| **Corrupted Container (`strict_media_validation=True`)** | Probed with FFprobe/FFmpeg; unlinked from `uploads/` when `not has_video` or `duration <= 0` | `400` |
| **Video > 25 Minutes (`1560s`, < 1 GB)** | Rejected and unlinked immediately after duration probe | `400` |
| **Size > 1 GB (`1,073,741,825` B / `1.1 GB`)** | Rejected via declared size or mid-stream byte cap; `.part` file unlinked | `413` |
| **Insufficient Disk Space (`shutil.disk_usage` / `ENOSPC`)** | Pre-checked with `100 MB` buffer + mid-stream `OSError(ENOSPC)` catch; `.part` unlinked | `507` |
| **Interrupted / Truncated Upload** | Mid-stream `OSError` or `bytes_written < expected_size` deletes `.part` immediately; startup also sweeps stale `.*.part` files via `cleanup_stale_part_files()` | `400` |
| **Auth / CSRF / Cross-User Access** | Optional `REQUIRE_UPLOAD_AUTH=True` returns `401`; session CSRF check on `/upload` (`WTF_CSRF_ENABLED=True`, non-testing) returns `403` when missing/invalid; `verify_job_authorization` & `check_job_api_auth` return `403` on cross-user access (including `/api/jobs/<id>/lipsync`) | `401` / `403` |

---

## 7. Server / Proxy Timeout Review

An inspection of the project root confirmed **no reverse-proxy or external WSGI/container configuration files exist in this repository** (no `nginx.conf`, `gunicorn.conf.py`, `uwsgi.ini`, `Dockerfile`, `Procfile`, `wsgi.py`, or `web.config`). Only [`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py) (`app.run(..., threaded=True)`) and the legacy static prototype [`main.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/main.py) are present.

- **Local Development (`python app.py`):** Werkzeug's built-in HTTP development server is threaded and does not enforce a short upstream request body timeout or `client_max_body_size` cap, so `1 GB` uploads succeed directly subject to Flask `MAX_CONTENT_LENGTH=1073741824`.
- **Production Deployment Notes (When Placing Behind a Proxy/WSGI Server):** Because uploading `1 GB` over a `10–25 Mbps` uplink can take `5–14 minutes`, any external reverse proxy or WSGI server added later should configure matching limits:
  - **Nginx:** `client_max_body_size 1024m;`, `proxy_request_buffering off;`, `client_body_timeout 900s;`, `proxy_read_timeout 900s;`
  - **Gunicorn / Waitress:** `--timeout 900` (or Waitress `channel_timeout=900`, `max_request_body_size=1073741824`)
  - **Cloudflare / Managed WAF Note:** Free/Pro proxy tiers typically cap single HTTP request bodies at `100 MB` unless chunked or direct-to-origin endpoints are used (see Section 10).

---

## 8. Upload Size Test Results Table

### 8.1 Streaming Size Matrix & Memory Benchmark

Executed via [`tests/test_prompt3_upload_limit.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt3_upload_limit.py) and measured with `psutil` using non-seekable `8 MB` chunk streaming (`VideoUploadService.process_and_save`, temporary disk files cleaned up immediately after verification):

| Test Payload | Exact Size (Bytes) | Outcome | HTTP Code | Observed Duration | RSS Before -> After (Delta) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10 MB** | `10,485,760` | Accepted | `201` | `0.287s` | `649.04 MB -> 653.70 MB` (`+4.66 MB`) |
| **49 MB** | `51,380,224` | Accepted | `201` | `0.073s` | `653.71 MB -> 654.15 MB` (`+0.45 MB`) |
| **50 MB** | `52,428,800` | Accepted | `201` | `0.072s` | `654.15 MB -> 654.17 MB` (`+0.02 MB`) |
| **100 MB** | `104,857,600` | Accepted | `201` | `0.120s` | `654.17 MB -> 654.18 MB` (`+0.01 MB`) |
| **500 MB** | `524,288,000` | Accepted | `201` | `0.385s` | `654.18 MB -> 654.20 MB` (`+0.02 MB`) |
| **900 MB** | `943,718,400` | Accepted | `201` | `0.674s` | `654.20 MB -> 654.23 MB` (`+0.02 MB`) |
| **1 GB** | `1,073,741,824` | Accepted | `201` | `0.807s` | `654.23 MB -> 654.23 MB` (`+0.00 MB`) |
| **Above 1 GB (`1 GB + 1 B`)** | `1,073,741,825` | Rejected (`.part` deleted) | `413` | `0.936s` | `654.23 MB -> 654.23 MB` (`+0.00 MB`) |

### 8.2 Automated Pytest Suites (`98 / 98 Passed`)

Command: `.venv\Scripts\python.exe -m pytest tests/test_prompt3_upload_limit.py tests/test_upload.py tests/test_url_video_service.py tests/test_ui_pages.py tests/test_routes.py tests/test_section9_commercial_readiness.py tests/test_prompt8c_lipsync_gpu_segmentation.py tests/test_prompt2_reliability.py -v --tb=short`

| Test Suite | Passed | Failed | Key Coverage |
| :--- | :---: | :---: | :--- |
| [`tests/test_prompt3_upload_limit.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt3_upload_limit.py) | **11** | 0 | Config/UI `1 GB`, 7 accepted size tiers (`10 MB`–`1 GB`) with RSS check, `> 1 GB` `413`, live FFmpeg MP4 `POST /api/upload`, corrupted/MIME/ext/duration/disk/ENOSPC/interrupted/CSRF/auth/cross-user checks |
| [`tests/test_upload.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_upload.py) | **8** | 0 | Extension whitelist, UUID filename storage outside `static/`, HTML/API uploads |
| [`tests/test_url_video_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_url_video_service.py) | **14** | 0 | URL SSRF guard, `1 GB` URL size check, duration limit, corrupt cleanup |
| [`tests/test_ui_pages.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_ui_pages.py) | **24** | 0 | Auth/dashboard/upload UI (`"1 GB"` check), cross-user isolation (`403`) |
| [`tests/test_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_routes.py) | **8** | 0 | Page routes, API job creation & validation |
| [`tests/test_section9_commercial_readiness.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_section9_commercial_readiness.py) | **17** | 0 | `MAX_CONTENT_LENGTH == 1 GB`, `MAX_URL_VIDEO_SIZE_MB == 1024`, security, `25m` limit |
| [`tests/test_prompt8c_lipsync_gpu_segmentation.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8c_lipsync_gpu_segmentation.py) | **8** | 0 | GPU/lipsync/segmentation & `>25m` upload rejection |
| [`tests/test_prompt2_reliability.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt2_reliability.py) | **8** | 0 | Logger, bounded worker, GPU lock, startup recovery, TTS timeout, cleanup |
| **Total** | **98** | **0** | Verified after all final edits (`91.34s`) |

### 8.3 End-to-End 24-Second Dubbing Pipeline Regression (`hi` & `kn`)

Executed against live `create_app()` (`TESTING=False`, `standard` profile, NVIDIA RTX 3050 6GB GPU CUDA `12.4`, `BypassSandbox: true` for live cloud TTS access):

- **Hindi (`hi`) — Job `7100f1f9-97d8-4d37-aa68-ba73b0afe98e`:** `status=COMPLETED`, `sync_type=lip_synchronized`, `elapsed=114.97s`, output `2,155,009` bytes, `GET /download/<job_id>` -> **`HTTP 200`**, `peak_vram=1337.7 MB`.
- **Kannada (`kn`) — Job `66f50714-51a9-4df8-bcea-a0eaa2b30db5`:** `status=COMPLETED`, `sync_type=lip_synchronized`, `elapsed=40.07s`, output `2,151,084` bytes, `GET /download/<job_id>` -> **`HTTP 200`**, `peak_vram=1337.7 MB`.
- **Application Log:** `logs/dubsync.log` (`622,484` bytes) recorded both jobs cleanly.

---

## 9. Modified Files List

Pre-edit backups of all 11 modified existing files were saved to `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\prompt3_backups\`.

| File | Purpose of Change |
| :--- | :--- |
| [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env) | Set `MAX_CONTENT_LENGTH=1073741824` and `MAX_URL_VIDEO_SIZE_MB=1024` |
| [`.env.example`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env.example) | Updated documented default limits to `1073741824 # 1GB` and `1024` |
| [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py) | Added `DEFAULT_MAX_UPLOAD_BYTES` (`1 GB`), `UPLOAD_CHUNK_SIZE`, `MIN_FREE_DISK_BUFFER_BYTES`, `REQUIRE_UPLOAD_AUTH`, `WTF_CSRF_ENABLED`, updated `MAX_URL_VIDEO_SIZE_MB=1024` |
| [`services/upload_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/upload_service.py) | Added `format_size_limit()`, `avi` format support, MIME filtering, disk-space pre-check + `ENOSPC` (`507`), `8 MB` chunked `.part` streaming, `strict_media_validation`, and stale `.part` cleanup |
| [`services/url_video_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/url_video_service.py) | Updated default URL size limit fallback from `50` MB to `1024` MB (`1 GB`) and size error formatting |
| [`app.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/app.py) | Added session `csrf_token()` Jinja global, upload-limit context processor, startup `.part` cleanup, and dynamic `1 GB` HTTP `413` handler |
| [`routes/dubbing_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py) | Added `REQUIRE_UPLOAD_AUTH`, session CSRF check on `POST /upload`, centralized config & `strict_media_validation` wiring, `X-Upload-File-Size` check, and HTTP `413`/`507` status propagation |
| [`routes/api_routes.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py) | Added `_build_api_upload_service()`, `REQUIRE_UPLOAD_AUTH` enforcement, centralized `1 GB` defaults across `/api/upload`, `/api/jobs`, and `/api/jobs/incremental`, `413`/`507` status propagation, and `check_job_api_auth` on `/api/jobs/<id>/lipsync` |
| [`templates/upload.html`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/templates/upload.html) | Updated label to `1 GB`, added hidden `csrf_token`, real `XMLHttpRequest` upload progress bar (`#uploadProgressContainer`), dynamic byte formatting, and client duration check while keeping UI layout intact |
| [`tests/test_ui_pages.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_ui_pages.py) | Updated `/upload` UI test assertion from `"50MB"` to `"1 GB"` |
| [`tests/test_section9_commercial_readiness.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_section9_commercial_readiness.py) | Updated upload & URL limit assertions to `1 GB` (`1,073,741,824` bytes) and `1024` MB |
| [`tests/test_prompt3_upload_limit.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt3_upload_limit.py) | **New file** — comprehensive test suite for `10 MB`–`1 GB` streaming matrix, `> 1 GB` rejection, memory bounds, FFmpeg MP4 HTTP upload, edge cases, auth, and CSRF |

---

## 10. Remaining Limitations

1. **Not Multi-Request Resumable Chunking:** Browser uploads use a **single `multipart/form-data` `XMLHttpRequest`** streamed in `8 MB` chunks on the server; multi-request resumable protocols (such as TUS or explicit chunk-index reassembly across browser refreshes) are **not** implemented.
2. **Browser Refresh / Network Drop Behavior:** If a user closes or refreshes the browser tab mid-upload on a `900 MB` file, the interrupted `.part` staging file is discarded safely on disk, and the user must restart the upload from `0%`.
3. **Werkzeug Multipart Temporary Spooling:** Flask/Werkzeug spools incoming multipart file parts `> 500 KB` into OS temp storage (`tempfile.SpooledTemporaryFile`) before dispatching to the route handler, meaning a `1 GB` upload temporarily touches OS temp storage before being streamed into `uploads/` (so OS temp drive and `uploads/` drive together require adequate free space, typically `>= 2.2 GB` free when uploading a `1 GB` file).
4. **Reverse Proxy & CDN Deployment Requirements:** Any future Nginx, Apache, Gunicorn, or Cloudflare proxy placed in front of DubSync AI will reject uploads `> 100 MB` or time out unless its body-size limit (`client_max_body_size 1024m`) and read/body timeouts (`900s`) are explicitly increased.
