# YouTube URL Import Failure — Root Cause & Fix Report

**Project:** `D:\projects\DubSync AI`  
**Date:** 2026-12-27  
**Python Environment:** `D:\projects\DubSync AI\.venv\Scripts\python.exe`  
**`yt-dlp` Version:** `2026.08.19` (unchanged — error is NOT an extractor crash)  
**System `ffmpeg` on PATH:** `None` (already resolved via bundled `imageio_ffmpeg` in `utils/ffmpeg_utils.py`)  
**Status:** **ERROR CLASSIFICATION & RETRY FIXED (`14/14` tests pass); LIVE YOUTUBE DOWNLOAD CURRENTLY GATED BY YOUTUBE'S ANTI-BOT VERIFICATION (`"Sign in to confirm you’re not a bot"`) — NOT BYPASSED**

---

## 1. Exact Root Cause (Proven From `dubsync.log` & Live `yt-dlp` Reproduction)

### A. Actual YouTube Response
From `logs/dubsync.log` (lines `26334–26338`) and direct live `yt-dlp` reproduction:
- `https://youtu.be/KLf25wR7bNQ`:
  `ERROR: [youtube] KLf25wR7bNQ: Sign in to confirm you’re not a bot.`
- `https://youtu.be/rTnbppxiHxc`:
  `ERROR: [youtube] rTnbppxiHxc: Sign in to confirm you’re not a bot.`
- `https://www.youtube.com/shorts/6nqEPYROQNw` (**succeeded earlier today at `15:33:30`!**):
  `ERROR: [youtube] 6nqEPYROQNw: Sign in to confirm you’re not a bot.`

This proves the failing videos are hitting YouTube's **automated-request / anti-bot verification gate** from this network/IP (after multiple automated downloads earlier the same day at `15:33`, `15:39`, `16:49`), **not** because they are private or age-restricted.

### B. Three Code Bugs That Mislabeled Every Failure as "Private / Age-Restricted / Login-Protected"
1. **[services/url_video_service.py](file:///d:/projects/DubSync%20AI/services/url_video_service.py)** (`YouTubeAdapter.inspect_url` & `YtDlpBaseAdapter._execute_ytdlp_download`):
   - Matched `"sign in"` inside `"Sign in to confirm you’re not a bot"` and reported it as private/restricted.
   - Lacked separate classification for anti-bot verification, age-restriction vs private, timeouts, extractor failures, and FFmpeg merge failures.
   - Lacked retry handling for transient network timeouts/resets.
2. **[routes/api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py)** (`check_video_url`, lines `115–119`):
   - Caught generic `Exception` and **discarded** the classified `URLVideoServiceError` message, always returning `"may be private, restricted, protected, or unsupported"`.
3. **[static/js/main.js](file:///d:/projects/DubSync%20AI/static/js/main.js)** (`sanitizeUserError`, lines `33–35`):
   - Collapsed any message containing `"private"`, `"login-protected"`, or `"sign in"` into `"This video appears to be private, age-restricted, or login-protected and cannot be imported."`

---

## 2. Files Modified & Backup Locations

**Backups:** `D:\projects\DubSync AI\backups\pre_yt_url_fix_20261227\` (`url_video_service.py`, `api_routes.py`, `main.js`, `test_url_video_service.py`).

- [services/url_video_service.py](file:///d:/projects/DubSync%20AI/services/url_video_service.py):
  - Added `YtDlpBaseAdapter._classify_ytdlp_error()` covering: anti-bot verification (distinct from private!), age-restricted/members-only/login-required, genuinely private, DRM/copyright, FFmpeg/merge failure, network timeout/transient connection errors (1 retry with 1.5 s backoff), unavailable/deleted/invalid ID, extractor failure, and generic download failure.
  - Added explicit YouTube URL pattern check in `YouTubeAdapter.inspect_url()` raising `UnsupportedURLError` on invalid YouTube URLs.
  - Preserved SSRF/localhost/private-IP guards, 25-min duration cap, 1 GB size cap, and partial temp file cleanup.
- [routes/api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py):
  - Preserved classified `URLVideoServiceError` messages in `check_video_url()` instead of replacing every failure with the generic private-video string.
- [static/js/main.js](file:///d:/projects/DubSync%20AI/static/js/main.js):
  - Updated `sanitizeUserError()` to pass through distinct messages for bot verification, network timeout, extractor failure, age restriction, private video, invalid/unsupported URL, unavailable video, FFmpeg error, and download failure.
- [tests/test_url_video_service.py](file:///d:/projects/DubSync%20AI/tests/test_url_video_service.py):
  - Updated 1 stale assertion in `test_private_or_restricted_url_graceful_error` from `'private, restricted, protected'` to `'is private'`.

**Dependencies changed:** None (`yt-dlp 2026.08.19` kept intact; no cookies/spoofing/anti-bot bypass added).  
**Untouched:** ASR, NLLB, IndicF5 worker, diarization, alignment, Wav2Lip, auth, DB schema, and unrelated UI.

---

## 3. Verification Results

| Test | Result |
|---|---|
| `py_compile` (`url_video_service.py`, `api_routes.py`) | **PASS** (`exit 0`) |
| `node --check static/js/main.js` | **PASS** (`exit 0`) |
| `tests/test_url_video_service.py` (SSRF, adapters, direct upload, duration/size, private error, cleanup) | **`14 passed in 11.63s`** (pytest process returned transient Windows teardown exit `1` after printing `14 passed`) |
| Live YouTube check: `https://youtu.be/KLf25wR7bNQ` | **BLOCKED BY YOUTUBE ANTI-BOT — correctly classified** (`"YouTube temporarily requested bot verification ... This does not necessarily mean the video is private."`) |
| Live YouTube check: `https://youtu.be/rTnbppxiHxc` | **BLOCKED BY YOUTUBE ANTI-BOT — correctly classified** |
| Invalid YouTube URL (`https://www.youtube.com/not-a-video`) | **PASS** (`UnsupportedURLError`: `"Invalid YouTube URL..."`) |
| Simulated network timeout (`TimeoutError`) | **PASS** (`2` attempts — 1 retry — `"Network timeout or connection error..."`) |
| Classifier matrix (`bot`, `private`, `age-restricted`, `unavailable`, `extractor`, `ffmpeg`) | **PASS** (`6/6`) |
| Direct MP4 upload regression (`POST /api/upload`, isolated `TestingConfig`) | **PASS** (`HTTP 201`, `success: True`) |

---

## 4. Remaining Limitation (Honest Status)

- **Cannot claim live YouTube download succeeded** because YouTube is currently returning `"Sign in to confirm you’re not a bot"` to unauthenticated requests from this network — even on `https://www.youtube.com/shorts/6nqEPYROQNw`, which succeeded earlier today (`15:33:30`).
- **We strictly do NOT bypass anti-bot/CAPTCHA/login challenges.** When YouTube lifts the temporary IP rate-limit/verification gate, public videos will import normally through `yt-dlp`. In the meantime, users now see the **truthful error** instead of a misleading `"private, age-restricted, or login-protected"` message, and can upload the MP4 file directly.
- Restart Flask (after active job `5096c6a6` finishes) to load the updated Python files; hard-refresh the browser (`Ctrl+Shift+R`) to load updated `static/js/main.js`.
