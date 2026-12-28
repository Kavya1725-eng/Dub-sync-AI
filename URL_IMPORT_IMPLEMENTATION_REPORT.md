# DubSync AI — Production Video URL Ingestion System Report

## 1. Executive Summary
DubSync AI has been upgraded with a production-grade, modular, and secure Video URL Ingestion Subsystem in `services/url_video_service.py`. The ingestion architecture supports local file uploads alongside direct and platform-specific video URLs (YouTube, Instagram, Facebook, Direct `.mp4`/`.webm`/`.mov`/`.mkv`), while strictly enforcing Anti-SSRF security guards, duration and file size boundaries, and physical video container verification via FFprobe and OpenCV.

---

## 2. Ingestion Architecture & Provider Adapters

The URL ingestion subsystem implements a clean provider-adapter design pattern, decoupling platform-specific fetching from the central dubbing pipeline:

```
URLVideoService (services/url_video_service.py)
  ├── SSRFValidator (Strict IP resolution, loopback, metadata, RFC1918 filtering)
  ├── BaseURLAdapter (Abstract interface)
  │     ├── DirectVideoAdapter (.mp4, .webm, .mov, .mkv, streaming video endpoints)
  │     ├── YouTubeAdapter (YouTube Standard, Shorts, youtu.be)
  │     ├── InstagramAdapter (Instagram Reels, Videos, Posts)
  │     └── FacebookAdapter (Facebook Watch, Reels, Videos)
```

### 2.1 Supported Input Formats & URL Providers

| Provider / Type | URL Formats Supported | Resolution / Output | Fetch Strategy |
| :--- | :--- | :--- | :--- |
| **Local File Upload** | `.mp4`, `.mov`, `.webm`, `.mkv` (Max 50MB) | Source Resolution | Multi-part stream upload with MIME validation |
| **Direct Video URLs** | `http(s)://.../video.mp4`, `.webm`, `.mov`, `.mkv` | Up to 1080p | Chunked HTTP streaming with size caps |
| **YouTube** | `youtube.com/watch?v=...`, `youtu.be/...`, `youtube.com/shorts/...` | Up to 720p HD / source FPS | Hardened `yt-dlp` adapter without DRM bypass |
| **Instagram** | `instagram.com/reel/...`, `instagram.com/p/...` | Up to 720p HD | Hardened `yt-dlp` adapter (public reels) |
| **Facebook** | `facebook.com/watch/?v=...`, `fb.watch/...` | Up to 720p HD | Hardened `yt-dlp` adapter (public videos) |

---

## 3. Security & Anti-SSRF Protections

The system enforces strict multi-layered security controls to protect server infrastructure and isolated local storage:

1. **Anti-SSRF Validation (`SSRFValidator`)**:
   - **Scheme Whitelist**: Allows strictly `http://` and `https://`. Rejects `file://`, `ftp://`, `gopher://`, `data:`, `blob:`, and arbitrary URI schemes.
   - **Localhost & Loopback Filter**: Rejects `localhost`, `127.0.0.1`, `::1`, `127.0.0.0/8`.
   - **Private IP (RFC1918) Filter**: Resolves DNS hostnames and blocks `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `100.64.0.0/10`.
   - **Cloud Metadata Protection**: Blocks `169.254.169.254`, `metadata.google.internal`, `instance-data`.
   - **DNS Resolution Check**: Pre-resolves domain names with `socket.getaddrinfo` to ensure target IP is routable on public networks before issuing requests.

2. **Resource Boundaries**:
   - `MAX_URL_VIDEO_SIZE_MB`: Defaults to 50 MB (configurable in `config.py`).
   - `MAX_URL_VIDEO_DURATION_SECONDS`: Defaults to 1500s (25 minutes).
   - `URL_DOWNLOAD_TIMEOUT_SECONDS`: Defaults to 120s with per-chunk timeout.

3. **Media Decodability & Physical Verification**:
   - Checks file exists, size > 1KB, and decodes frame count, FPS, and dimensions with OpenCV `cv2.VideoCapture` and FFprobe before admitting video into the pipeline.
   - Partial or corrupt download files are immediately wiped from disk on any exception.

4. **Public Access Policy & DRM Respect**:
   - Does **not** bypass paywalls, login gates, DRM, or private accounts.
   - Protected or private media triggers a safe, human-readable error:
     `"Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."`

---

## 4. REST Endpoints & User Workflow

### 4.1 Check Video URL
- **Endpoint**: `POST /api/video/check-url` (or `GET /api/video/check-url?url=...`)
- **Request Payload**:
  ```json
  { "url": "https://www.youtube.com/watch?v=sample" }
  ```
- **Response**:
  ```json
  {
    "success": true,
    "metadata": {
      "url": "https://www.youtube.com/watch?v=sample",
      "provider": "youtube",
      "title": "Quantum Physics Lecture",
      "original_filename": "youtube_sample.mp4",
      "duration_seconds": 45.0,
      "resolution": [1280, 720],
      "fps": 30.0,
      "thumbnail_url": "https://img.youtube.com/vi/sample/0.jpg",
      "is_downloaded": false
    }
  }
  ```

### 4.2 Job Creation via URL or Upload
- **Endpoint**: `POST /api/jobs` and `POST /upload`
- **Fields**:
  - `video_url` (optional string): Ingests online URL via `URLVideoService`
  - `video` (optional multipart file): Uploads local file via `VideoUploadService`
  - `source_language`: `"en"`
  - `source_accent`: `"universal"` / `"indian"` / `"american"` / `"british"`
  - `target_language`: `"hi"` (Hindi) or `"kn"` (Kannada)
  - `quality_profile`: `"standard"` (720p HD) / `"fast"` (360p @ 15fps) / `"high"` (1080p)

---

## 5. Frontend URL Import Interface

In `templates/upload.html`, the UI provides two clearly segregated tabs:
1. `[ Upload Video ]`: Drag-and-drop zone with instant file size and format validation.
2. `[ Import from URL ]`:
   - URL text box with placeholder and provider badges: `YouTube • Instagram • Facebook • Direct video URL`
   - `[ Check URL ]` button providing instant title, duration, resolution, and provider metadata preview card.
   - Quality profile cards: **Standard HD** (Recommended), **Fast**, and **High Quality**.
   - `[ START DUBBING ]` button transitioning smoothly to `/processing/<job_id>`.

---

## 6. Test Suite & Verification Summary

| Test Case | Description | Result |
| :--- | :--- | :--- |
| `test_ssrf_blocks_localhost_and_loopback` | Verifies rejection of 127.0.0.1, localhost, ::1 | **PASSED** |
| `test_ssrf_blocks_private_rfc1918_ips` | Verifies rejection of 10.0.0.1, 192.168.1.1, 172.16.0.1 | **PASSED** |
| `test_ssrf_blocks_cloud_metadata_ips` | Verifies rejection of 169.254.169.254 & cloud metadata | **PASSED** |
| `test_unsupported_schemes_rejected` | Verifies rejection of `file://`, `ftp://`, `gopher://` | **PASSED** |
| `test_valid_http_https_urls_accepted` | Verifies acceptance of valid public YouTube, IG, FB, direct URLs | **PASSED** |
| `test_adapter_resolution_order` | Verifies adapter dispatch for YouTube, IG, FB, and Direct URLs | **PASSED** |
| `test_direct_video_download_success` | Verifies chunked streaming and OpenCV decodability | **PASSED** |
| `test_direct_video_oversized_rejected` | Verifies size limit threshold enforcement | **PASSED** |
| `test_direct_video_duration_exceeded_rejected` | Verifies duration limit enforcement | **PASSED** |
| `test_direct_video_corrupted_file_cleanup` | Verifies cleanup of partial/corrupted downloads | **PASSED** |
| `test_youtube_adapter_inspect` | Verifies YouTube metadata inspection | **PASSED** |
| `test_instagram_adapter_inspect` | Verifies Instagram Reel inspection | **PASSED** |
| `test_facebook_adapter_inspect` | Verifies Facebook video inspection | **PASSED** |
| `test_private_or_restricted_url_graceful_error`| Verifies safe user-facing error on restricted content | **PASSED** |

**Total URL & Upload Tests Passing**: 25/25 (100%)
