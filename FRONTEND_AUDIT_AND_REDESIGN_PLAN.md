# DUBSYNC AI — DETAILED FRONTEND AUDIT & REDESIGN PLAN

**Stage:** Prompt 1 (Read-Only Frontend Audit & Redesign Plan)  
**Project:** DubSync AI (`c:\Users\User\OneDrive\Desktop\projects\DubSync AI`)  
**Architecture:** Monolithic Python Flask 3 Application (`app.py`) with Jinja2 Templates, Vanilla CSS (`static/css/style.css`), and Vanilla JS (`static/js/main.js`)  
**Target Cloud Compatibility:** Microsoft Azure App Service (Monolithic WSGI / Gunicorn)

---

## 1. Existing Page Inventory

All 27 HTML templates, 1 shared stylesheet, 1 shared JavaScript file, and 4 Flask route blueprints were inspected in full.

### 1.1 Active Connected Templates (Rendered by Flask Blueprints)

| Template File | Route(s) & HTTP Methods | Blueprint (`routes/`) | Auth Required | Current Role in Application |
| :--- | :--- | :--- | :--- | :--- |
| `templates/base.html` | Shared Layout | All Blueprints | Public / Auth | Master layout: `<head>`, Welcome Splash overlay, sticky top navbar, flash messages, `<main>`, footer, theme toggle script, and `main.js`. |
| `templates/index.html` | `GET /`, `GET /home` | `main.index` (`main_routes.py`) | No | Public landing page: video-background hero, animated SVG face mesh, 6 feature cards, 3-step workflow, language matrix, CTA section. |
| `templates/about.html` | `GET /about` | `main.about` (`main_routes.py`) | No | Public product overview, 4 stat cards, and 8 technology stack badges. |
| `templates/articles.html` | `GET /articles` | `main.articles` (`main_routes.py`) | No | Public Knowledge Hub displaying 3 static cards on pause alignment, translation, and lip sync (not linked in main navbar). |
| `templates/auth/login.html` | `GET, POST /login` | `auth.login` (`auth_routes.py`) | No (Redirects to `/dashboard` if logged in) | User sign-in form (`email` [accepts email or username], `password`, `remember`). |
| `templates/auth/register.html` | `GET, POST /register` | `auth.register` (`auth_routes.py`) | No (Redirects to `/dashboard` if logged in) | New user registration form (`username`, `email`, `password`, `confirm_password`). |
| `templates/dashboard.html` | `GET /dashboard` | `auth.dashboard` (`auth_routes.py`) | Yes (`@login_required`) | Authenticated user workspace: welcome banner, GPU/VRAM HUD, benchmark metrics HUD, 25-min segmentation rules, speaker voice table, 4 job counters, and recent jobs table. |
| `templates/account.html` | `GET /account`, `GET /profile` | `auth.account` (`auth_routes.py`) | Yes (`@login_required`) | User account profile: username, email, member-since date, auth hash label, job counts, and storage security note. |
| `templates/upload.html` | `GET, POST /upload`, `GET, POST /new` | `dubbing.upload_page` (`dubbing_routes.py`) | No (Attaches `current_user.id` if logged in) | Primary New Dubbing studio: Dual-tab input (Local File Upload up to 50MB or URL Import with `/api/video/check-url`), Target Language (`hi`/`kn`), Source Accent (`universal`/`indian`/`american`/`british`), Quality Profile (`standard`/`fast`/`high`), AJAX form submission. |
| `templates/processing.html` | `GET /processing/<job_id>` | `dubbing.processing_page` (`dubbing_routes.py`) | Owner-gated (`verify_job_authorization`) | Real-time job progress page: elapsed timer, progress bar, multi-segment breakdown (Parts 1–3), Wav2Lip frame counter, 10-stage pipeline grid, live execution terminal, hardware/speaker/job telemetry sidebar, SSE (`/api/jobs/<id>/events`) + polling (`/api/jobs/<id>/incremental_status`). |
| `templates/result.html` | `GET /result/<job_id>` | `dubbing.result_page` (`dubbing_routes.py`) | Owner-gated (`verify_job_authorization`) | Completed/failed job result page: HTML5 video player (`/stream/<job_id>`), collapsible original source video (`/stream_original/<job_id>`), processing summary sidebar, segmented part download links (`/api/jobs/<id>/segments/<part>/download`), and full MP4 download (`/download/<job_id>`). |
| `templates/ dictionary.html` | `GET /dictionary` | `dubbing.dictionary_page` (`dubbing_routes.py`) | No (Uses `current_user.id` if logged in) | Custom Dictionary manager: Add/Edit pronunciation & translation override terms, filter by language (`all`/`hi`/`kn`), live search, enable/disable switch, CSV import modal, and CSV export (`/api/dictionary/export`). |
| `templates/history.html` | `GET /history` | `dubbing.history_page` (`dubbing_routes.py`) | Yes (`@login_required`) | User's personal dubbing history: client-side status filter pills (`All`, `Completed`, `In Progress`, `Failed`), filename search input, table of jobs with Result/Monitor/Details links, Download button, and AJAX Delete button (`DELETE /api/jobs/<id>`). |
| `templates/errors/404.html` | Error Handler `404` | `app.py` | No | Custom 404 Page Not Found view extending `base.html`. |
| `templates/errors/500.html` | Error Handler `500` | `app.py` | No | Custom 500 Internal Server Error view extending `base.html`. |

---

### 1.2 Unrouted / Legacy / Dead Templates Found in `templates/`

During the audit, 12 templates in `templates/` (plus `main.py` in the root folder) were verified to have **no active route** in `routes/main_routes.py`, `routes/auth_routes.py`, `routes/dubbing_routes.py`, or `app.py`:

| Template File | Status | Findings & Risks |
| :--- | :--- | :--- |
| `templates/profile.html` | Unrouted 1-line alias (`{% extends "account.html" %}`) | `/profile` in `auth_routes.py` directly renders `account.html`. |
| `templates/login.html` | Unrouted legacy template | Contains non-functional "Continue with Google / Apple / Phone" buttons (`<form>` with no `action` or `method`). Referenced only by unused FastAPI `main.py`. Active Flask route `/login` renders `templates/auth/login.html`. |
| `templates/features.html` | Unrouted static page | Branding says `DubbingAI` instead of `DubSync AI` and references unrelated features ("Google ADK Agent", "MCP Toolbox for Databases", "WebSocket Live Translation"). |
| `templates/how_it_works.html` | Unrouted static page | Branding says `DubbingAI`; duplicates workflow already on `index.html` and `about.html`. |
| `templates/demo.html` | Unrouted static page | Calls `url_for('dubbing.studio_page')`, which **does not exist** in `dubbing_routes.py` (would crash with `BuildError` if rendered). |
| `templates/voices.html` | Unrouted static page | Contains an unrouted `#enrollVoiceForm` modal with no backend endpoint or JS handler. |
| `templates/studio.html` | Unrouted duplicate studio | Calls `url_for('dubbing.projects_page')` (non-existent endpoint) and includes a non-functional "Google ADK Dubbing Orchestrator" drawer. |
| `templates/job_detail.html` | Unrouted legacy job view | Superseded by `processing.html` and `result.html`. Note: `GET /jobs/<job_id>` in `dubbing_routes.py` is a redirect router to `result_page` or `processing_page` and does not render `job_detail.html`. |
| `templates/projects.html` | Unrouted legacy history | Calls `url_for('dubbing.studio_page')` and `url_for('dubbing.project_detail')` (neither route exists). Superseded by `history.html`. |
| `templates/project_detail.html` | Unrouted legacy detail | Calls `url_for('dubbing.projects_page')` (does not exist). Superseded by `result.html`. |
| `templates/live.html` | Unrouted static UI | Microphone orb UI with no JavaScript handlers or WebSocket backend. |
| `templates/chat.html` | Unrouted static UI | Chat UI for "Google ADK Dubbing Orchestrator" with no JavaScript handlers or backend route. |
| `templates/settings.html` | Unrouted static UI | Preferences form with a "Save Preferences" button that has no `<form>`, no `id`, and no JS/backend handler. |

> **Preservation Note:** Per Strict Project Preservation Rules, no files will be deleted unless authorized, and all active routes and templates will remain 100% functional.

---

## 2. Existing User Journey & Technical Wiring

### 2.1 End-to-End Connected User Workflow

```mermaid
flowchart LR
    A["Homepage (GET /)"] --> B["Register (POST /register)"]
    B --> C["Login (POST /login)"]
    C --> D["Dashboard (GET /dashboard)"]
    A --> E["New Dubbing (GET /upload or /new)"]
    D --> E
    E -->|"Optional: POST /api/video/check-url"| E
    E -->|"POST /upload (AJAX FormData)"| F["Processing (GET /processing/<job_id>)"]
    F -->|"SSE: /api/jobs/<id>/events\nPoll: /api/jobs/<id>/incremental_status"| F
    F -->|"On COMPLETED"| G["Result (GET /result/<job_id>)"]
    G -->|"Stream: /stream/<job_id>\nOriginal: /stream_original/<job_id>"| G
    G -->|"Download: /download/<job_id>\nSegments: /api/jobs/<id>/segments/<part>/download"| H["MP4 File Delivery"]
    D --> I["History (GET /history)"]
    I -->|"DELETE /api/jobs/<id>"| I
    D --> J["Dictionary (GET /dictionary)"]
    J -->|"CRUD: /api/dictionary*"| J
    D --> K["Account (GET /account or /profile)"]
```

### 2.2 Detailed Verification of Routes, Forms, APIs, and JS Handlers

1. **Homepage (`GET /` or `GET /home` → `templates/index.html`)**
   - **Connected Controls:**
     - Navbar links: `Home` (`/`), `New Dubbing` (`/upload`), `Dictionary` (`/dictionary`), `Dashboard` (`/dashboard` — shown when authenticated), `History` (`/history`), `About` (`/about`), Theme Toggle (`#theme-toggle`), `Account` (`/account`), `Logout` (`/logout`), `Login` (`/login`), `Register` (`/register`), `Start Dubbing` (`/upload`).
     - Hero CTAs: `Launch SyncStudio` (`/upload`), `Explore Platform` (`/about`).
     - Bottom CTA: `Start Dubbing` (`/upload`).
   - **JavaScript:**
     - `#welcomeSplash` auto-dismisses after 1.8s (stored in `sessionStorage.getItem('dubsync_welcomed')`) or when `#skipWelcomeBtn` is clicked (`static/js/main.js`).
     - `#heroParticlesCanvas` renders interactive floating particles on the hero section (`static/js/main.js`).

2. **Registration & Login (`GET/POST /register`, `GET/POST /login`, `GET /logout`)**
   - **Register Form (`templates/auth/register.html`):** Submits standard HTML `POST /register` with `username` (min 3 chars), `email` (validated via `validate_email`), `password` (min 6 chars), `confirm_password`. Redirects to `/login` with flash message `"Account created successfully! You can now log in."`
   - **Login Form (`templates/auth/login.html`):** Submits standard HTML `POST /login` with `email` (accepts email OR username), `password`, `remember` checkbox. Redirects to `next` query param or `/dashboard`.
   - **Logout (`GET /logout`):** Requires login; clears session and redirects to `/`.

3. **Dashboard (`GET /dashboard` → `templates/dashboard.html`)**
   - **Authentication:** Protected by `@login_required` (redirects unauthenticated users to `/login?next=%2Fdashboard`).
   - **Backend Data Passed:** `jobs` (user's `DubbingJob` records ordered by `created_at desc`), `total_jobs`, `completed_jobs`, `in_progress_jobs`, `failed_jobs`, `hardware` (from `device_manager.get_gpu_utilization_if_available()`), `quality` (from `reports/production_readiness.json`), `video_specs`, `voice_mappings`.
   - **Connected Controls:** `Start New Dubbing` (`/upload`), `View Full History` (`/history`), job row links (`/result/<job_id>` if completed, else `/processing/<job_id>`), `Result` button, `Download` button (`/download/<job_id>`), `Track` button (`/processing/<job_id>`).

4. **Video Upload & Dubbing Configuration (`GET/POST /upload`, `GET/POST /new` → `templates/upload.html`)**
   - **Authentication:** Publicly accessible; associates job with `current_user.id` if logged in.
   - **Backend Data Passed:** `profiles` (`QualityProfileManager.list_profiles()`), `default_profile`.
   - **Form & Inline JS (`#dubbingForm`):**
     - Hidden input: `input_mode` (`file` or `url`), toggled by Bootstrap pills `#upload-tab-btn` and `#url-tab-btn`.
     - File input: `#videoFileInput` (`name="video"`), supports drag-and-drop onto `#dropZone`, validates extension (`mp4`, `webm`, `mov`, `mkv`, `avi`) and size (`<= 50MB`), displays `#dropZoneSelected` with `#selectedFileName`, `#selectedFileSize`, and `clearSelectedFile()`.
     - URL input: `#videoUrlInput` (`name="video_url"`) + `#checkUrlBtn` which sends `POST /api/video/check-url` with JSON `{"url": url}` and populates `#urlPreviewCard` (`#urlVideoTitle`, `#urlProviderBadge`, `#urlDurationDisplay`, `#urlResolutionDisplay`).
     - Configuration inputs:
       - `target_language` (`#targetLanguage`): `hi` (Hindi) or `kn` (Kannada).
       - `source_accent` (`#sourceAccent`): `universal`, `indian`, `american`, `british`.
       - `quality_profile`: radio buttons `profileStandard` (`standard`), `profileFast` (`fast`), `profileHigh` (`high`).
     - Submission: Intercepted by inline JS `fetch("{{ url_for('dubbing.upload_page') }}", { method: 'POST', headers: { 'X-Requested-With': 'XMLHttpRequest' }, body: formData })`. On `201 Created`, redirects browser to `data.redirect_url` (`/processing/<job_id>`). Also supports non-AJAX fallback `POST /upload`.

5. **Real-Time Processing (`GET /processing/<job_id>` → `templates/processing.html`)**
   - **Authorization:** Protected by `verify_job_authorization(job)` (returns `403` if `job.user_id` is set and does not match `current_user.id`).
   - **Backend Data Passed:** `job` (`DubbingJob`), `logs` (`JobStepLog` list), `quality_config`.
   - **Live Progress Updates (Inline JS):**
     - Connects to Server-Sent Events (`new EventSource('/api/jobs/<job_id>/events')`).
     - Falls back automatically to `setInterval(pollJobStatus, 1500)` calling `GET /api/jobs/<job_id>/incremental_status` if SSE errors or disconnects.
     - Updates `#progressBadge`, `#progressBarFill`, `#currentStageText`, `#jobStatusLabel`, 10-stage cards (`#stage-card-QUEUED` through `#stage-card-FINALIZING`), `#wav2lipProgressBox` frame counts, `#logsTerminal`, `#speakersListContainer`, GPU telemetry labels, and `#finalAudioVerifiedBadge`.
     - Displays `#successAlertBox` (with links to `/result/<job_id>` and `/download/<job_id>`) on completion, or `#errorAlertBox` on failure.

6. **Results, Playback & Download (`GET /result/<job_id>` → `templates/result.html`)**
   - **Authorization:** Protected by `verify_job_authorization(job)` (`403` on cross-user access). Redirects to `/processing/<job_id>` if job is not yet completed or failed.
   - **Video Streaming & Downloads:**
     - Dubbed output player streams from `GET /stream/<job_id>` (`dubbing.stream_video`).
     - Collapsible original video player streams from `GET /stream_original/<job_id>` (`dubbing.stream_original_video`).
     - Full video download button links to `GET /download/<job_id>` (`dubbing.download_output`).
     - Multi-part segment download buttons (when `job.get_segments()|length > 1`) link to `GET /api/jobs/<job_id>/segments/<part>/download`.

7. **History (`GET /history` → `templates/history.html`)**
   - **Authentication:** Protected by `@login_required`.
   - **Interactive Controls (Inline JS):**
     - Status filter buttons (`.filter-btn` with `data-filter="all|completed|processing|failed"`).
     - Filename search box (`#historySearchInput`) filtering `.job-row` rows by `data-filename` and toggling `#noResultsNotice`.
     - Delete button (`deleteJob(jobId, filename)`) calling `DELETE /api/jobs/<job_id>` and reloading on success.

8. **Custom Dictionary (`GET /dictionary` → `templates/dictionary.html`)**
   - **Interactive Controls (Inline JS):**
     - Calls `GET /api/dictionary?q=...&target_language=...` on load, search input (`#searchTermsInput`), and language filter buttons (`.filter-lang-btn`).
     - Form `#dictionaryForm` creates (`POST /api/dictionary`) or updates (`PUT /api/dictionary/<id>`) entries.
     - Row switches toggle `enabled` (`PUT /api/dictionary/<id>`), Edit buttons populate the form, Delete buttons call `DELETE /api/dictionary/<id>`.
     - CSV Import modal (`#importCsvModal`) posts file or raw text to `POST /api/dictionary/import`; Export button downloads from `GET /api/dictionary/export`.

---

## 3. Professional Design Quality Evaluation & Problems Identified

### 3.1 Verified Visual, UX, and Architecture Problems

#### Problem 1: Extensive Exposure of Internal Technical Implementation Details (Violates Prompt 0 Rules)
Prompt 0 requires customer-facing content to avoid programming language names, framework names, database names, AI model names, internal libraries, developer debugging info, technical logs, and raw internal constants. Currently, customer-facing templates expose:
- **AI Model & Library Names:** `Faster-Whisper ASR`, `Meta NLLB-200`, `WebRTC VAD`, `Librosa`, `gTTS`, `PyTorch`, `Wav2Lip GAN`, `pyannote`, `FFmpeg`, `MoviePy`, `Flask 3 Monolith` across `base.html` (footer), `index.html`, `about.html`, `articles.html`, `dashboard.html`, `upload.html`, `processing.html`, `result.html`, and `dictionary.html`.
- **Hardware & Developer Debugging Telemetry:** `dashboard.html` and `processing.html` prominently display GPU device names (`NVIDIA RTX 3050`), `CUDA: ACTIVE / STANDBY`, tensor precision (`FP16/FP32 Tensors`), `Allocated VRAM`, `Reserved VRAM`, `Peak VRAM`, and a raw monospace `Live Execution Trace` terminal (`#logsTerminal`).
- **Internal Constants & Unpolished Status Strings:** `FINAL_AUDIO_VERIFIED`, `EXTRACTING_AUDIO`, `PBKDF2-SHA256`, `BLEU 0.51 (HI) / 0.18 (KN)`, `WER 1.30%`, `DER 8.93%`, and `"Held-Out Benchmark Verified (98% overall accuracy has NOT been demonstrated)"` on the user's primary dashboard (`dashboard.html`) and `result.html`.

> **CRITICAL TEST COMPATIBILITY FINDING:**  
> Inspection of `tests/test_ui_pages.py` and `tests/test_routes.py` verified that existing automated tests assert the presence of specific strings in rendered HTML:
> - `tests/test_ui_pages.py`:
>   - `test_landing_page_render` asserts `"DubSync"`, `"New Dubbing"`, `"Autonomous"`, `"Video Dubbing"`, `"Lip Synchronization"`, `"Hindi"`, `"Kannada"`, `"Faster-Whisper ASR"`, `"NLLB-200"`, `"Wav2Lip"`, `"Launch SyncStudio"`, `"DubSync AI"`.
>   - `test_new_dubbing_page_loads` asserts `"New Dubbing"`, `"Supported Source Language: English Only"`, `"American English"`, `"British English"`, `"Indian English"`, `"Hindi"`, `"Kannada"`, `"START DUBBING"`, `"50MB"`.
>   - `test_processing_page_stages_and_details` asserts `"EXTRACTING_AUDIO"`, `"TRANSCRIBING"`, `"DETECTING_PAUSES"`, `"GENERATING_SPEECH"`, `"ALIGNING_AUDIO"`, `"LIP_SYNC"`, `"FINALIZING"`, `"Processing Failed:"`.
>   - `test_result_page_completed_job` asserts `"Dubbed & Lip-Synchronized Output"`, `"Download Dubbed Video"`, `"/download/job-done-200"`.
> - `tests/test_routes.py`:
>   - `test_home_page_loads` asserts `"Lip-Sync"`, `"DubSync AI"`.
>   - `test_about_page_loads` asserts `"Technology Stack"`.
>   - `test_upload_studio_page_loads` asserts `"SyncStudio"`.
>   - `test_history_page_loads` asserts `"Dubbing History"`.
>
> **How We Will Handle This Safely:** In customer-facing visible UI, we will use clean commercial product language while preserving required DOM IDs (`id="stage-card-EXTRACTING_AUDIO"`, JS stage maps, or non-intrusive metadata/test hooks where required by existing unit tests) unless updating tests is explicitly authorized in later stages.

#### Problem 2: Brand Color System Does Not Match Target Visual Identity
- **Current Dark Theme (`static/css/style.css`):** Uses `#2C3333` (flat dark grey) with `#77dd77` (pastel neon green), `#aec6cf` (pastel blue), and dozens of hardcoded `#6366f1` (indigo), `#06b6d4` (cyan), and `#22c55e` (emerald) values scattered across CSS and inline HTML styles.
- **Current Light Theme (`body.light-theme`):** Uses `#9bb6ad` and `#c4e0db` (murky desaturated slate-green) as the page background with `#15803d` green accents.
- **Required Brand Identity:**
  - **Dark Theme:** Ocean Teal background & surface family, Burnt Terracotta warm accent, Soft Off-White text, Muted Teal borders, and sparing, elegant gradients.
  - **Light Theme:** Champagne Ivory main background, Burnt Amber primary accent, Dark Charcoal text, Soft Warm-White cards, and Subtle Champagne borders.

#### Problem 3: Broken Light Theme Contrast & Hardcoded Bootstrap Dark Utilities
- Across `dashboard.html`, `upload.html`, `processing.html`, `result.html`, `history.html`, `dictionary.html`, and `account.html`, elements use hardcoded Bootstrap dark classes (`bg-dark`, `bg-black`, `table-dark`, `text-white`, `text-white-50`, `border-secondary`, `btn-close-white`, `btn-outline-light`) and inline dark styles (`style="background: rgba(0,0,0,0.5);"`).
- When switching to Light Theme:
  - Tables (`table-dark`), form inputs (`bg-dark text-white`), cards (`bg-dark`), and modals remain pitch-black boxes inside a light page, or white text (`text-white-50`, `btn-outline-light`) becomes illegible against light surfaces.
  - `dictionary.html` references `.form-control-custom` and `.custom-table`, which are **not defined anywhere in `static/css/style.css`**, causing inputs in `dictionary.html` to render as default unstyled bright-white Bootstrap inputs even in Dark Theme!

#### Problem 4: Intrusive Full-Screen Welcome Splash Overlay (`#welcomeSplash`)
- `base.html` lines 56–78 render a fixed `100vw x 100vh` `#welcomeSplash` ("Initializing Neural Studio...") over the entire site on first load per session.
- If JavaScript is delayed or fails, or during initial page load, it blocks interaction with the website. Commercial platforms (Amazon, Flipkart, Hotstar) never block the landing page behind a fake loading bar.

#### Problem 5: Mobile Navigation & Responsive Layout Defects
- **Hidden Auth Buttons on Mobile (`base.html` lines 132–138):**
  - `Login` has class `d-none d-sm-inline` (hidden below `576px`).
  - `Register` has class `d-none d-md-inline` (hidden below `768px`).
  - `Account ({{ current_user.username }})` has class `d-none d-sm-inline` (hidden below `576px`).
  - Neither `Login`, `Register`, nor `Account` is included inside the collapsible `#navbarNav` menu! On iPhones and Android phones (`<576px`), users **cannot log in, register, or access their account settings** from the navigation bar.
- **Cramped 10-Stage Grid on Mobile (`processing.html` line 181):**
  - Each stage column has `style="flex: 0 0 20%; max-width: 20%;"`, overriding Bootstrap's `.col-6.col-md-4` classes and forcing 5 tiny columns per row (`~64px` wide on a 360px phone), causing text truncation and overlap.
- **Upload Zone Excessive Vertical Padding (`style.css` line 862):**
  - `.upload-zone` has `padding: 100px 40px;` on desktop, pushing the language/quality configuration controls below the fold.
- **Data Tables on Small Screens (`dashboard.html`, `history.html`, `dictionary.html`):**
  - Rely solely on horizontal scrolling `.table-responsive` with dark tables rather than responsive mobile card/row adaptations and touch-friendly action buttons (`min-height: 44px`).

#### Problem 6: Inconsistent Header, Footer, Card, Button, and Form Styling
- **Header:** Brand text reads `DubSync-AI` (with hyphen) in the navbar (`base.html` line 94) and `DubSync AI` (without hyphen) in the footer and titles.
- **Navbar Link Clutter & Auth State:** `History` is shown in the top navbar even to logged-out visitors (clicking it redirects to `/login` with a flash message), whereas `Dashboard` is conditionally shown only when logged in.
- **Buttons:** Three competing primary button classes exist (`.btn-primary-custom`, `.btn-start-dubbing`, and standard Bootstrap `.btn-info` / `.btn-success` / `.btn-outline-info`), with inconsistent border-radius (`20px`, `30px`, `rounded-pill`, `rounded-3`), hover shadows using hardcoded indigo/cyan (`rgba(99, 102, 241, 0.3)`), and inconsistent text contrast.
- **Cards:** `.glass-card:hover` (`style.css` line 517) translates cards up by `-8px` with an indigo border (`rgba(99, 102, 241, 0.3)`), which feels jittery when hovering over form containers, tables, or processing dashboards that also use `.glass-card`.

#### Problem 7: Dead Code in `static/js/main.js` vs. Inline Page Scripts
- `static/js/main.js` lines 70–399 contain 330 lines of JS targeting `#dubbingWorkspace`, `#uploadCard`, `#pipelineSection`, `#syncStudioSection` — IDs that **do not exist** in `upload.html`, `processing.html`, `result.html`, or even `studio.html`.
- Meanwhile, the actual working logic for `upload.html`, `processing.html`, `history.html`, and `dictionary.html` is embedded in `<script>` tags inside those individual templates.

---

### 3.2 Verification Summary: Verified Problems vs. Items Not Runtime-Tested in Browser

- **Verified by Direct Code Inspection & Automated Test Suite (`unittest`):**
  - All 27 templates, CSS rules, JS handlers, Flask routes, database models, and unit tests in `tests/test_ui_pages.py` and `tests/test_routes.py` were directly inspected and verified.
  - All 31 unit tests across `tests/test_ui_pages.py` (23 tests) and `tests/test_routes.py` (8 tests) were executed and **passed (`OK` in 12.15s)**.
- **Items Not Runtime-Tested in Live GPU/Browser Pipeline During This Read-Only Audit:**
  - Live end-to-end video dubbing inference (Faster-Whisper + NLLB + IndicTTS + Wav2Lip) and live YouTube/Instagram `yt-dlp` network extraction were not triggered during this audit stage to respect the strict read-only audit constraints.

---

## 4. Theme & Visual Identity Implementation Plan

### 4.1 Color Tokens (`static/css/style.css`)

We will replace the mismatched grey/pastel-green/indigo/slate-green palette with a cohesive, semantic CSS custom property system supporting both themes cleanly:

#### Dark Theme (Default — `:root`)
- **Main Background (`--bg-primary`):** Deep Ocean Teal (`#071A1E`)
- **Elevated Surface / Section Background (`--bg-secondary`):** Rich Ocean Teal (`#0C262C`)
- **Card / Surface Family (`--surface-card`):** Translucent Ocean Teal (`rgba(16, 46, 54, 0.82)`) with subtle elevation hover (`rgba(21, 58, 68, 0.92)`)
- **Input / Control Surface (`--surface-input`):** Deep Recessed Teal (`#091F24`)
- **Primary Warm Accent (`--accent-primary`):** Burnt Terracotta (`#D96B43`)
- **Primary Warm Accent Hover (`--accent-primary-hover`):** Rich Terracotta (`#E57C56`)
- **Secondary Accent (`--accent-secondary`):** Warm Seafoam / Teal Highlight (`#2A9D8F`)
- **Primary Text (`--text-primary`):** Soft Off-White (`#F4F6F6`)
- **Secondary / Muted Text (`--text-secondary`):** Muted Mist Grey-Teal (`#A3B8BC`)
- **Borders (`--border-subtle` / `--border-strong`):** Muted Teal Borders (`rgba(122, 178, 188, 0.16)` / `rgba(122, 178, 188, 0.32)`)
- **Status Colors:** Success (`#2EAE7D`), Warning (`#E6A23C`), Danger (`#E05A47`), Info (`#38A3B8`)
- **Gradients:** Used sparingly for primary CTAs (`linear-gradient(135deg, #D96B43 0%, #C05630 100%)`) and subtle hero ambient radial lighting.

#### Light Theme (`body.light-theme`)
- **Main Background (`--bg-primary`):** Champagne Ivory (`#FAF6F0`)
- **Elevated Surface / Section Background (`--bg-secondary`):** Warm Alabaster (`#F3ECE1`)
- **Card / Surface Family (`--surface-card`):** Soft Warm-White (`#FFFFFF`) with hover (`#FFFCF8`) and refined warm elevation shadow (`0 8px 24px rgba(34, 30, 26, 0.06)`)
- **Input / Control Surface (`--surface-input`):** Warm Ivory-White (`#FCF9F5`)
- **Primary Accent (`--accent-primary`):** Burnt Amber (`#C86428`)
- **Primary Accent Hover (`--accent-primary-hover`):** Deep Burnt Amber (`#B0521B`)
- **Secondary Accent (`--accent-secondary`):** Deep Ocean Teal (`#165B68`)
- **Primary Text (`--text-primary`):** Dark Charcoal (`#1E2224`)
- **Secondary / Muted Text (`--text-secondary`):** Warm Slate-Charcoal (`#5C6468`)
- **Borders (`--border-subtle` / `--border-strong`):** Subtle Champagne Borders (`#E6DEC8` / `#D4C8AE`)

### 4.2 Eliminating Hardcoded Dark Classes in Templates
- Replace hardcoded `bg-dark`, `bg-black`, `table-dark`, `text-white`, `text-white-50`, `border-secondary`, and `btn-outline-light` across templates with theme-aware semantic utility classes (`.surface-card`, `.surface-inset`, `.table-dubsync`, `.form-control-dubsync`, `.text-primary-custom`, `.text-muted-custom`, `.border-subtle`, `.btn-primary-custom`, `.btn-secondary-custom`) so every component adapts automatically between Dark and Light themes without flash or illegible text.

---

## 5. Page-by-Page Redesign Plan

### 5.1 Shared Layout (`templates/base.html`)
1. **Existing Design Condition:** Includes a full-screen `#welcomeSplash` overlay, 3 blurred `.glow-circle` divs, a sticky navbar with hidden mobile auth links, flash alert container, and a 4-column footer exposing internal model names (`Faster-Whisper`, `NLLB-200`, `WebRTC VAD & gTTS`, `Wav2Lip`, `PyTorch`).
2. **Problems Identified:**
   - `#welcomeSplash` blocks initial access.
   - `Login`, `Register`, and `Account` links disappear on `<576px` screens and are missing from `#navbarNav`.
   - Footer exposes internal model/library names.
   - Brand name hyphenation (`DubSync-AI` vs `DubSync AI`) is inconsistent.
3. **Proposed Professional Design:**
   - Remove the blocking `#welcomeSplash` overlay (or make it non-blocking/instant) so customers land directly on the product.
   - Redesign the sticky header with a clean, commercial layout: Brand logo + `DubSync AI` wordmark, clear navigation links (`Home`, `New Dubbing`, `Dictionary`, `About`, plus `Dashboard` and `History` when authenticated), a dedicated mobile drawer/collapse menu containing all navigation AND auth actions (`Sign In`, `Create Account`, `Account`, `Sign Out`), a refined theme toggle button (with clear sun/moon state and `aria-label`), and a prominent Burnt Terracotta / Burnt Amber `Start Dubbing` CTA.
   - Redesign the footer into a clean 4-column commercial layout: Brand summary, Product navigation (`New Dubbing`, `Custom Dictionary`, `Video History`, `About`), Capabilities (`AI-Powered Video Dubbing`, `Natural Hindi & Kannada Voices`, `Intelligent Speech Timing`, `Synchronized Video Output`), and Platform Status (`Service Status: Operational`, `Supported Input: English`, `Supported Output: Hindi & Kannada`).
4. **Existing Functionality to Preserve:**
   - All `url_for(...)` routes (`main.index`, `dubbing.upload_page`, `dubbing.dictionary_page`, `auth.dashboard`, `dubbing.history_page`, `main.about`, `auth.account`, `auth.logout`, `auth.login`, `auth.register`).
   - Flask flash messages rendering (`get_flashed_messages(with_categories=true)`).
   - Theme persistence in `localStorage` (`dubsync-theme` key and `body.light-theme` class).
5. **Required Responsive Behavior:**
   - Desktop (`>=992px`): Horizontal nav links centered, right-aligned theme toggle, user account pill, and primary CTA.
   - Tablet & Mobile (`<992px`): Hamburger button opens a well-spaced collapsible mobile menu containing all navigation links, user profile/login/register actions, and full-width `Start Dubbing` button.
6. **Components to Reuse:** `.navbar-custom`, `.theme-toggle-btn`, `.btn-primary-custom`, `.btn-secondary-custom`, `.footer-custom`, `.alert-dubsync`.
7. **Testing Requirements:** Verify navbar links, mobile collapse menu visibility on 360px/375px/768px viewports, theme toggle persistence across reloads, and flash message dismissal.

---

### 5.2 Homepage (`templates/index.html`)
1. **Existing Design Condition:** Full-viewport video hero (`hero-bg.mp4` + particle canvas + SVG face mesh), 6 feature cards, 3-step workflow, supported language matrix, and bottom CTA box.
2. **Problems Identified:**
   - Exposes internal library/model names (`Faster-Whisper`, `NLLB-200`, `WebRTC VAD`, `16kHz mono WAV`, `Wav2Lip`, `FFmpeg`) in customer-facing hero badges, feature descriptions, and workflow steps.
   - SVG face mesh uses hardcoded neon green/cyan/indigo strokes (`#22c55e`, `#06b6d4`, `#6366f1`) that clash with the Ocean Teal & Burnt Terracotta brand palette.
   - Interactive cards jump `-8px` on hover with indigo borders.
3. **Proposed Professional Design:**
   - **Hero Section:** Ocean Teal (dark) / Champagne Ivory (light) hero with refined ambient video overlay, compelling commercial headline, clear product value proposition, primary (`Start Dubbing` / `Launch SyncStudio`) and secondary (`Explore Platform`) CTAs, trust badges (`Natural Hindi & Kannada Voices`, `Speaker-Aware Voice Selection`, `Intelligent Speech Timing`, `Synchronized Video Output`), and a restyled audiovisual preview showcase card matching the Ocean Teal + Burnt Terracotta / Burnt Amber palette.
   - **Feature Grid (6 Cards):** Customer-focused capability cards (`Universal English Speech Recognition`, `Context-Aware Hindi & Kannada Translation`, `Intelligent Speech Timing & Pause Alignment`, `Natural Multi-Speaker Voices`, `Realistic Lip Synchronization`, `Download-Ready HD Video Delivery`).
   - **3-Step Workflow:** Clear step cards (`1. Upload or Link Video`, `2. Configure Language & Quality`, `3. Preview & Download Synchronized Video`).
   - **Language & Capability Matrix + Bottom CTA:** Clean, high-contrast summary card and action banner.
4. **Existing Functionality to Preserve:**
   - All CTA links to `dubbing.upload_page` and `main.about`.
   - `hero-bg.mp4` video background with poster fallback.
   - Strings asserted by `tests/test_ui_pages.py` and `tests/test_routes.py`.
5. **Required Responsive Behavior:**
   - Desktop: 2-column hero (copy left, visual showcase right), 3-column feature grid, 3-column workflow.
   - Tablet (`768px–991px`): Stacked hero, 2-column feature grid.
   - Mobile (`<768px`): Single-column stacked layout, full-width touch-friendly CTA buttons (`min-height: 48px`), compact hero spacing so primary actions appear above the fold.
6. **Components to Reuse:** `.hero-section`, `.surface-card`, `.feature-icon-wrapper`, `.btn-primary-custom`, `.btn-secondary-custom`, `.badge-accent`.
7. **Testing Requirements:** Run `test_landing_page_render` and `test_home_page_loads`; verify light/dark contrast and mobile layout.

---

### 5.3 Public About & Knowledge Hub Pages (`templates/about.html`, `templates/articles.html`)
1. **Existing Design Condition:** `about.html` displays a 2-column intro, 4 stat cards, and 8 technology stack cards; `articles.html` displays 3 research summary cards.
2. **Problems Identified:**
   - `about.html` and `articles.html` use developer-centric descriptions (`Flask 3 Monolith`, `FFmpeg & MoviePy`, `gTTS Voice`, `SVO/SOV`).
   - Inline font sizes (`font-size: 10px;`, `font-size: 11px;`) are too small for comfortable reading on mobile devices.
3. **Proposed Professional Design:**
   - Present DubSync AI as a commercial-grade video localization platform for educators, creators, and enterprises, highlighting quality assurance, multi-speaker voice consistency, intelligent pause timing, lip synchronization, and secure workspace isolation in clear customer language.
   - Upgrade typography scale (`>= 13px` minimum metadata text, `16px` body copy) and restyle stat and capability cards with Ocean Teal / Champagne Ivory surfaces.
4. **Existing Functionality to Preserve:**
   - Routes `/about` and `/articles`, CTA links to `/upload` and `/history`, and `test_about_page_loads` compatibility (`"Technology Stack"` heading preserved cleanly).
5. **Required Responsive Behavior:** 2-column split on desktop, 2x2 stat grid on tablet/mobile, single-column article cards on mobile.
6. **Components to Reuse:** `.surface-card`, `.stat-card`, `.tech-card`, `.btn-primary-custom`.
7. **Testing Requirements:** Verify `GET /about` and `GET /articles` return `200 OK` and pass `test_about_page_loads`.

---

### 5.4 Authentication Pages (`templates/auth/login.html`, `templates/auth/register.html`)
1. **Existing Design Condition:** Centered `.login-card.glass-card` forms with inline `<style>` blocks defining `.login-input`.
2. **Problems Identified:**
   - Inline `<style>` duplicates CSS across both files and uses transparent backgrounds with `text-white-50` labels that lose contrast in Light Theme.
   - No password visibility toggle (show/hide password icon) for user convenience.
3. **Proposed Professional Design:**
   - Consolidate auth card and input group styles into `static/css/style.css`.
   - Design a polished, trustworthy commercial sign-in / registration card with clear labels, high-contrast inputs in both Dark and Light themes, optional password visibility toggle button, clear validation hints, and prominent Burnt Terracotta / Burnt Amber submit buttons.
4. **Existing Functionality to Preserve:**
   - Exact form `method="POST"` and `action` (`url_for('auth.login')`, `url_for('auth.register')`).
   - Exact field `name` attributes:
     - Login: `email`, `password`, `remember`.
     - Register: `username`, `email`, `password`, `confirm_password`.
   - Headings and labels asserted by `test_login_page_get` (`"Welcome Back"`, `"Email or Username"`, `"Password"`, `"Sign In"`) and `test_register_page_get` (`"Create Your Account"`, `"Username"`, `"Email Address"`, `"Password"`, `"Confirm Password"`, `"Already registered?"`).
5. **Required Responsive Behavior:** Full-bleed padded card on mobile (`16px` horizontal margin, `24px` internal padding, `16px` input font-size to prevent iOS Safari auto-zoom on focus).
6. **Components to Reuse:** `.auth-card`, `.form-control-dubsync`, `.btn-primary-custom`.
7. **Testing Requirements:** Run `test_register_page_get`, `test_register_page_post_success`, `test_register_page_password_mismatch`, `test_login_page_get`, `test_login_page_post_success`, `test_login_page_invalid_credentials`.

---

### 5.5 User Dashboard (`templates/dashboard.html`)
1. **Existing Design Condition:** Authenticated workspace containing a welcome banner, a "Hardware & CUDA Engine" card (VRAM/tensors), a "Verified Quality Metrics" card (`WER`, `DER`, `BLEU`, `"98% overall accuracy has NOT been demonstrated"`), 25-minute segmentation rules, a hardcoded speaker voice table (`hi_female_01`), 4 job stat cards, and a `.table-dark` Recent Dubbing Jobs table.
2. **Problems Identified:**
   - Exposes raw developer/hardware diagnostics (`NVIDIA RTX 3050`, `Allocated VRAM`, `Reserved VRAM`, `Peak VRAM`, `WER`, `DER`, `BLEU`, `dubbed_part_01.mp4`, `hi_female_01`) directly on the customer dashboard.
   - Uses hardcoded `bg-dark`, `border-secondary`, and `table-dark`, which break in Light Theme.
   - Stat summary cards (`Total Videos`, `Processing`, `Completed`, `Failed`) are pushed far down the page below 4 technical telemetry cards!
3. **Proposed Professional Design:**
   - **Reorder for Customer Priority:**
     1. **Welcome Header & Quick Actions** (`Start New Dubbing`, `Custom Dictionary`, `View Full History`).
     2. **4 Primary KPI Summary Cards** (`Total Videos`, `Processing`, `Completed`, `Failed`) immediately visible at the top of the workspace.
     3. **Recent Dubbing Jobs Table / Mobile Cards** with clear status badges (`Completed`, `In Progress`, `Failed`), language tags (`Hindi`, `Kannada`), duration, timestamp, and one-click `Preview Result`, `Download`, or `Track Progress` buttons.
     4. **Platform Capabilities & Processing Specifications** (clean customer-friendly summary of 25-minute long-video support, multi-speaker voice consistency for Pooja/Kabir/Amit & Sapna/Kiran/Praveen, and studio quality assurance — replacing raw VRAM/WER/BLEU jargon).
4. **Existing Functionality to Preserve:**
   - All Jinja variables passed from `auth.dashboard`: `current_user.username`, `jobs`, `total_jobs`, `completed_jobs`, `in_progress_jobs`, `failed_jobs`, `hardware`, `quality`, `video_specs`, `voice_mappings`.
   - All job action links (`dubbing.result_page`, `dubbing.processing_page`, `dubbing.download_output`, `dubbing.upload_page`, `dubbing.history_page`).
   - All strings asserted by `test_dashboard_authenticated_metrics_and_jobs` (`"Total Videos"`, `"Processing"`, `"Completed"`, `"Failed"`, job filenames, user isolation).
5. **Required Responsive Behavior:**
   - KPI cards: 4 columns on desktop (`col-lg-3`), 2x2 grid on mobile/tablet (`col-6`).
   - Recent Jobs: Clean table on desktop/tablet; stacked mobile job cards or cleanly formatted responsive rows on `<768px` so action buttons are never cut off.
6. **Components to Reuse:** `.kpi-card`, `.surface-card`, `.table-dubsync`, `.status-badge`, `.btn-primary-custom`.
7. **Testing Requirements:** Run `test_dashboard_unauthenticated_redirect` and `test_dashboard_authenticated_metrics_and_jobs`.

---

### 5.6 New Dubbing / Upload Studio (`templates/upload.html`)
1. **Existing Design Condition:** Single-column `.col-lg-8` card with Dual Tabs (`Upload Video` / `Import from URL`), source language info alert, Target Language & Source Accent dropdowns, 3 Quality Profile radio cards (`Standard HD`, `Fast`, `High Quality`), and `START DUBBING` submit button.
2. **Problems Identified:**
   - Hardcoded `bg-dark`, `text-white`, `border-secondary`, `btn-outline-light`, and inline dark rgba backgrounds (`background: rgba(0,0,0,0.2)`) break Light Theme visibility.
   - Quality profile radio cards use `.btn-outline-light` which turns white-on-white in Light Theme and lacks a clear selected border/check indicator in both themes.
   - Exposes internal phrasing (`"Non-English audio will be safely rejected at the ASR gate"`, `"real neural Wav2Lip lip-sync"`).
3. **Proposed Professional Design:**
   - Structured, step-guided commercial studio layout:
     - **Step 1 — Choose Video Source:** Clean segmented pill tabs (`Upload Video File` vs `Import from Video Link`). Refined drag-and-drop zone with clear file format badges (`MP4`, `WebM`, `MOV`, `MKV`, `AVI`), size/duration guidance (`Up to 50MB • Up to 25 minutes`), and a polished selected-file card. In the URL tab, a clean URL input bar with `Check Video` button and a rich verified video preview card (Title, Source Platform, Duration, Resolution).
     - **Step 2 — Dubbing Language & Speaker Accent:** Side-by-side selectors for `Target Dubbing Language` (`Hindi (हिंदी)` / `Kannada (ಕನ್ನಡ)`) and `English Accent Guidance` (`Auto-Detect / Universal`, `Indian English`, `American English`, `British English`), plus a concise note that English source speech is automatically recognized.
     - **Step 3 — Output Quality Profile:** Three distinct selectable cards (`Standard HD 720p — Recommended`, `Fast Preview 360p`, `Studio High 1080p`) with explicit active border/checkmark styling in both Dark and Light themes.
     - **Primary Action:** Full-width Burnt Terracotta / Burnt Amber `START DUBBING` button with loading state.
4. **Existing Functionality to Preserve:**
   - All DOM IDs and form field names required by inline JS and backend `dubbing.upload_page`:
     - `#dubbingForm`, `#inputMode` (`name="input_mode"`), `#upload-tab-btn`, `#url-tab-btn`, `#upload-tab-pane`, `#url-tab-pane`, `#dropZone`, `#videoFileInput` (`name="video"`), `#dropZoneDefault`, `#dropZoneSelected`, `#selectedFileName`, `#selectedFileSize`, `clearSelectedFile`, `#videoUrlInput` (`name="video_url"`), `#checkUrlBtn`, `#urlPreviewCard`, `#urlVideoTitle`, `#urlProviderBadge`, `#urlDurationDisplay`, `#urlResolutionDisplay`, `#targetLanguage` (`name="target_language"`), `#sourceAccent` (`name="source_accent"`), `#profileStandard`, `#profileFast`, `#profileHigh` (`name="quality_profile"`), `#startDubbingBtn`, `#uploadErrorAlert`, `#uploadErrorText`.
   - `POST /api/video/check-url` and AJAX `POST /upload` submission with `X-Requested-With: XMLHttpRequest`.
   - Strings asserted by `test_new_dubbing_page_loads` and `test_upload_studio_page_loads`.
5. **Required Responsive Behavior:**
   - Compact drop-zone padding on mobile (`28px 16px`), stacked quality profile cards on `<768px`, and `16px` form control font size for mobile usability.
6. **Components to Reuse:** `.upload-zone`, `.profile-radio-card`, `.form-control-dubsync`, `.btn-primary-custom`.
7. **Testing Requirements:** Run `test_new_dubbing_page_loads`, `test_new_alias_route_loads`, `test_upload_validation_invalid_language`, `test_upload_validation_invalid_target_language`.

---

### 5.7 Real-Time Processing Page (`templates/processing.html`)
1. **Existing Design Condition:** 2-column layout (8-col progress + 10-stage grid + live log terminal on left; 4-col GPU telemetry + detected speakers + job telemetry + quick links on right).
2. **Problems Identified:**
   - Stage grid uses inline `style="flex: 0 0 20%; max-width: 20%;"`, breaking mobile responsiveness by forcing 5 columns on narrow phone screens.
   - Right sidebar prominently exposes GPU hardware internals (`CUDA`, `Process VRAM`, `Peak VRAM`, `FINAL_AUDIO_VERIFIED`).
   - Hardcoded dark styles (`rgba(0,0,0,0.25)`, `bg-dark`, `text-white-50`) fail in Light Theme.
3. **Proposed Professional Design:**
   - **Clean Commercial Progress Experience:**
     - Top header with video title, target language pill, quality badge, and live elapsed timer (`#elapsedTimer`).
     - Primary progress card with smooth animated progress bar (`#progressBarFill`), friendly customer-facing stage title (`#currentStageText`), multi-part progress breakdown for long videos (`#segmentProgressContainer`), and active lip-sync frame progress notice (`#wav2lipProgressBox`).
     - **Responsive 10-Stage Workflow Grid (`#stagesGrid`):** Remove the broken inline `20%` width override and use a CSS Grid (`grid-template-columns: repeat(5, 1fr)` on desktop, `repeat(3, 1fr)` on tablet, `repeat(2, 1fr)` on mobile) with theme-aware stage cards (`Pending`, `Active`, `Done`, `Failed`).
     - **Collapsible Activity Log:** Keep `#logsTerminal` clean and collapsible or neatly styled so users see clear progress updates without feeling like they are reading a raw server debugger.
     - **Right Sidebar:** Focus on **Detected Speakers & Voice Assignment** (`#speakersListContainer`) and **Video Summary** (Input source, filename, source/target language, accent, quality profile, file size, submission time, and verification status). Keep any DOM IDs updated by JS (`#gpuDeviceLabel`, `#gpuNameLabel`, `#gpuUtilLabel`, `#vramStatusLabel`, `#gpuStateLabel`, `#finalAudioVerifiedBadge`) intact inside a collapsed/secondary system details section so JS never throws a `null` reference error!
4. **Existing Functionality to Preserve:**
   - Every single DOM ID referenced by the `processing.html` SSE & polling script (`#elapsedTimer`, `#stageSpinner`, `#stageIconSuccess`, `#stageIconFailed`, `#currentStageText`, `#progressBadge`, `#progressBarFill`, `#segmentProgressContainer`, `#segmentCountBadge`, `#segPartCol-1..3`, `#segPartStatus-1..3`, `#segPartProgress-1..3`, `#wav2lipProgressBox`, `#wav2lipFramesCountBadge`, `#jobStatusLabel`, `#errorAlertBox`, `#errorMessageText`, `#successAlertBox`, `#stage-card-<CODE>`, `#stage-icon-<CODE>`, `#logsTerminal`, `#noLogsNotice`, `#gpuDeviceLabel`, `#gpuNameLabel`, `#cudaAvailLabel`, `#gpuUtilLabel`, `#vramStatusLabel`, `#gpuStateLabel`, `#speakerCountBadge`, `#speakersListContainer`, `#finalAudioVerifiedBadge`).
   - SSE stream `/api/jobs/<job_id>/events` and fallback polling `/api/jobs/<job_id>/incremental_status`.
   - Strings asserted by `test_processing_page_stages_and_details` and `test_processing_page_failed_safe_error`.
5. **Required Responsive Behavior:**
   - 2-column stage grid on mobile (`<576px`), 3-column on tablet (`576px–991px`), 5-column on desktop (`>=992px`).
   - Sidebar stacks cleanly below the main progress card on `<992px`.
6. **Components to Reuse:** `.stage-grid`, `.stage-card`, `.surface-card`, `.progress-dubsync`, `.status-badge`.
7. **Testing Requirements:** Run `test_processing_page_stages_and_details`, `test_processing_page_failed_safe_error`, and `test_cross_user_processing_access_forbidden`.

---

### 5.8 Dubbing Result & Playback Page (`templates/result.html`)
1. **Existing Design Condition:** Header with Download & Dub Another buttons; 8-col left area with dubbed video player and collapsible original video player; 4-col right area with Processing Summary and Download Deliverables card (including multi-part segment downloads).
2. **Problems Identified:**
   - Exposes internal status strings (`Status: FINAL_AUDIO_VERIFIED & MP4 Validated`, `Academic Mouth-Only Wav2Lip`, `Commercial Canvas (Non-Neural)`).
   - Video player uses `logo.png` as `poster`, which stretches/centers the square logo awkwardly inside a 16:9 video frame before playback starts.
3. **Proposed Professional Design:**
   - **Theater-Quality Video Preview Card:** Clean 16:9 video player container (`#dubbedVideoPlayer`) without a distorted square logo poster, paired with a synchronized/collapsible **Original English Video** comparison player and clear audio/video quality badges (`Hindi (हिंदी)` / `Kannada (ಕನ್ನಡ)`, `HD Synchronized Output`).
   - **Delivery & Summary Sidebar:** Clear customer-facing summary (Source Language, Target Language, Duration, Quality Profile, Synchronization Mode, Speech Segments, Audio & Video Verification: `Verified`), and a prominent **Download Deliverables** card supporting both single MP4 download and multi-part segment downloads.
4. **Existing Functionality to Preserve:**
   - Video streaming endpoints `url_for('dubbing.stream_video', job_id=job.id)` and `url_for('dubbing.stream_original_video', job_id=job.id)`.
   - Download endpoints `url_for('dubbing.download_output', job_id=job.id)` and `/api/jobs/{{ job.id }}/segments/{{ seg.part }}/download`.
   - Completed, Failed, and In-Progress conditional states.
   - Strings asserted by `test_result_page_completed_job` (`"Dubbed & Lip-Synchronized Output"`, `"Download Dubbed Video"`, `"/download/..."`).
5. **Required Responsive Behavior:**
   - On mobile (`<768px`), primary `Download Dubbed Video` CTA is full-width and easily reachable right below the video player as well as in the header.
6. **Components to Reuse:** `.video-stage-card`, `.surface-card`, `.btn-primary-custom`, `.btn-secondary-custom`.
7. **Testing Requirements:** Run `test_result_page_completed_job`, `test_download_authorization_and_validation`, and `test_cross_user_result_access_forbidden`.

---

### 5.9 Video Dubbing History Page (`templates/history.html`)
1. **Existing Design Condition:** Header, filter/search toolbar (`.filter-btn` group + `#historySearchInput`), and `.table-dark` `#historyTable` with Result/Monitor/Details, Download, and Delete actions.
2. **Problems Identified:**
   - `.table-dark` and `bg-dark` search input do not adapt to Light Theme.
   - Filter button group (`.btn-outline-info`) uses Bootstrap cyan instead of brand colors and wraps awkwardly on `<400px` screens.
3. **Proposed Professional Design:**
   - Restyle the filter bar with brand pill buttons (`All`, `Completed`, `In Progress`, `Failed`) and a theme-aware search bar.
   - Restyle `#historyTable` with `.table-dubsync` so it looks crisp in both Ocean Teal Dark and Champagne Ivory Light themes, with clear status badges, language pills, and action buttons.
   - Enhance mobile responsiveness with clean horizontal scroll or responsive row layout on small screens.
4. **Existing Functionality to Preserve:**
   - `.filter-btn` (`data-filter`), `#historySearchInput`, `.job-row` (`data-status`, `data-filename`), `#noResultsNotice`, and `window.deleteJob(jobId, filename)` calling `DELETE /api/jobs/<id>`.
   - Strings asserted by `test_history_page_user_isolation` and `test_history_page_loads` (`"Dubbing History"`).
5. **Required Responsive Behavior:** Scrollable filter pills on small mobile screens, full-width search input on `<768px`, touch-friendly action buttons.
6. **Components to Reuse:** `.filter-pill-group`, `.table-dubsync`, `.status-badge`, `.empty-state-card`.
7. **Testing Requirements:** Run `test_history_page_user_isolation` and `test_history_page_loads`.

---

### 5.10 Custom Dictionary Page (`templates/dictionary.html`)
1. **Existing Design Condition:** 4-col sticky "Add Dictionary Term" form on left, 8-col searchable/filterable terms table on right, plus CSV Import modal (`#importCsvModal`) and CSV Export link.
2. **Problems Identified:**
   - Uses undefined CSS classes `.form-control-custom` and `.custom-table`, causing inputs to render as unstyled white boxes in Dark Theme!
   - Uses `.table-dark` on the terms table, breaking Light Theme.
   - Exposes `"before NLLB translation"` in helper text.
3. **Proposed Professional Design:**
   - Define `.form-control-custom` / `.form-control-dubsync` and `.custom-table` / `.table-dubsync` in `static/css/style.css` so the form, table, and CSV modal look cohesive in both Dark and Light themes.
   - Replace internal model references with clear customer language (`"Exact script replacement applied during translation"`).
4. **Existing Functionality to Preserve:**
   - All DOM IDs and API calls (`/api/dictionary`, `/api/dictionary/<id>`, `/api/dictionary/import`, `/api/dictionary/export`, `#dictionaryForm`, `#entryId`, `#sourceTerm`, `#targetLanguage`, `#replacementTerm`, `#termCategory`, `#caseSensitive`, `#saveTermBtn`, `#cancelEditBtn`, `#searchTermsInput`, `.filter-lang-btn`, `#termsTableBody`, `#importCsvModal`, `#csvFileInput`, `#csvTextarea`, `#executeImportBtn`).
5. **Required Responsive Behavior:** On `<992px`, remove `sticky-top` from the left form card so it does not overlap the terms table when scrolling on mobile/tablet.
6. **Components to Reuse:** `.surface-card`, `.form-control-dubsync`, `.table-dubsync`, `.modal-dubsync`.
7. **Testing Requirements:** Verify `GET /dictionary` and `/api/dictionary` CRUD/CSV endpoints.

---

### 5.11 Account Profile & Error Pages (`templates/account.html`, `templates/profile.html`, `templates/errors/404.html`, `templates/errors/500.html`)
1. **Existing Design Condition:**
   - `account.html` displays read-only inputs with `bg-dark border-secondary text-white` and exposes `"Secure Password (PBKDF2-SHA256)"`.
   - `404.html` and `500.html` display centered error cards.
2. **Problems Identified:**
   - `account.html` inputs remain dark boxes in Light Theme and expose cryptographic algorithm names (`PBKDF2-SHA256`).
3. **Proposed Professional Design:**
   - Replace `bg-dark` read-only inputs with clean profile detail fields that adapt to both Dark and Light themes, and change `"Secure Password (PBKDF2-SHA256)"` to `"Encrypted Password Protection"`.
   - Polish `404.html` and `500.html` with helpful navigation links (`Return Home`, `Open New Dubbing`).
4. **Existing Functionality to Preserve:**
   - `current_user.username`, `current_user.email`, `current_user.created_at`, `total_jobs`, `completed_jobs`, and `Log Out` button (`test_account_page_renders_user_info`).
5. **Required Responsive Behavior:** 2-column profile fields on desktop/tablet, single-column on mobile.
6. **Components to Reuse:** `.surface-card`, `.profile-field`, `.btn-primary-custom`.
7. **Testing Requirements:** Run `test_account_page_renders_user_info`.

---

## 6. Shared Component Recommendations

To eliminate duplicated inline `<style>` blocks and inconsistent Bootstrap utility combinations, `static/css/style.css` should provide these standardized, theme-aware components:

1. **Surface & Card System:**
   - `.glass-card` / `.surface-card` (Primary container card; remove the `-8px` hover jump on non-interactive container cards and apply subtle lift only to `.card-interactive`).
   - `.surface-inset` (Recessed sub-panel for metrics, file previews, and configuration blocks, replacing hardcoded `bg-dark` and `bg-black`).
2. **Button System:**
   - `.btn-primary-custom` (Burnt Terracotta in Dark Theme, Burnt Amber in Light Theme, crisp white text, subtle warm elevation shadow).
   - `.btn-secondary-custom` (Muted Teal / Champagne bordered secondary button).
   - `.btn-ghost-custom` (Subtle icon/action button for tables and toolbars).
3. **Form Control System:**
   - `.form-control-custom`, `.form-control`, `.form-select` unified styling for Dark and Light themes with Burnt Terracotta / Burnt Amber focus rings.
   - `.profile-radio-card` for selectable quality cards (`Standard HD`, `Fast`, `High Quality`).
4. **Data Table System:**
   - `.table-dubsync` / `.custom-table` replacing `.table-dark` so tables adapt cleanly to both themes.
5. **Status & Language Badges:**
   - `.badge-status-completed`, `.badge-status-processing`, `.badge-status-failed`, `.badge-lang` with accessible contrast in both themes.

---

## 7. Mobile Responsiveness Requirements

Every page will be deliberately engineered for:
- **Small Mobile (`320px – 480px`, iPhone SE / Android compact):**
  - Full access to `Login`, `Register`, `Account`, and `Logout` inside the collapsible mobile menu.
  - 2-column pipeline stage grid on `processing.html` (replacing the broken 5-column `20%` inline flex rule).
  - Minimum `44px × 44px` touch targets on all buttons, tabs, and filter pills.
  - `16px` minimum font size on `<input>` and `<select>` fields to prevent mobile browser zoom-on-focus.
- **Standard Mobile & Phablets (`481px – 767px`):**
  - 2x2 KPI stat grids, stacked form columns, and horizontally scrollable filter pills.
- **Tablets (`768px – 991px`):**
  - 2-column feature/card grids, non-sticky dictionary form above table, stacked processing sidebar.
- **Laptops & Desktops (`992px – 1440px+`):**
  - Balanced max-width containers, 2-column processing/result layouts, and sticky navigation.

---

## 8. Backend Integration & Test Preservation Checklist

Before and after every frontend modification in subsequent stages, the following must remain untouched and verified:

- [ ] **No Route Changes:** `main_routes.py`, `auth_routes.py`, `dubbing_routes.py`, `api_routes.py`, and `app.py` routes and URL paths remain intact.
- [ ] **No Database Schema Changes:** `models/user.py`, `models/job.py`, `models/dictionary.py`, and `database/dubsync.db` remain unmodified.
- [ ] **Authentication & Owner Isolation Preserved:** `@login_required`, `verify_job_authorization`, and `check_job_api_auth` continue enforcing HTTP `302` / `403` boundaries.
- [ ] **Upload Form & URL Check Preserved:** `#dubbingForm` (`input_mode`, `video`, `video_url`, `target_language`, `source_accent`, `quality_profile`) and `POST /api/video/check-url` continue functioning identically.
- [ ] **SSE & Polling Live Progress Preserved:** `/api/jobs/<job_id>/events` and `/api/jobs/<job_id>/incremental_status` DOM target IDs in `processing.html` remain intact.
- [ ] **Video Streaming & Downloads Preserved:** `/stream/<job_id>`, `/stream_original/<job_id>`, `/download/<job_id>`, and `/api/jobs/<job_id>/segments/<part>/download` remain intact.
- [ ] **Custom Dictionary CRUD & CSV Preserved:** `/api/dictionary*` endpoints and DOM hooks in `dictionary.html` remain intact.
- [ ] **Existing Unit Test Compatibility:** All 31 tests in `tests/test_ui_pages.py` and `tests/test_routes.py` must continue passing (`OK`).
- [ ] **Azure App Service Compatibility:** All static asset references use relative `url_for('static', ...)` paths; no hardcoded `localhost` URLs or client-exposed secrets.

---

## 9. Testing Strategy for Subsequent Stages

1. **Automated Suite Execution:** Run `.\.venv\Scripts\python.exe -m unittest tests/test_ui_pages.py tests/test_routes.py -v` after each stage to verify zero regressions in routes, templates, authentication, and cross-user security boundaries.
2. **Template Rendering & Link Verification:** Test every public and authenticated route using Flask's test client and live server to ensure zero `TemplateSyntaxError` or `BuildError` exceptions.
3. **Theme & Responsive Inspection:** Verify both Dark Theme (Ocean Teal / Burnt Terracotta) and Light Theme (Champagne Ivory / Burnt Amber) across desktop (`1440px`), tablet (`768px`), and mobile (`375px`) viewports.
4. **Browser Console & Log Audit:** Confirm zero JavaScript `TypeError` / null-DOM errors in browser console and zero `500` errors in `logs/dubsync.log`.

---

## 10. Files Expected to Be Modified in Later Authorized Stages

1. `static/css/style.css` — Complete Ocean Teal / Burnt Terracotta (Dark) & Champagne Ivory / Burnt Amber (Light) design system, semantic surfaces, tables, forms, buttons, and mobile breakpoints.
2. `static/js/main.js` — Clean shared UI interactions (navbar scroll, active link matching, theme toggle sync, non-blocking hero canvas adjustment, removal of dead legacy studio code).
3. `templates/base.html` — Commercial header, mobile-complete navigation & auth menu, removal of blocking welcome splash, customer-facing footer.
4. `templates/index.html` — Redesigned hero, SVG illustration color alignment, customer-facing feature cards, 3-step workflow, language matrix, and CTA.
5. `templates/about.html` & `templates/articles.html` — Customer-facing platform overview and knowledge hub styling.
6. `templates/auth/login.html` & `templates/auth/register.html` — Unified theme-aware authentication cards and inputs.
7. `templates/dashboard.html` — Customer-prioritized KPI cards, theme-aware Recent Jobs table/cards, and clean capability summary.
8. `templates/upload.html` — Polished 3-step New Dubbing studio (File dropzone, URL checker preview, language/accent selectors, selectable quality profile cards).
9. `templates/processing.html` — Responsive 10-stage pipeline grid, clean progress tracker, speaker assignment panel, and collapsible log view.
10. `templates/result.html` — Theater-style video comparison players, clean processing summary, and deliverables download card.
11. `templates/history.html` — Theme-aware filter bar, search input, and responsive history table.
12. `templates/dictionary.html` — Theme-aware dictionary form, table, and CSV import modal.
13. `templates/account.html`, `templates/errors/404.html`, `templates/errors/500.html` — Theme-aware account profile and error pages.

---

## 11. Audit Stage Confirmation

- **No source files were modified.** (`HTML`, `CSS`, `JavaScript`, `Python`, routes, database, and configuration files are completely untouched.)
- **Existing UI & Route Test Suite Result:** Executed `tests/test_ui_pages.py` and `tests/test_routes.py` (31 tests) in read-only mode — **31/31 Passed (`OK` in 12.15s)**.
