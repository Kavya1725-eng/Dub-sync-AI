# Long-Video Pipeline Stall Investigation & Minimal Fix Report

**Project:** `D:\projects\DubSync AI`  
**Date:** 2026-12-27  
**Status:** **ROOT CAUSE IDENTIFIED — MINIMAL FIX APPLIED & UNIT-VERIFIED; ACTIVE 14.94-MIN JOB (`5096c6a6`) STILL PROGRESSING CLEANLY (NOT INTERRUPTED)**

---

## 1. Inspected Jobs (Neon Production Read-Only)

| Job ID | Video | Duration | Target Lang | Segments | Status |
|---|---|---:|---|---:|---|
| `db37f085-b359-4837-bd3e-869cf6779cc2` | `youtube_1d4758f82e02.mp4` | `30.21 s` | `hi` | `8` | **`COMPLETED` (`100%`)** — Stage 7 TTS took `40 s` (`~5.0 s/chunk`) |
| `e4732a5a-8da1-48aa-ba7a-c021230f4746` | `youtube_1cfb6a4de0e5.mp4` | `1070.86 s` (`17.85 m`) | `kn` | `236` | **`FAILED` (Startup Recovery)** — generated **`185/236`** chunks before `WinError 10054` at `16:13:39` |
| `5096c6a6-f2ef-4110-819f-2dcb6aa0dea1` | `youtube_dba5045acc39.mp4` | `896.15 s` (`14.94 m`) | `kn` | `240` | **`GENERATING_SPEECH` (`55%` in DB)** — **NOT stalled**; worker actively `BUSY` (`succeeded: 68+, failed: 0`) |

---

## 2. Actual Root Causes (From Logs, Timestamps, WAV Files & Live Worker `/health`)

### A. Blind Progress Black Hole in Stage 7 (`GENERATING_SPEECH`, 55%) — **PROVEN ON `5096c6a6`**
- `services/dubbing_pipeline.py:1226` calls `_update_job_stage(..., 55, ...)` **once** before calling `self.tts.synthesize_segments(...)`.
- `services/tts_service.py:408` executes all `236–240` IndicF5 chunks sequentially with **no progress callback, no DB status updates, and no per-chunk log lines** until every chunk finishes.
- On long videos (`~240` segments), the unchanged thermal-cooling loop in `voice_engine/phase2g/adapter.py` (`THERMAL_COOL_TRIGGER_C=72`, `THERMAL_COOL_TARGET_C=58`, `THERMAL_MAX_WAIT_S=45.0`) pauses between bursts (`e4732a5a`: `185` chunks in `1449.7 s` = `24.2 min`, **`mean=7.88 s`, `median=4.3 s`, `66/185` chunks `>= 10 s`, `max=24.9 s`**).
- Thus a `15–18 min` video spends **`~25–32 minutes` inside Stage 7** with the dashboard, DB (`updated_at`), and `dubsync.log` **completely frozen at `55%`**.
- **Live proof (`5096c6a6` at `17:06`):** DB still read `55%` (`updated_at = 11:27:50Z`), while `http://127.0.0.1:5055/health` reported:
  - `state`: **`BUSY`**
  - `counters`: **`submitted: 69, succeeded: 68, failed: 0, rejected: 0, thermal_aborted: 0, cancelled: 0`**
  - `gpu`: `temp_c: 70°C`, `gpu_util_pct: 99%`, `vram_used_mb: 2684 / 6144 MiB`, `torch_alloc_mb: 2041.5 MB`, `torch_peak_alloc_mb: 2072.7 MB`
  - Disk: `temp/tts_storage/5096c6a6-.../` matched exact completed chunk count.

### B. Zero Retry & Opaque Error Logging on Transient `WinError 10054` — **PROVEN ON `e4732a5a`**
- `e4732a5a` completed `185/236` IndicF5 chunks (`15:49:19 → 16:13:34`).
- At `16:13:39`, `dubsync.log` recorded:
  ```
  [INDICF5_FALLBACK] Using IndicTTS fallback (kn): IndicF5 worker unreachable at http://127.0.0.1:5055: ConnectionResetError: [WinError 10054] An existing connection was forcibly closed by the remote host
  IndicTTSService initialized on device: cpu (cloud synthesis + CPU DSP)
  ```
- `indicf5_provider.py` performed **zero retry** on transient socket resets, did not probe `/health`, and did not log `speaker_id`, `text_len`, or `elapsed_s`.
- No further log lines were emitted between `16:13:39` and `16:46:26` when the server restarted (`Kernel-Power 105` / `RestartManager` observed at `16:44:42–16:44:43`; new worker started `16:46:03`; new Flask started `16:46:14`).
- **Live reproduction of fallback on chunk 186 (`'ಇದು'`, `kn`, `target_duration=0.58`):** Completed cleanly in **`3.95 s`** (`edge_tts`, `kn-IN-GaganNeural`). Thus chunk 186's text/duration is **not** a deterministic hang. Note: exact cause of the `16:13:39` worker socket reset and subsequent 33-minute log silence cannot be stack-traced post-restart (honestly noted as unresolved external/OS event).

---

## 3. Minimal Fix Applied (3 Files Only)

**Backups:** `D:\projects\DubSync AI\backups\pre_stall_fix_20261227\` (`tts_service.py`, `dubbing_pipeline.py`, `indicf5_provider.py`).

1. **[services/tts_service.py](file:///d:/projects/DubSync%20AI/services/tts_service.py):**
   - Added backward-compatible optional `progress_callback` parameter to `synthesize_segments(...)`.
   - Logs `[TTS_PROGRESS] session=... provider=... {done}/{total} ({pct}%) elapsed=...s` every 10 segments (plus first & last), and invokes callback safely inside `try/except`.
2. **[services/dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py):**
   - Passes a throttled `_on_tts_progress` callback into `synthesize_segments(...)` that smoothly updates `job.progress` and `job.current_step` within the **existing Stage 7 band (`55% → 69%`)**, reporting `— {done}/{total} chunks` (throttled to every 5 chunks or `>=15 s` on long videos so Neon PostgreSQL is not flooded).
3. **[services/tts/providers/indicf5_provider.py](file:///d:/projects/DubSync%20AI/services/tts/providers/indicf5_provider.py):**
   - Added **1 targeted retry** (1.5 s backoff + `/health` check) strictly for transient connection resets (`ConnectionResetError`, `BrokenPipeError`, `http.client.RemoteDisconnected`).
   - Added `speaker_id`, `len`, and `elapsed` diagnostics to retry/fallback warnings.

**Explicitly untouched (strict scope compliance):**
- Zero UI, CSS, HTML, or frontend changes.
- Zero translation, pause-alignment, or lip-sync changes.
- Zero IndicF5 model weight, inference config, or GPU thermal-limit (`72°C/58°C/85°C`) changes.
- Zero database schema, Neon, auth, or user-management changes.
- 25-minute input limit (`1500 s`) preserved.
- Active live job `5096c6a6` was **not** interrupted or killed.

---

## 4. Verification Results

| Check | Result |
|---|---|
| `py_compile` on all 3 modified files | **PASS** (`exit 0`) |
| `TTSService.synthesize_segments` progress callback & `55→69%` mapping (`task-1545`) | **PASS** (`12` callbacks, `pct_mapping_240=[55, 58, 62, 66, 69]`, `[TTS_PROGRESS]` logged) |
| `IndicF5TTSProvider` transient `ConnectionResetError [WinError 10054]` retry (`task-1546`) | **PASS** (`attempts=2`, recovered via healthy worker with `is_fallback=False`) |
| Live reproduction of `IndicTTSService` on `e4732a5a` seg 186 (`'ಇದು'`, `kn`, `0.58s`) | **PASS** (`3.95 s`, `edge_tts`) |
| Live running job `5096c6a6` (`14.94 min`, `kn`, `240` chunks) | **IN PROGRESS (NOT INTERRUPTED)** — actively crunching on GPU (`68+/240` succeeded, `0` failed, `0` thermal aborts, `70°C`, `2684/6144 MiB`) |
| End-to-end completion of a new >10-min run with the updated Flask code | **PENDING** — requires restarting Flask *after* `5096c6a6` finishes so the running Flask process loads the edited modules |

---

## 5. Remaining Limitations & Recommended Operator Action

1. **Let active job `5096c6a6` finish:** At `~7.88 s/chunk` mean (including unchanged `72°C→58°C` cooldown pauses), `240` chunks takes **~31 minutes** total (~22 minutes left from `68/240`). Do not restart Flask until `5096c6a6` finishes or you intentionally choose to abort it.
2. **Restart Flask after `5096c6a6` completes** so future jobs load the updated `tts_service.py`, `dubbing_pipeline.py`, and `indicf5_provider.py` modules and stream live `55% → 69%` chunk progress.
3. **Why Stage 7 is slow on long videos (intentional thermal safety trade-off):** `voice_engine/phase2g/config.py` enforces `THERMAL_COOL_TRIGGER_C = 72°C` → cool to `58°C` (hard stop `85°C`), which accounts for ~40%+ of wall time on a laptop RTX 3050. Left **unchanged** per safety rules.
4. **Full >10-min Hindi & Kannada post-fix completion verification** has **not** yet been run end-to-end with the new code and should be executed after `5096c6a6` finishes and Flask restarts.
