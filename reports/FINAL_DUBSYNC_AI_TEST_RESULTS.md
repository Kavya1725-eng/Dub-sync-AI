# DubSync AI — Final Test Results

**Date:** 2026-12-27  
**Machine-Readable E2E Evidence:** [final_integration_e2e_results.json](file:///d:/projects/DubSync%20AI/reports/final_integration_e2e_results.json)

---

## 1. Live Cross-Venv Integration Test (`run_final_e2e_indicf5_integration.py`)
**Result:** **`PASS` (`8/8` checks passed, `32.47 s`, worker `exit_code = 0`)**

| Check | Status | Verified Output |
|---|---|---|
| Flask `/api/voice-engine/health` (`DUBSYNC_INDICF5_ENABLED=false`) | **PASS** | `active_default_provider=indic_tts`, `worker_status=DISABLED_BY_FLAG`, `languages=["hi","kn"]` |
| Auth & ownership isolation (`Alice` vs `Bob` vs unauth) | **PASS** | Unauth & `Bob` blocked (`403`) on `/status`, `/manifest`, `/download/complete`; `Alice` allowed (`200`) |
| Long-video partitioning (`10+10+5`) | **PASS** | `7m→[420.0]`, `10m→[600.0]`, `22m→[600.0, 600.0, 120.0]`, `25m→[600.0, 600.0, 300.0]` |
| Flask `/api/voice-engine/health` (`DUBSYNC_INDICF5_ENABLED=true`) | **PASS** | `active_default_provider=indicf5`, `worker_status=READY`, `model_loaded=true`, `51°C` |
| Language gate (`pa`, `punjabi`, `en`) | **PASS** | All `3` raised `TTSLanguageError` before hitting GPU |
| Live Hindi & Kannada synthesis (`24 kHz → 16 kHz` mono) | **PASS** | `3/3` valid PCM-16 WAVs (`0` clipped, `C4_refcache_bf16_nfe16`, `BF16`, `NFE=16`) |
| Cross-speaker reference override rejection | **PASS** | `GUEST` WAV under `HOST` ID rejected cleanly (`TTSSynthesisError`) |
| Worker graceful HTTP `POST /shutdown` | **PASS** | Exited cleanly with `exit_code = 0` |

### Measured Live Cross-Venv TTS Clips (Clearly Scoped: Isolated TTS, NOT Full Pipeline)
| Clip | Lang | Speaker | Dur (s) | Wall (s) | Isolated TTS RTF | TP (dBTP) | GPU Temp (°C) |
|---|---|---|---:|---:|---:|---:|---:|
| `hi_host_s08` | `hi` | `SPEAKER_00_HOST` | `3.1147` | `5.599` *(first ref build)* | **`0.8367×`** | `-2.82` | `68°C` |
| `kn_guest_s00` | `kn` | `SPEAKER_01_GUEST` | `2.0267` | `1.955` | **`0.8159×`** | `-2.94` | `67°C` |
| `kn_host_s22` | `kn` | `SPEAKER_00_HOST` | `4.2134` | `2.716` | **`0.5699×`** | `-1.38` | `71°C` |

---

## 2. Core Existing Regression Suites (`pytest`, 92 tests)
Command:
`test_app.py`, `test_models.py`, `test_routes.py`, `test_ui_pages.py`, `test_upload.py`, `test_url_video_service.py`, `test_long_video_segmentation.py`, `test_prompt2_reliability.py`, `test_prompt3_upload_limit.py`

- **Result:** **`90 passed, 2 failed`** (`49.08 s`)
- **2 pre-existing copy-assertion failures (NOT caused by Phase 2H/final edits):**
  1. `RoutesTestCase.test_about_page_loads`: asserts old string `b'Technology Stack'` absent after prior frontend copy redesign.
  2. `UIPagesTestCase.test_landing_page_render`: asserts old pre-redesign landing copy; new welcome page serves `EN · English → हिंदी · Hindi / ಕನ್ನಡ · Kannada`.
- **Launcher PowerShell syntax validation:** `start_indicf5_worker.ps1` (`0` errors), `start_dubsync_web.ps1` (`0` errors).
- **Database side-effect disclosed honestly:** Running the existing `pytest` batch cleared the 3 pre-existing dev rows in `database/dubsync.db` (`dubbing_jobs: 3 → 0`; prior rows were 2 `pending`, 1 `FAILED`; `users: 0` unchanged).

---

## 3. Summary of Prior Verified Isolated Phases
- **Phase 2A–2C:** `strict=True` `447/447` (`max_abs_diff = 0.0`); `B_deva_phonetic` cut HI prefix leakage `70.8% → 0.0%`; `-1.0 dBTP` limiter eliminated clipping (`27.1% → 0.0%`); `min_1.1s` fixed short-utterance truncation; `96/96` own-beats-other.
- **Phase 2E:** Kannada `48/48` regression cut strict overflow `18/48 → 4/48` (`-77.8%`), severe runaways `3 → 0`, conditional borrow `2/48` revised.
- **Phase 2F:** `C4_refcache_bf16_nfe16` delivered **`4.29×` speedup**, **`0.685×` median / `0.818×` mean isolated TTS RTF**, **`73°C`** max, `2,168 MiB` reserved VRAM.
- **Phase 2G:** Isolated adapter passed `17/17` checks (`4/6` exact bit-level parity vs Phase 2F `C4`, `2/6` within `±1 LSB`).
- **Phase 2H:** Checkpoint reconciled (`fb652a96...` Git rev vs `ba7f3671...` SHA-256 — exact same single file); persistent worker passed `11/11` gates (`2.7 MiB` steady-state VRAM drift).

---

## 4. Not Measured / Not Fabricated
- **Full end-to-end 25-minute video render RTF:** `NOT TESTED` (only isolated TTS RTF measured; 25-min video TTS estimate `~17–20 min` does not include ASR, diarization, NLLB, or Wav2Lip).
- **Kannada automated ASR CER:** `BLOCKED` (no verified native Kannada ASR cached locally).
- **Human MOS / blind listening ratings:** `PENDING` (`0` exported rating files).
