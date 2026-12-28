# PHASE 2H — Persistent Worker Design & Validation Results

**Date:** 2026-12-27  
**Package:** `D:\projects\DubSync AI\voice_engine\phase2h\` (wraps unmodified `voice_engine/phase2g/`)  
**Validation Results JSON:** [phase2h_worker_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/results/phase2h_worker_validation_results.json)  
**Test Suite:** [run_phase2h_worker_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/tests/run_phase2h_worker_validation.py)  
**Worker Audio Outputs:** `C:\Users\User\dubsync_voice\work\audio\phase2h_worker_tests\`  
**Overall Worker Validation Verdict:** **PASS (`11/11` gates passed, `elapsed = 35.66 s`, `max_temp = 71°C`)**

---

## 1. Architecture (`voice_engine/phase2h/`)

| File | Role |
|---|---|
| [__init__.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/__init__.py) | Public exports (`PersistentIndicF5Worker`, `SynthesisJobRequest`, `JobResult`, `validate_job_request`) |
| [protocol.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/protocol.py) | Local job dataclass, upfront validation (`hi`/`kn` only, `C4`/`C3`/`C2`/`fp32_safe` only, rejects `C5`/`C6`/`C7` & bad refs), JSON-serializable `JobResult` |
| [worker.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/worker.py) | Single-thread FIFO local `queue.Queue` worker, single model load, per-job error recovery, `>=85°C` thermal hard stop (`THERMAL_HALTED`), temp cleanup, graceful shutdown & restart, `health()` telemetry |
| [README.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2h/README.md) | Lifecycle documentation & reproducible command |

- **Strictly local queue:** In-memory `queue.Queue` only — zero Flask, PostgreSQL, Redis, or production queue connections.
- **Strictly 1 GPU inference job at a time:** Serialized single worker thread prevents concurrent CUDA VRAM contention on the 6 GB RTX 3050.
- **Job states:** `QUEUED → RUNNING → SUCCEEDED | FAILED | REJECTED | THERMAL_ABORTED | CANCELLED`.
- **Worker states:** `STOPPED | STARTING | READY | BUSY | THERMAL_HALTED | STOPPING | FAILED`.

---

## 2. Validation Gate Matrix (`11/11` PASS)

| Gate | Status | Verified Measurement |
|---|---|---|
| Sequential Hindi (`3` jobs) | **PASS** | `hi_host_1`, `hi_guest_2`, `hi_host_3` all `SUCCEEDED`, `0` clipped |
| Sequential Kannada (`3` jobs) | **PASS** | `kn_guest_1`, `kn_host_2`, `kn_guest_3` all `SUCCEEDED`, `0` clipped (`kn_guest_3` honestly reported `overflow_detected=true`) |
| Alternating `HOST` ↔ `GUEST` refs | **PASS** | `2` initial cache misses (`HOST`, `GUEST`), `4` cache hits across alternating calls |
| Invalid language rejection | **PASS** | `'pa'` (Punjabi) & `'en'` rejected upfront (`UnsupportedLanguageError`); forbidden `'C5'` rejected (`UnsupportedConfigurationError`) |
| Invalid ref & speaker isolation | **PASS** | Missing WAV `REJECTED` (`ReferenceAudioError`); cross-speaker override `FAILED` safely (`SpeakerIsolationError`) |
| Error recovery after failure | **PASS** | Post-error `recovery_hi` job `SUCCEEDED` (`ref_cache_hit=true`, `cold_load_happened=false`) |
| Model reuse (single load) | **PASS** | `7` jobs served on `1` load (`start_count=1`, `cold_load_during_calls=0`) |
| GPU memory stability | **PASS** | Steady-state alloc drift **`2.7 MiB`**, reserved drift **`2.0 MiB`** (`1358.4–1361.1 MiB` alloc across 6 calls) |
| Graceful shutdown & temp cleanup | **PASS** | Tracked `worker_tracked.tmp` deleted (`temps_removed=1`), `2` speakers invalidated, `post_stop_alloc = 8.1 MiB` |
| Worker restart & post-restart job | **PASS** | `start_count=2`, `post_restart_kn` `SUCCEEDED` (`dur=1.728 s`), second shutdown clean |
| Thermal abort handling (`>=85°C`) | **PASS** | Simulated `threshold=1°C`: `therm_1=THERMAL_ABORTED`, worker state **`THERMAL_HALTED`**, subsequent `therm_2_blocked=THERMAL_ABORTED`, cleanup clean |

---

## 3. Sequential Job Telemetry (`C4_refcache_bf16_nfe16`)

| Job ID | Lang | Speaker | Cache Hit | Dur (s) | Infer (s) | Exec (ms) | Queue Wait (ms) | Isolated RTF | TP (dBTP) | Alloc (MiB) | Temp (°C) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hi_host_1` | `hi` | `HOST` | `False` | `1.0773` | `2.4117` | `2970.71` | `1.62` | `2.2387×` | `-2.39` | `1,359.7` | `64°C` |
| `hi_guest_2` | `hi` | `GUEST` | `False` | `3.6587` | `1.8174` | `2119.37` | `1.63` | `0.4967×` | `-1.91` | `1,359.2` | `67°C` |
| `hi_host_3` | `hi` | `HOST` | `True` | `3.1147` | `2.2224` | `2444.18` | `3.09` | `0.7135×` | `-2.82` | `1,361.1` | `69°C` |
| `kn_guest_1` | `kn` | `GUEST` | `True` | `2.0267` | `1.3579` | `1579.07` | `0.64` | `0.6700×` | `-2.94` | `1,358.4` | `69°C` |
| `kn_host_2` | `kn` | `HOST` | `True` | `1.7280` | `1.9417` | `2109.70` | `1.68` | `1.1237×` | `-4.78` | `1,360.2` | `71°C` |
| `kn_guest_3` | `kn` | `GUEST` | `True` | `3.8827` | `1.7332` | `1984.56` | `1.69` | `0.4464×` | `-3.32` | `1,359.4` | `71°C` |

- **Queue wait overhead:** `0.64–3.09 ms` (negligible).
- **Thermal headroom:** Peak `71°C` (`14°C` below the `85°C` hard abort).
- **Pre-stop health counters:** `submitted=12`, `succeeded=7`, `failed=1`, `rejected=4`, `thermal_aborted=0`, `cancelled=0`.

---

## 4. Limitations & Notes
1. Prototype uses an in-memory local FIFO `queue.Queue` — persistent cross-process IPC (e.g., localhost socket/HTTP or dedicated subprocess runner) is intentionally deferred to Phase 3 after approval.
2. Thermal abort was verified via a safe threshold override (`thermal_hard_stop_c=1°C`) rather than intentionally overheating hardware to `85°C`.
3. `pydub` emits a harmless `Couldn't find ffmpeg or avconv` warning at import time (FFmpeg v7.1 is resolved explicitly inside `duration_fit.py`).
4. Full dubbing pipeline RTF (diarization + ASR + translation + TTS + FFmpeg mux) has NOT been measured yet.
