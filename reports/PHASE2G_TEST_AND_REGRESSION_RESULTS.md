# PHASE 2G — Test, Regression & Performance Results

**Date:** 2026-12-27  
**Machine-Readable Results:** [phase2g_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/results/phase2g_validation_results.json)  
**Test Suite:** [run_phase2g_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/tests/run_phase2g_validation.py)  
**Audio Outputs:** `C:\Users\User\dubsync_voice\work\audio\phase2g_tests\`  
**Overall Suite Verdict:** **PASS (`17/17` test checks passed, `elapsed = 39.74 s`, `max_temp = 73°C`)**

---

## 1. Automated Test Matrix (`A–O` + Extra Guards)

| Test ID | Scope | Status | Verified Evidence |
|---|---|---|---|
| **A** | Adapter initialization | **PASS** | `strict=True`, `447/447` tensors, `0` missing/unexpected, `max_abs_diff = 0.0`, SHA-256 verified, `model_load_s = 6.771 s` (includes full 1.4 GB SHA-256 read) |
| **B** | Hindi generation (`C4`) | **PASS** | `3/3` clips (`HOST s00/s08`, `GUEST s08`), `0/3` clipped, valid `24 kHz` mono PCM-16 |
| **C** | Kannada generation (`C4`) | **PASS** | `3/3` clips (`HOST s00/s22`, `GUEST s14`), `0/3` clipped (`KN ASR CER = BLOCKED`, not fabricated) |
| **D** | `HOST` speaker reference | **PASS** | Cache miss on first call, **`5` cache hits** on subsequent calls |
| **E** | `GUEST` speaker reference | **PASS** | Cache miss on first call, **`1` cache hit** on subsequent call |
| **F** | Speaker isolation | **PASS** | `3/3` guards enforced: cross-speaker override, duplicate audio rebind, empty reference substitution all raised `SpeakerIsolationError` |
| **G** | Invalid language rejection | **PASS** | Rejected `'pa'`, `'punjabi'`, `'en'`, `'ta'`, `'te'`, `'mr'`, `''`, `'   '`, `None`, `123`; accepted `'hi'`, `'kn'` only |
| **H** | Missing reference rejection | **PASS** | Rejected empty/whitespace/NUL text, missing WAV, silent WAV, too-short WAV (`<0.5 s`) |
| **I** | Invalid audio detection | **PASS** | Rejected empty waveform, `16 kHz` SR, stereo `2ch`, invalid duration, hot peak, truncated RIFF header; verified `-1.0 dBTP` limiter |
| **J** | `NaN`/`Inf` detection | **PASS** | Caught both `NaN` and `Inf` in `validate_waveform` and `normalize_and_limit_true_peak` |
| **K** | Duration overflow reporting | **PASS** | `GUEST kn s14` (`slot=2.50 s`, `dur=3.8827 s`): `strict_ovf=0.6296 s`, `pause_borrowed=True`, `final_ovf=0.1296 s`, `overflow_detected=True`, density warning `23.2 cps >= 20.0` |
| **L** | `BF16` config verification | **PASS** | Metadata confirmed `C4_refcache_bf16_nfe16`, `precision=bf16`, `vocoder_precision=fp32`, `nfe_step=16`, `cfg=2.0`, `sway=-1.0` |
| **M** | Fallback config selection | **PASS** | Rejected `C5`/`FP16`/`C6`/`C7`/unknown; blocked silent BF16→FP32 switch; explicit `C3` (`nfe=24`) and `C2` (`nfe=32`) ran cleanly on GPU |
| **N** | Repeated inference & reuse | **PASS** | `8` calls on `1` model load (`cold_load_during_calls = 0`, `total_cache_hits = 6`) |
| **O** | Resource cleanup | **PASS** | Unloaded model, invalidated `2` cached speakers, `torch_alloc = 8.1 MiB` post-cleanup |
| *Extra* | Missing model files | **PASS** | Raised `ModelFilesMissingError` on empty cache directory |
| *Extra* | Thermal hard-stop logic | **PASS** | Threshold `1°C` simulation raised `ThermalSafetyError` and set `thermal_aborted = True` |

---

## 2. Exact Bit-Level Regression vs Phase 2F `C4_refcache_bf16_nfe16`

| Test Clip | Config | Dur (s) | Phase 2F Dur Delta | Max PCM-16 Sample Diff | TP (dBTP) | Infer (s) | Isolated TTS RTF | Temp (°C) | Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B_hi_host_s00_c4` | `C4` | `1.0773` | **`0.0`** | **`0` (exact)** | `-2.39` | `2.3194` | `2.1530×` | `64°C` | `False` |
| `B_hi_host_s08_c4` | `C4` | `3.1147` | **`0.0`** | **`0` (exact)** | `-2.82` | `2.1462` | `0.6891×` | `66°C` | `True` |
| `B_hi_guest_s08_c4` | `C4` | `3.6587` | **`0.0`** | `1` LSB (`-90.3 dBFS`) | `-1.91` | `1.6991` | `0.4644×` | `67°C` | `False` |
| `C_kn_host_s00_c4` | `C4` | `1.7280` | **`0.0`** | **`0` (exact)** | `-4.78` | `1.9805` | `1.1461×` | `69°C` | `True` |
| `C_kn_guest_s14_c4` | `C4` | `3.8827` | **`0.0`** | **`0` (exact)** | `-3.32` | `1.6947` | `0.4365×` | `69°C` | `True` |
| `C_kn_host_s22_c4` | `C4` | `4.2133` | **`0.0`** | `1` LSB (`-90.3 dBFS`) | `-1.38` | `2.4025` | `0.5702×` | `71°C` | `True` |
| `M_fallback_c3_high` | `C3` | `3.1147` | *(n/a)* | *(n/a)* | `-2.49` | `3.2290` | `1.0367×` | `72°C` | `True` |
| `M_fallback_c2_max` | `C2` | `1.7280` | *(n/a)* | *(n/a)* | `-2.15` | `4.0533` | `2.3457×` | `73°C` | `True` |

> **Regression verdict:** **ZERO drift.** `4/6` `C4` WAVs are **sample-for-sample identical** (`max_pcm16_diff = 0`), and `2/6` differ by at most `1` LSB (`±1 / 32767`, normal BF16 reduction rounding). Exact `0.0 s` duration delta and exact `TP (dBTP)` match on `6/6`.

---

## 3. Performance & GPU Thermal Measurements (Honest Scope Labels)

| Metric | Measured Value | Scope |
|---|---:|---|
| Model cold load (`strict=True` + SHA-256) | `6.771 s` | One-time startup (vs `~3.3 s` without SHA-256 read) |
| Cold-ref `C4` mean wall time (`n=2`) | `2.433 s` | Includes first-time speaker mel build + WAV write + duration fit |
| Warm-ref `C4` mean wall time (`n=4`) | `2.286 s` | Pre-loaded model + cached speaker mel + post-processing |
| `C4` isolated inference mean (`n=6`) | `2.040 s` | DiT + Vocos + text only (excludes file I/O & `atempo`) |
| **`C4` isolated TTS RTF (median)** | **`0.6297×`** | Isolated TTS only (`< 1.0×` real-time on medium/long clips) |
| **`C4` isolated TTS RTF (mean)** | **`0.9099×`** | Isolated TTS only (short `1.08 s` clip lifts mean) |
| `C4` isolated TTS RTF (`p95` / `min`) | `1.9013×` / `0.4365×` | Short `1.08 s` floor clip vs long `3.88 s` clip |
| Peak GPU allocated / reserved VRAM | `2,054.4` / `2,120.0 MiB` | `<35%` of RTX 3050 `6,143.5 MiB` |
| Max GPU temperature | **`73°C`** | `12°C` below `85°C` hard abort; auto-cooling worked pre-`C2` (`72→56°C`) |
| **Full dubbing pipeline RTF** | **NOT MEASURED** | Diarization + Whisper ASR + translation + TTS + FFmpeg mux not yet run end-to-end |
| **Projected 25-min video TTS time** | **`~17–20 min` (ESTIMATE)** | Extrapolated from isolated `C4` RTF; unverified until full pipeline test |

---

## 4. Failures & Honest Limitations
1. **Initial failure fixed:** First run crashed with `TypeError` in `soundfile.write()` on `.wav.tmp` (missing `format="WAV"`). Fixed immediately in [audio_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/audio_validation.py); rerun passed `17/17`.
2. **Kannada automated ASR CER:** **`BLOCKED`** — no verified native Kannada ASR model cached locally.
3. **Male voice validation:** **`BLOCKED`** — no authorized real human male-presenting English reference with verified transcript exists.
4. **Formal human blind listening MOS:** **`PENDING`** — both Phase 2D (`SEALED_BLIND_KEY.json`) and Phase 2F Kannada listening UI ([phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html)) are prepared and awaiting user ratings.
5. **Cross-lingual voice identity:** Resemblyzer embeddings are imperfect cross-language proxies; zero claims of 100% voice similarity are made.
