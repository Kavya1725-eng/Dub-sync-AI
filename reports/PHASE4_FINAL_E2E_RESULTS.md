# DubSync AI — Phase 4: Final End-to-End Validation Results

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,144 MiB` total VRAM, CUDA `12.4`)  
**Validation JSON:** [phase4_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase4_validation_results.json)  
**Worker Log:** [phase4_worker_http.log](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_worker_http.log)  
**Companion Reports:**
- [PHASE4_VOICE_PROVIDER_INTEGRATION.md](file:///d:/projects/DubSync%20AI/reports/PHASE4_VOICE_PROVIDER_INTEGRATION.md)
- [PHASE4_TRANSLATION_QUALITY_VALIDATION.md](file:///d:/projects/DubSync%20AI/reports/PHASE4_TRANSLATION_QUALITY_VALIDATION.md)
- [PHASE4_ALIGNMENT_VALIDATION.md](file:///d:/projects/DubSync%20AI/reports/PHASE4_ALIGNMENT_VALIDATION.md)

**Overall Verdict:** **`PASS` (automated end-to-end pipeline checks on HI & KN with live `IndicF5 C4`)** — with **`BLOCKED` / `PENDING`** human & male-reference items explicitly retained below. **Not publicly deployed; `DUBSYNC_INDICF5_ENABLED=false` stays default until approved.**

---

## 1. Source Media & Validation Setup

- **Source MP4:** `local://uploads/youtube_9ea555bf1790.mp4` (staged at `C:\Users\User\dubsync_voice\work\shorts_final\source_local_short_10s.mp4`, `465,287 B`, `10.17 s`, `h264 360×640 @ 29.9 fps`, `aac 44,100 Hz stereo`, source peak `1.0`, `3` clipped samples).
  *(Unauthenticated repeat download of `https://www.youtube.com/shorts/xla3v5cRPlk` remained blocked by YouTube's anti-bot challenge; per safety policy, it was not bypassed.)*
- **Processing Profile:** `fast` (`202×360 @ 15.0 fps`, `151` frames, Wav2Lip neural lip-sync on CUDA).
- **TTS Flags Used for Validation:** `DUBSYNC_INDICF5_ENABLED=true`, `INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=false` (strict zero-fallback test).
- **Total Validation Script Elapsed Time:** **`95.83 s`** (worker startup + HI run + KN run + graceful shutdown exit code `0`).

---

## 2. Final Verified Output MP4s (`IndicF5 C4_refcache_bf16_nfe16`)

| Metric | Hindi (`hi`) | Kannada (`kn`) |
|---|---|---|
| **Job ID** | `e822eea7-3da5-4712-9896-da69e5283574` | `b7ff2dac-0d87-490d-9567-afa77b77d648` |
| **Job Status** | **`COMPLETED` (`PASS`)** | **`COMPLETED` (`PASS`)** |
| **Output MP4 Path** | [phase4_indicf5_hi_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_indicf5_hi_10s.mp4) | [phase4_indicf5_kn_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_indicf5_kn_10s.mp4) |
| **File Size / Decodable** | **`389,227 B`** / `True` | **`384,614 B`** / `True` |
| **Video Stream** | `h264`, `202×360 @ 15.0 fps`, `10.07 s` | `h264`, `202×360 @ 15.0 fps`, `10.07 s` |
| **Audio Stream** | `aac`, `48,000 Hz`, mono, `10.07 s` | `aac`, `48,000 Hz`, mono, `10.07 s` |
| **A/V Duration Drift** | **`0.0 s`** | **`0.0 s`** |
| **Peak / RMS / Clipped** | `0.8440` / `0.1655` / **`0`** | `0.8511` / `0.1761` / **`0`** |
| **TTS Provider / Segments** | **`indicf5` (`3/3`, `0` fallback)** | **`indicf5` (`3/3`, `0` fallback)** |
| **Speakers Synthesized** | `SPEAKER_00` (2 units) & `SPEAKER_03` (1 unit) | `SPEAKER_00` (2 units) & `SPEAKER_03` (1 unit) |
| **Isolated TTS RTF Range** | `0.3956× – 0.5761×` | `0.3582× – 0.6103×` |
| **Translation Units** | `7 → 3` merged units | `7 → 3` merged units (`"Correct." → "ಸರಿ."` restored) |
| **Overlaps / Timing MAE** | `1` (`0.419 s`) / `186.3 ms` | **`1` (`0.689 s`, down from `5`)** / `341.3 ms` |
| **Sync Type / Audio Verified** | `lip_synchronized` / `True` | `lip_synchronized` / `True` |
| **Total Wall Time** | **`34.77 s`** *(pipeline `34.74 s`)* | **`27.76 s`** *(pipeline `27.74 s`)* |
| **Full-Pipeline RTF** | **`3.419×`** | **`2.730×`** |
| **GPU Temp (`pre → post`)** | `52°C → 57°C` *(28°C below 85°C stop)* | `54°C → 61°C` *(24°C below 85°C stop)* |
| **VRAM Used (`pre → post`)** | `1,536 → 1,842 MiB` / `6,144 MiB` | `1,842 → 1,842 MiB` / `6,144 MiB` |

*(Isolated TTS RTF is sub-real-time `0.36×–0.61×`, whereas **full-pipeline RTF** is `2.73×–3.42×` because it includes preprocessing, ASR, diarization, face tracking, NLLB translation, 4-speaker reference prep, assembly, and Wav2Lip lip-sync.)*

---

## 3. Per-Stage Durations (Seconds)

| Stage | Hindi (`hi`) | Kannada (`kn`) |
|---|---:|---:|
| Validation | `0.531 s` | `0.496 s` |
| Audio Extraction | `0.077 s` | `0.071 s` |
| Faster-Whisper ASR (`base`, CUDA) | `1.893 s` | `0.645 s` |
| Speaker Diarization (acoustic clustering) | `1.225 s` | `0.131 s` |
| Speaker Classification | `0.912 s` | `0.791 s` |
| Visual Tracking (YuNet ONNX, `151` frames) | `0.244 s` | `0.247 s` |
| Translation + 4-Speaker `INDICF5_REF_PREP` | `19.053 s` *(includes NLLB cold load)* | `6.674 s` *(warm NLLB `0.70 s` + ref prep)* |
| TTS Generation (`3` units, `IndicF5 C4`) | `7.385 s` | `16.130 s` |
| Audio Alignment & Assembly | `0.436 s` | `0.206 s` |
| Audio Verification | `0.078 s` | `0.072 s` |
| Lip-Sync (`151` frames, Wav2Lip neural call) | `1.526 s` *(neural `0.94 s`)* | `0.853 s` *(neural `0.33 s`)* |
| Finalizing & MP4 Validation | `0.290 s` | `0.279 s` |

---

## 4. Complete Gate Matrix (`PASS` / `FAIL` / `BLOCKED` / `PENDING`)

| Gate | Status | Evidence / Note |
|---|---|---|
| Real `IndicF5 C4` used on HI (`3/3`, `0` fallback) | **`PASS`** | Scoped speaker keys, explicit telemetry |
| Real `IndicF5 C4` used on KN (`3/3`, `0` fallback) | **`PASS`** | Scoped speaker keys, explicit telemetry |
| Two distinct diarized speakers (`SPEAKER_00` & `SPEAKER_03`) | **`PASS`** | Both jobs verified |
| Automated Devanagari phonetic ref prep (`4/4` speakers) | **`PASS`** | Zero invention; `93.3%–100.0%` dict coverage |
| Sentence-level translation merge (`7 → 3` units) | **`PASS`** | HI & KN |
| Dropped `"Correct."` restored live (`kn → ಸರಿ.`) | **`PASS`** | `dubsync.log` `[TRANSLATION_COMPLETENESS]` |
| Kannada timing overlap reduction (`5 → 1`, `-80%`) | **`PASS`** | `1` remaining `seg 2→3` (`0.689 s`) disclosed |
| Wav2Lip neural lip-sync + `0.0 s` A/V drift + `0` clipped | **`PASS`** | Both MP4s decoded & audited |
| GPU thermal safety (`max 61°C`, `< 85°C` hard stop) | **`PASS`** | Steady `1,842 MiB` VRAM, graceful exit `0` |
| Languages restricted to HI & KN only | **`PASS`** | Punjabi strictly excluded |
| Database integrity (`Kavya`, `id=1`, `0` jobs) | **`PASS`** | `D:\projects\DubSync AI\database\dubsync.db` untouched |
| Backups preserved | **`PASS`** | `pre_final_integration_20261227`, `pre_url_import_fix_20261227`, `pre_phase4_20261227` |
| Automated Kannada ASR CER | **`BLOCKED`** | No verified Kannada ASR evaluation model |
| Formal authorized male-speaker benchmark | **`BLOCKED`** | Only short `10.17 s` clip tested with `SPEAKER_00` (`92.1 Hz`) |
| Repeat unauthenticated YouTube `xla3v5cRPlk` download | **`BLOCKED`** | YouTube anti-bot challenge (not bypassed) |
| Human listening review (Phase 4 MP4s & Phase 2F KN check) | **`PENDING`** | No fabricated MOS/CER/human scores |
| Remaining `seg 2→3` overlaps (`0.419 s` HI / `0.689 s` KN) | **`KNOWN LIMITATION`** | Caused by dense `3.16 s` English slot expansion |
| Minor NLLB-600M phrasing literalism & `ref_source_text_en` reuse | **`KNOWN LIMITATION`** | Documented in companion reports |
| Default `DUBSYNC_INDICF5_ENABLED=false` flag flip | **`PENDING`** | Awaits explicit user approval |

---

## 5. Local Startup Commands (When Ready to Run Live With `IndicF5 C4`)

1. Start the persistent IndicF5 worker (separate terminal):
   ```powershell
   & "D:\projects\DubSync AI\scripts\start_indicf5_worker.ps1"
   ```
2. Start the Flask web app with `IndicF5` enabled (separate terminal):
   ```powershell
   $env:DUBSYNC_INDICF5_ENABLED = "true"
   & "D:\projects\DubSync AI\scripts\start_dubsync_web.ps1"
   ```
*(Keep `DUBSYNC_INDICF5_ENABLED` unset or `false` to remain on the safe default `indic_tts` path.)*
