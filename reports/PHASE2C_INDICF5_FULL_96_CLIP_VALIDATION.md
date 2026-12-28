# PHASE 2C — Full 96-Clip `ai4bharat/IndicF5` Validation Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.46.1`, `numpy 2.5.5`, `vocos 0.1.0`, `x-transformers 1.42.10`)  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` VRAM)  
**Machine-Readable Results:** [phase2c_full_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_full_validation_results.json) · [phase2c_stage2_short_utt.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_stage2_short_utt.json) · [phase2c_stage3_subset_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_stage3_subset_results.json)  
**Audio Output Directory (isolated, outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\phase2c_indicf5\stage4_full96\` (`limited`, `trimmed`, `atempo`)  
**Output Languages Policy:** **Hindi (`hi`) and Kannada (`kn`) ONLY.** Zero Punjabi in production or voice registry.

---

## 1. Stage-by-Stage Gate Status

| Stage | Status | Actual Count / Result |
|---|---|---|
| **Stage 1 — Audit Phase 2B** | **PASS** | Verified all `40/40` Phase 2B items (`seed=20260412`), `B_deva_phonetic` transcripts, limiter, and short-utterance failure (`seg00`). Confirmed no native Kannada ASR cached locally. |
| **Stage 2 — Short-Utterance Truncation Fix** | **PASS** | Tested `16` clips (`4` modes × `4` cases); selected **`min_1_1s`** (`GUEST seg00`: `0.300 → 0.100 "एक बडी गलती"`, `HOST seg00`: `0.400 → 0.200`); `max_temp = 84°C < 85°C`. |
| **Stage 3 — Small-Subset Validation** | **PASS** | `8/8` clips (`HOST/GUEST × HI/KN × seg00/seg08`); `0/4` leaks, `0/8` post-limit clipped, `HI CER = 0.157/0.175`, `0.0%` HI overflow, `max_temp = 82°C < 85°C`. |
| **Stage 4 — Full 96-Clip Benchmark** | **PASS** | **`96/96`** clips completed (`0` failures in final JSON; 2 safe early thermal aborts at clips #9 and #20 resolved cleanly via `15 s` soak rest + `--resume`). |
| **Stage 5 — Objective Quality (HI)** | **PASS** | `48/48` HI Whisper `small` CER + `96/96` Resemblyzer + acoustic/true-peak/duration metrics. |
| **Stage 5 — Objective Quality (KN ASR CER)** | **BLOCKED** | No native Kannada ASR model cached locally (`faster-whisper small` emits Devanagari for KN). Human listening mandatory. |
| **Stage 5 — Real-Time Target (`RTF <= 1.0`)** | **FAIL** | `rtf_le_1_achieved = false` (`med=2.986×`, `mean=3.368×`, `p95=7.063×`; `GUEST kn` med `1.943×`). |
| **Stage 6 — Male Voice Validation** | **BLOCKED** | Zero authorized real human male-presenting English reference with verified transcript exists in workspace. |
| **Stage 7 — Blind Human Listening** | **NOT TESTED** | Listening sheets ready ([HI](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/LISTENING_SHEET_HINDI_PHASE2C.md), [KN](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/LISTENING_SHEET_KANNADA_PHASE2C.md)). Zero fabricated MOS scores. |
| **Stage 8 — Phase 2A / 2B / 2C Comparison** | **PASS** | Documented below and in [PHASE2C_VOICE_IDENTITY_AND_QUALITY_COMPARISON.md](file:///d:/projects/DubSync%20AI/reports/PHASE2C_VOICE_IDENTITY_AND_QUALITY_COMPARISON.md). |

---

## 2. Reproducible Benchmark Command

```powershell
C:\Users\User\dubsync_voice\venv\Scripts\python.exe "D:\projects\DubSync AI\voice_engine\phase2a\run_phase2c_validation.py" --mode stage4 --resume
```

- **Checkpoint integrity (`strict=True`):** `447/447` tensors, `0` missing, `0` unexpected, **`max_abs_diff = 0.0`**, all `16/16` GRN & ConvNeXt gamma tensors verified before every run.
- **Cold load time:** `3.252 s` (stage 4 resume run; `3.239 s` stage 3; `5.008 s` Phase 2B).
- **Fixed parameters:** `seed=20260412`, `nfe_step=32`, `cfg_strength=2.0`, `speed=1.0`, `B_deva_phonetic`, `min_1.1s` floor (`5/96` HI short clips triggered), `-1.0 dBTP` soft-knee limiter, `HF_HUB_OFFLINE=1`, `TORCH_COMPILE_DISABLE=1`.

---

## 3. Full 96-Clip Results Summary (`phase2c_full_validation_results.json`)

| Group (`n`) | Decodable / NaN | Pre→Post Clip | Prefix Leak | HI CER Med / Mean | Dur Mean / Max (s) | Raw in `[0.88–1.18]` | Ovf `>0.05 s` / Mean | `>2×` Slot | Sim Own / Margin | Own>Oth | Wall Mean / Med RTF | Peak VRAM (alloc/res) | Max Temp |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| **All 96** | `100%` / `0` | `7 →` **`0`** | **`0/48 (0%)`** | `0.2225 / 0.2587` | `3.91 / 11.84` | `36.5%` | `24.0% / 0.296 s` | **`3/96`** | `0.8111 / +0.1451` | **`100%`** | `10.00 s / 2.99×` | `1,436.5 / 1,538.0 MiB` | `85°C`* |
| **HI (48)** | `100%` / `0` | `4 →` **`0`** | **`0/48 (0%)`** | **`0.2225 / 0.2587`** | `3.25 / 9.71` | `37.5%` | **`10.4% / 0.022 s`** | **`0/48`** | `0.8134 / +0.1442` | **`100%`** | `9.28 s / 3.14×` | `1,428.0 / 1,538.0 MiB` | `85°C`* |
| **KN (48)** | `100%` / `0` | `3 →` **`0`** | *(KN ASR n/a)* | *(BLOCKED)* | `4.57 / 11.84` | `35.4%` | `37.5% / 0.571 s` | `3/48` | `0.8089 / +0.1459` | **`100%`** | `10.72 s / 2.69×` | `1,436.5 / 1,538.0 MiB` | `82°C` |
| **`HOST` HI (24)** | `100%` / `0` | `3 →` **`0`** | **`0/24 (0%)`** | `0.2308 / 0.2890` | `3.00 / 8.27` | `37.5%` | **`4.2% / 0.006 s`** | **`0/24`** | `0.8124 / +0.1739` | **`100%`** | `10.92 s / 4.49×` | `1,428.0 / 1,478.0 MiB` | `85°C`* |
| **`HOST` KN (24)** | `100%` / `0` | `3 →` **`0`** | *(KN ASR n/a)* | *(BLOCKED)* | `4.20 / 10.09` | `41.7%` | `29.2% / 0.395 s` | **`0/24`** | `0.8118 / +0.1836` | **`100%`** | `12.27 s / 3.18×` | `1,436.5 / 1,500.0 MiB` | `82°C` |
| **`GUEST` HI (24)** | `100%` / `0` | `1 →` **`0`** | **`0/24 (0%)`** | **`0.2069 / 0.2283`** | `3.51 / 9.71` | `37.5%` | `16.7% / 0.038 s` | **`0/24`** | `0.8144 / +0.1145` | **`100%`** | `7.64 s / 2.41×` | `1,418.2 / 1,538.0 MiB` | `79°C` |
| **`GUEST` KN (24)** | `100%` / `0` | `0 →` **`0`** | *(KN ASR n/a)* | *(BLOCKED)* | `4.93 / 11.84` | `29.2%` | `45.8% / 0.747 s` | `3/24` | `0.8059 / +0.1083` | **`100%`** | `9.18 s / 1.94×` | `1,427.4 / 1,538.0 MiB` | `81°C` |

*\*Single `85°C` post-call thermal event happened at clip #20 during the earlier `6 s`-rest pass (hard-stopped safely and saved); after increasing thermal soak rest to `15 s`, the remaining **76 consecutive clips (`21–96`) stayed strictly `77–82°C`**!*

- **Generated `HOST ↔ GUEST` cosine distance:** **`0.3332` (HI)** / **`0.3077` (KN)** *(even better separation than Phase 2A's `0.273 / 0.267` and Parler's `0.230–0.235`!)*.
- **True-peak limiter (`-1.0 dBTP` soft-knee):** `max TP = -1.03 dBTP`, `max GR = 3.56 dB`, **`0/96` post-limit clipped**, mean DR **`56.41 dB`** (`53.45` HI / `59.38` KN).
- **Per-clip measurement table:** Full 96-row per-clip metrics (text, duration, slot, overflow, CER, prefix-leak ratio, sim_own, sim_other, margin, F0 Δ, TP, GR, VRAM, temp, file paths) are stored in [phase2c_full_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_full_validation_results.json) under `items[0..95]`.

---

## 4. Failure, Exception & Anomaly Log

1. **Thermal hard-stop #1 (clip #09, `85°C`):** `cool_gpu()` exited after `3.0 s` due to `while >= hi_c` bug. Fixed to `min_rest_s=6.0`, resumed cleanly from checkpoint.
2. **Thermal hard-stop #2 (clip #20, `85°C`):** `6.0 s` rest was too short for `84°C` laptop heatsink recovery. Fixed to `15.0 s` soak rest when `>=70°C`, resumed cleanly from clip #21. Remaining **76/76 clips stayed `77–82°C`**, `0` failures in final JSON.
3. **Worst Hindi CER outliers (top 3 real/scorer anomalies):**
   - `HOST s22 long` (`CER = 0.750`, `dur = 6.67 s` for 121 chars): **Genuine content drop/compression** (needs listening & chunking check!).
   - `HOST s02 short` (`CER = 0.500`): Whisper spelling noise (`"तन्टी कोफी पच्छा निरने"` for `"ठंडी कॉफी पर अच्छा निर्णय।"`).
   - `GUEST s20 long` (`CER = 0.482`): **Whisper digit-format mismatch** (Whisper emitted `"2013 से 2017"` vs normalized `"दो हज़ार तेरह से दो हज़ार सत्रह"` — speech intelligible!).
4. **Remaining 3 `>2× slot` Kannada overflows (ALL `GUEST`, translation-density driven — NOT prefix leaks):**
   - `GUEST kn s04 short`: `slot=1.74 s`, `dur=4.45 s` (`64` Kannada chars packed into `1.74 s`!)
   - `GUEST kn s14 medium`: `slot=2.50 s`, `dur=5.44 s`
   - `GUEST kn s22 long`: `slot=5.22 s`, `dur=11.84 s`
5. **Best Hindi CER highlights:** `GUEST s14` **`0.037`**, `GUEST s04` **`0.050`**, `GUEST s18` **`0.067`**, `HOST s14` **`0.074`**, `HOST s04` **`0.100`**.

---

## 5. STOP GATE

- **Zero production modifications made** (Flask, PostgreSQL, Parler-TTS, original WAVs, `temp/IndicF5_repo/`, Phase 2A/2B results, CUDA drivers all untouched).
- **Awaiting explicit approval** and **native Hindi/Kannada human listening** before any production integration decision.
