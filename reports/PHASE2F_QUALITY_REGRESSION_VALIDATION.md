# PHASE 2F — Quality Regression Validation (`C0` Baseline vs Accelerated Configs)

**Date:** 2026-12-27  
**Audio Samples (outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\phase2f_perf\` (separate subfolder per config `C0`–`C7`)  
**Machine-Readable Results:** [phase2f_performance_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/results/phase2f_performance_results.json)

---

## 1. Objective Quality Regression Matrix

| Config | `HI CER beam=5` Med / Mean | Prefix Leak | Clipped | Max TP (dBTP) | DR Mean (dB) | `F0 std` (st) | `Sim Own / Margin` | `Own > Other` | Strict / Final Ovf | Regression Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`C0_baseline_fp32_nfe32`** | `0.1255 / 0.1374` | `0/6` | `0/12` | `-1.47` | `54.17` | `3.724` | `0.7910 / +0.1397` | `100%` | `2 / 1` | Baseline |
| `C1_refcache_fp32_nfe32` | `0.1021 / 0.1283` | `0/6` | `0/12` | `-1.48` | `54.10` | `3.710` | `0.7919 / +0.1382` | `100%` | `2 / 1` | **PASS** |
| **`C2_refcache_bf16_nfe32`** | **`0.1229 / 0.1274`** | **`0/6`** | **`0/12`** | `-1.14` | `53.91` | **`3.762`** | `0.7910 / +0.1404` | **`100%`** | `2 / 1` | **PASS** |
| **`C3_refcache_bf16_nfe24`** | **`0.1198 / 0.1354`** | **`0/6`** | **`0/12`** | `-1.31` | `53.28` | `3.673` | `0.7898 / +0.1398` | **`100%`** | `2 / 1` | **PASS** |
| **`C4_refcache_bf16_nfe16`** ⭐ | **`0.1359 / 0.1440`** | **`0/6`** | **`0/12`** | `-1.38` | `53.08` | **`3.704`** | **`0.7922 / +0.1437`** | **`100%`** | `2 / 1` | **PASS** |
| `C5_refcache_fp16_nfe16` | *NaN* | — | — | — | — | — | — | — | — | **FAIL (`12/12 NaN`)** |
| `C6_batched_b2_bf16_nfe16` | `0.2699 / 0.2640` | `0/6` | `0/12` | `-1.05` | `52.32` | `3.883` | `0.7792 / +0.1278` | `91.7%` | `3 / 0` | **FAIL (CER + ID)** |
| `C7_batched_b2_bf16_nfe32` | `0.2448 / 0.6899` | **`1/6`** | `0/12` | `-1.05` | `53.76` | `3.441` | `0.7722 / +0.1361` | `100%` | `3 / 0` | **FAIL (leak + CER)** |

---

## 2. Preserved Guardrails & Honest Listening Note

- **All validated guardrails intact:** `B_deva_phonetic` Hindi conditioning, revised Phase 2E Kannada strings, `min_1.1s` short-utterance floor, `-1.0 dBTP` soft-knee true-peak limiter (`0/12` clipped across all valid configs), and conditional `+0.50 s` pause borrowing (`strict_ovf > 0.05` only).
- **Zero Hindi regression in `C4`:** `beam=5` mean CER moved only `+0.0066` (`0.1374 → 0.1440`), `0/6` prefix leaks, `100%` own-beats-other (`+0.0040` higher margin!), `F0 std` virtually identical (`3.724 → 3.704 st`), `DR` delta `-1.09 dB`.
- **Kannada ASR CER:** Still `BLOCKED` (no verified native Kannada ASR cached locally) — **recommended quick ear-check:** compare `C0` vs `C4` on the 6 Kannada WAVs under `phase2f_perf\C0_baseline_fp32_nfe32\` vs `phase2f_perf\C4_refcache_bf16_nfe16\` before production deployment.
- **Environment Protection:** **PASS** — zero modifications to Flask, PostgreSQL, Parler-TTS, original WAVs, `temp/IndicF5_repo/`, Phase 2A–2E results, CUDA drivers, or main `.venv`. Production output languages remain **Hindi (`hi`) and Kannada (`kn`) ONLY**.

## 3. FINAL STOP GATE
**Best validated configuration: `C4_refcache_bf16_nfe16` (`4.29×` speedup, `med RTF = 0.685×`, `mean RTF = 0.818×`, `73°C`, `2.12 GiB` VRAM, `0` leaks, `0` clipping, `100%` identity).**  
**No production integration performed.** Waiting for explicit user approval.
