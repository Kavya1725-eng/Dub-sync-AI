# DubSync AI — Phase 6: Model & Configuration Comparison

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Live Comparison JSON:** [phase6_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase6_validation_results.json)  
**Phase 2F 12-Clip Benchmark JSON:** [phase2f_performance_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/results/phase2f_performance_results.json)  
**Prior Parler Comparison:** [PHASE2A_INDICF5_PARLER_FINAL_COMPARISON.md](file:///d:/projects/DubSync%20AI/reports/PHASE2A_INDICF5_PARLER_FINAL_COMPARISON.md)  
**Prohibited Configs Excluded:** `C5` (`FP16`, `12/12 NaN/Inf`), `C6`/`C7` (`batch=2`, leak + CER degradation), Punjabi (`pa`).

> [!IMPORTANT]
> Subjective human listening scores (MOS, perceived naturalness, Kannada pronunciation, voice-identity likeness) remain **`NOT VERIFIED` (`PENDING`)**. Automated proxy metrics below are **not** substitutes for human ears.

---

## 1. Live Full-Pipeline Comparison (`10.17 s` Short Clip, `fast` Profile, `INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=false`)

All 6 runs executed serially on `NVIDIA GeForce RTX 3050 6GB Laptop GPU` with the persistent Phase 2H worker (`rev=fb652a96e5`, `exit=0`), Phase 4 `7 → 3` sentence merge + `"Correct." → "ಸರಿ."` guard, and Phase 5 G2P (`100.0%` dict coverage) + non-destructive overlap resolution.

| Profile (`IndicF5`) | Lang | Config Used | `indicf5` / FB | TTS Stage (s) | **Iso TTS RTF Mean (Range)** | Full Wall (s) / RTF | Residual Overlap | MAE (ms) | A/V Drift | Clipped | Peak Temp / VRAM |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`balanced` (`C4`)** | `hi` | `C4_refcache_bf16_nfe16` | `3 / 0` | **`7.653`** | **`0.5278×`** (`0.3924–0.6180`) | `33.96 / 3.339×`* | **`0.000 s`** | `199.7` | `0.0 s` | `0` | `53°C / 1,842 MiB` |
| **`balanced` (`C4`)** | `kn` | `C4_refcache_bf16_nfe16` | `3 / 0` | **`5.400`** | **`0.4215×`** (`0.3624–0.5195`) | **`16.65 / 1.637×`** | **`0.000 s`** | `605.7` | `0.0 s` | `0` | `60°C / 1,842 MiB` |
| **`high` (`C3`)** | `hi` | `C3_refcache_bf16_nfe24` | `3 / 0` | `12.929` | `0.6986×` (`0.5311–0.9842`) | `24.44 / 2.403×` | **`0.000 s`** | `199.7` | `0.0 s` | `0` | `61°C / 1,842 MiB` |
| **`high` (`C3`)** | `kn` | `C3_refcache_bf16_nfe24` | `3 / 0` | `18.193` | `0.6767×` (`0.5412–0.8715`) | `30.36 / 2.985×` | **`0.000 s`** | `605.7` | `0.0 s` | `0` | `61°C / 1,842 MiB` |
| **`max_quality` (`C2`)** | `hi` | `C2_refcache_bf16_nfe32` | `3 / 0` | `20.426` | `0.9332×` (`0.6974–1.2770`) | `32.28 / 3.174×` | **`0.000 s`** | `199.7` | `0.0 s` | `0` | `61°C / 1,842 MiB` |
| **`max_quality` (`C2`)** | `kn` | `C2_refcache_bf16_nfe32` | `3 / 0` | `20.297` | `0.8710×` (`0.7075–1.1135`) | `31.50 / 3.097×` | **`0.000 s`** | `605.7` | `0.0 s` | `0` | `62°C / 1,842 MiB` |

*\*`balanced/hi` paid the one-time cold NLLB-200 CUDA load inside its `33.96 s` wall time; comparing Stage 7 TTS duration (`7.65 s` HI / `5.40 s` KN) isolates true synthesis cost (`C4` is `2.67×–3.76×` faster than `C2` on the live clip!).*

---

## 2. Historical 12-Clip Phase 2F Matrix + Fallback Baselines

| Config / Engine | Voice Cloning? | Wall 12 Clips (s) | **HI CER Proxy** *(Whisper beam=5)* | Own-Beats-Other / Sim / Margin | DR Mean (dB) | Clipped / `NaN` | Iso RTF Med / Mean | Peak VRAM / Temp | Human Listening |
|---|---|---:|---:|---|---:|---:|---|---|---|
| **`IndicF5 C4` (`bf16, nfe=16`)** | **Yes** | **`26.89`** (`4.29×`) | `0.1440` mean (`0.1359` med) | **`100%` / `0.7922` / `+0.1437`** | `53.08` | `0 / 0` | **`0.685× / 0.818×`** | `2,168 MiB / 73°C` | `NOT VERIFIED` |
| **`IndicF5 C3` (`bf16, nfe=24`)** | **Yes** | `38.65` (`2.99×`) | `0.1354` mean (`0.1198` med) | `100%` / `0.7898` / `+0.1398` | `53.28` | `0 / 0` | `0.988× / 1.174×` | `2,168 MiB / 74°C` | `NOT VERIFIED` |
| **`IndicF5 C2` (`bf16, nfe=32`)** | **Yes** | `50.63` (`2.28×`) | **`0.1274`** mean (`0.1229` med) | `100%` / `0.7910` / `+0.1404` | **`53.91`** | `0 / 0` | `1.292× / 1.538×` | `2,168 MiB / 75°C` | `NOT VERIFIED` |
| **`Indic Parler-TTS` `bf16`** *(Phase 0/2A fallback)* | **No** (4 preset voices) | *(48-clip set)* | **`0.080–0.096`** (`Aman`/`Rani`) | N/A (fixed voices) | `44.1 kHz` | `0` / `0` | `2.90–3.10×` (`103–113 s` load) | `2.28–2.79 GiB` | `NOT VERIFIED` |
| **`indic_tts` / `Edge-TTS`** *(Phase 0/first render)* | **No** (cloud preset) | *(10.17 s: `6.21 s` HI / `20.06 s` KN)* | `0.097` raw / `0.149` fit | N/A (cloud voices) | `16 kHz` | `0` / `0` | `0.63–0.73×` (cloud) | `0 MiB` GPU | `NOT VERIFIED` |

*(Note: `Indic Parler-TTS` and `indic_tts` use **text/preset voices**, NOT zero-shot reference cloning, so direct speaker-similarity comparison against `IndicF5` is invalid.)*

---

## 3. Observed Failure Rate
- **Live Phase 6 (`C4`, `C3`, `C2` × `HI`, `KN`):** **`0/6` failures (`0.0%`)**, **`0/18` fallback segments**, **`0` clipped samples**, **`0.0 s` A/V drift**, **`0.000 s` residual overlaps**.
- **Phase 2F (`C4`, `C3`, `C2` × 12 clips each):** **`0/36` `NaN/Inf`**, **`0/36` HI prefix leaks**, **`0/36` clipped** (vs **`12/12` `NaN/Inf`** in rejected `C5 FP16`).
