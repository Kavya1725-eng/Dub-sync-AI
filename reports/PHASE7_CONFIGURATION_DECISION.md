# DubSync AI — Phase 7: Configuration Decision & Human Review Sheet

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Default Flag Status:** `DUBSYNC_INDICF5_ENABLED=false` *(preserved in [config.py](file:///d:/projects/DubSync%20AI/config.py#L114) — awaiting explicit approval)*  
**Subjective Human Quality Status:** **`UNVERIFIED (PENDING)`** — *no fabricated MOS or human listening scores*

---

## 1. Decision Summary

- **Recommended Default Candidate (after human listening approval):** **`IndicF5 C4` (`balanced`, `BF16 + NFE16`)**
- **Optional Step-Up Profiles (already supported via `INDICF5_QUALITY_PROFILE`):**
  - **`high` (`C3`, `BF16 + NFE24`)** — middle step count
  - **`max_quality` (`C2`, `BF16 + NFE32`)** — maximum diffusion steps, lowest `HI CER` proxy (`0.1274`)
- **Non-Cloning Fallback:** **`Indic Parler-TTS`** (when no clean speaker reference exists or explicit preset voices are requested)

---

## 2. Side-by-Side Comparison (`Phase 6` Measured Live Runs — HI & KN)

| Profile | Lang | Audio Output (`C:\Users\User\dubsync_voice\work\phase6_validation\`) | `indicf5` / FB | Iso TTS RTF Mean | Full Wall (s) | Residual Ovf | A/V Drift | Clipped | Peak Temp | Human Rating |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`balanced` (`C4`)** | `hi` | `p6_balanced_hi_10s.mp4` (`389,218 B`) | `3 / 0` | **`0.5278×`** | `33.96`* | `0.000 s` | `0.0 s` | `0` | `53°C` | `UNVERIFIED` |
| **`high` (`C3`)** | `hi` | `p6_high_hi_10s.mp4` (`390,360 B`) | `3 / 0` | `0.6986×` | `24.44` | `0.000 s` | `0.0 s` | `0` | `61°C` | `UNVERIFIED` |
| **`max_quality` (`C2`)** | `hi` | `p6_max_quality_hi_10s.mp4` (`389,246 B`) | `3 / 0` | `0.9332×` | `32.28` | `0.000 s` | `0.0 s` | `0` | `61°C` | `UNVERIFIED` |
| **`balanced` (`C4`)** | `kn` | `p6_balanced_kn_10s.mp4` (`389,477 B`) | `3 / 0` | **`0.4215×`** | **`16.65`** | `0.000 s` | `0.0 s` | `0` | `60°C` | `UNVERIFIED` |
| **`high` (`C3`)** | `kn` | `p6_high_kn_10s.mp4` (`388,582 B`) | `3 / 0` | `0.6767×` | `30.36` | `0.000 s` | `0.0 s` | `0` | `61°C` | `UNVERIFIED` |
| **`max_quality` (`C2`)** | `kn` | `p6_max_quality_kn_10s.mp4` (`389,373 B`) | `3 / 0` | `0.8710×` | `31.50` | `0.000 s` | `0.0 s` | `0` | `62°C` | `UNVERIFIED` |

*\*Includes one-time cold NLLB-200 CUDA load.*

---

## 3. Human Listening Comparison Table (To Be Completed by Listener)

| Language | Preferred (`C4` / `C3` / `C2`) | Pronunciation Notes | Speaker Identity Notes | Timing / Lip-Sync Notes | Artefacts / Missing Words |
|---|---|---|---|---|---|
| **Hindi (`hi`)** | `PENDING` | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` |
| **Kannada (`kn`)** | `PENDING` | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` |

*(Also see [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) for the 6-pair `C0` vs `C4` Kannada blind sheet.)*
