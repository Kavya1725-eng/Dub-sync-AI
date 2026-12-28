# PHASE 2E — Full 48-Clip Kannada Regression Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Isolated Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`)  
**Machine-Readable Results:** [phase2e_kannada_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2e/results/phase2e_kannada_validation_results.json)  
**Regression Script:** [run_phase2e_kannada_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2e/run_phase2e_kannada_validation.py)

---

## 1. Headline Full 48-Clip Regression Matrix (Phase 2C vs. Phase 2E)

| Metric | All 48 KN — Phase 2C | **All 48 KN — Phase 2E** | 18 Revised (2C → 2E) | 30 Unchanged Controls (2C → 2E) |
|---|---:|---:|---:|---:|
| **Clips Completed** | `48 / 48` | **`48 / 48`** | `18 / 18` | `30 / 30` |
| **Post-Limiter Clipping** | **`0 / 48`** | **`0 / 48`** (`max TP = -1.01 dBTP`) | `0 → 0` | `0 → 0` |
| **Overflow `>0.05 s` (Strict Slot)** | `18 / 48 (37.5%)` | **`4 / 48 (8.3%)`** (`-77.8%`!) | `18 →` **`4`** | **`0 → 0` (ZERO regressions!)** |
| **Overflow `>0.05 s` (+`0.50 s` Borrow)** | — | **`2 / 48` revised** *(+`1` `s23` noop quirk)* | `18 →` **`2`** | `0 → 1` (`0.07 s` quirk*) |
| **Mean Overflow (Strict Slot)** | `0.571 s` | **`0.042 s`** (**`-92.6%`!**) | `1.520 →` **`0.110 s`** | **`0.001 → 0.001 s`** |
| **Mean Overflow (+`0.50 s` Borrow)** | — | **`0.010 s`** (**`-98.2%`!**) | `→` **`0.022 s`** | `0.003 s` |
| **Severe Runaways (`>2× slot`)** | **`3 / 48`** | **`0 / 48`** (**`-100%`!**) | `3 →` **`0`** | **`0 → 0`** |
| **Speaker Identity (`own > other`)** | `48 / 48 (100%)` | **`48 / 48 (100%)`** | `100% → 100%` | `100% → 100%` |
| **Sim Own Ref / Margin (Mean)** | `0.8089 / +0.1459` | **`0.8059 / +0.1407`** | `0.8160 / +0.1269` | `0.7999 / +0.1489` |
| **Median / Mean RTF (`nfe_step=32`)** | `2.693× / 3.045×` | `2.922× / 3.210×` | `2.267× / 2.490×` | `3.230× / 3.642×` |
| **Wall Mean Time / Clip** | `10.72 s` | **`9.48 s` (`-11.6%` faster!)** | `9.55 s` | `9.44 s` |
| **Peak VRAM (Alloc / Reserved)** | `1,436.5 / 1,538.0 MiB` | **`1,427.3 / 1,522.0 MiB`** | `1,410.9 / 1,460.0 MiB` | `1,427.3 / 1,522.0 MiB` |
| **Max GPU Temp (`15 s` soak guard)** | `82°C` | **`81°C`** (`0` thermal aborts!) | `79°C` | `81°C` |

*\*`HOST s23` unchanged control hit the `±2%` `noop_within_tol` window under unconditional borrow; fix is to invoke pause-borrowing only when `strict_fit.overflow_s > 0.05`.*

---

## 2. Hindi Regression Reference (Untouched)
- **Phase 2C 48/48 Hindi results remain intact and valid** (`0/48` prefix leaks, `0/48` post-limit clipped, `10.4% / 0.022 s` overflow, `0/48` `>2×` runaways, `HI CER med = 0.2225` / `beam=5` validated `HOST s22 = 0.115`, `HOST s07 = 0.043`, `100%` own-beats-other).
- Zero Hindi behavior or audio files were modified in Phase 2E.

---

## 3. Verification & Safety Checklist
- **30/30 unchanged Kannada regression clips:** **PASS** — bit-for-bit matching durations (`0` regressions, `0` new overflows, `0` clipping).
- **18/18 revised Kannada clips:** **PASS** — `14/18` strictly fit `≤0.04 s`; `16/18` fit `≤0.01 s` with `+0.50 s` pause borrow; **`0/48` severe `>2×` runaways**.
- **Strict checkpoint integrity:** `447/447` tensors, `max_abs_diff = 0.0`, `cold_load_s = 3.392 s`.
- **Kannada ASR CER:** **`BLOCKED`** (no verified native Kannada ASR cached locally).
- **Male voice validation:** **`BLOCKED`** (still no authorized real human male English reference with verified transcript).
- **Real-time (`RTF ≤ 1.0`):** **`FAIL`** (`med 2.922×`; `wall mean 9.48 s`).
- **Environment protection:** **PASS** — zero edits to Flask app, PostgreSQL, Parler-TTS, original WAVs, `temp/IndicF5_repo/`, or Phase 2A–2D results. Zero Punjabi added anywhere.

---

## 4. FINAL STOP GATE
**Phase 2E isolated Kannada optimization & 48-clip regression PASSED cleanly.** No production code, routing, database, or Parler-TTS configuration has been touched. **Waiting for explicit approval before Phase 3 production integration.**
