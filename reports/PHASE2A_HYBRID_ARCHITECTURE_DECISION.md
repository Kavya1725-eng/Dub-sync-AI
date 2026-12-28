# PHASE 2A — Hybrid TTS Architecture Decision Document (Updated Post-IndicF5 Benchmark)

**Date:** 2026-12-27 *(Updated after full 96-clip `ai4bharat/IndicF5` English-reference benchmark + `PA_CONTROL` + `nfe_step=16` probe)*  
**Decision Status:** **`Indic Parler-TTS` PRIMARY BASELINE** (+ preprocessing + optional `Edge-TTS` Fast Mode) — **`IndicF5` remains GATED (NOT yet approved for EN→HI/KN voice cloning)**

---

## 1. Decision Summary

| Architecture Option | Verdict (2026-12-27) | Evidence |
|---|---|---|
| **Option 1: `Indic Parler-TTS` primary (`Aman`/`Rani` HI, `Suresh`/`Anu` KN) + Phase 2A preprocessing + `Edge-TTS` Fast Mode fallback** | **✅ APPROVED INTERIM BASELINE** *(pending human MOS)* | Verified `222/222` clips, `44.1 kHz`, `0` clipping, `0.080–0.096` HI CER, explicit emotion (`calm→energetic`) & KN rate (`11/11`) control, `2.28–2.79 GiB` VRAM, Apache-2.0 |
| **Option 2: Hybrid `Indic Parler-TTS` + `IndicF5` (speaker-locked routing, serialized VRAM)** | **⏳ CONDITIONAL — BLOCKED ON 3 FIXES** | `IndicF5` beat Parler on load (`7.5 s` vs `103 s`), VRAM (`1.57 GiB`, `0.0 MiB` drift), and `nfe=16` speed (`1.28×` vs `3.0×`), **BUT** raw EN-ref caused **`58–83%` English-tail leakage (`CER=0.60–0.74`)**, **`59/96` `>2×` duration runaways**, and **`27.1%` clipping** |
| **Option 3: Raw EN-ref `IndicF5` standalone for EN→HI/KN voice cloning** | **❌ REJECTED** | Cannot align English Latin `ref_text` reliably (`seg08` leaked `"Dr. Sana Sajan"` / `"it's just every day"` into Hindi/Kannada speech). Fixing this is mandatory before any EN→HI/KN cloning rollout |
| **Option 4: Dynamic per-segment engine switching** | **❌ REJECTED** | Breaks speaker identity, room acoustics, and bandwidth (`44.1 kHz` vs `24 kHz` vs `16 kHz`) mid-dialogue |

---

## 2. Hard Engineering Gates Before Enabling `IndicF5` in Hybrid Mode

1. **Eliminate English-`ref_text` Leakage:** Test and validate **either** (a) Devanagari/Kannada **phonetic transliteration of English `ref_text`**, or (b) **consented native-script HI/KN speaker references** (`5–10 s` clean `24/48 kHz` single-speaker WAV + human-verified transcript). Require **`0%` prefix leakage** and HI CER **`≤ 0.15`** across all 24 sentences.
2. **Add Peak Limiter (`-1.0 dBTP`):** Fixes the measured **`26/96` (`27.1%`)** raw clipping defect caused by IndicF5's RMS normalization (`target_rms=0.1`).
3. **Mandatory Reference Purity & Transcript Gate:** Enforce automated **single-speaker purity check** (sliding-window embedding) + **ASR transcript match check** before using any extracted video clip as a voice reference (prevents the `speaker_00` intro & `speaker_01` turn-switch + mismatched `.txt` bugs found in Phase 1!).
4. **Add Real Male Source Speaker Benchmarks:** Test authorized male human speakers (EN→HI/KN) — currently untested.
5. **Blind Native Human Listening (HI + KN):** Minimum 3 native HI + 3 native KN listeners rating `LISTENING_SHEET_HINDI_PHASE2A.md` & `LISTENING_SHEET_KANNADA_PHASE2A.md` (including `nfe_step=16` vs `32`).
6. **VRAM Serialization & Speaker-Level Locking:** Never co-load Parler (`2.79 GiB`) + IndicF5 (`1.57 GiB`) concurrently. Group jobs by engine per video, keep one engine + one speaker ref locked per `SPEAKER_XX`, and master both `44.1 kHz` / `24 kHz` outputs to `48 kHz`, `-16 LUFS / -1.5 dBTP`.
7. **Thermal Pacing Note:** Add brief cool-down / monitoring on laptop GPUs (`87°C` sustained during 96 sequential IndicF5 calls).

---

## 3. Exact Artifacts Created in This Phase (Zero App Files Modified)

- **Checkpoint Verification:** [PHASE2A_INDICF5_CHECKPOINT_VERIFICATION.md](file:///d:/projects/DubSync%20AI/reports/PHASE2A_INDICF5_CHECKPOINT_VERIFICATION.md) · [indicf5_checkpoint_verification.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_checkpoint_verification.json)
- **Full Benchmark & Comparison:** [PHASE2A_INDICF5_FULL_BENCHMARK.md](file:///d:/projects/DubSync%20AI/reports/PHASE2A_INDICF5_FULL_BENCHMARK.md) · [PHASE2A_INDICF5_PARLER_FINAL_COMPARISON.md](file:///d:/projects/DubSync%20AI/reports/PHASE2A_INDICF5_PARLER_FINAL_COMPARISON.md) · [indicf5_full_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_full_results.json) · [indicf5_voice_preservation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_voice_preservation_results.json) · [speaker_profiles_phase2a.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/speaker_profiles_phase2a.json)
- **Benchmark Script:** [run_voice_preservation_benchmark.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/run_voice_preservation_benchmark.py)
- **Listening Sheets:** [LISTENING_SHEET_HINDI_PHASE2A.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/LISTENING_SHEET_HINDI_PHASE2A.md) · [LISTENING_SHEET_KANNADA_PHASE2A.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/LISTENING_SHEET_KANNADA_PHASE2A.md)
- **Audio Samples (outside OneDrive):** `C:\Users\User\dubsync_voice\work\refs_derived\` and `C:\Users\User\dubsync_voice\work\audio\indicf5_voice_pres\`
