# PHASE 2B — Cross-Lingual Human Voice Preservation Assessment (`IndicF5` Fixed vs `Parler-TTS`)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Sample WAVs (outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\phase2b_ref_leak\` (`A_en_exact`, `B_deva_phonetic`, `C_knda_phonetic`, `D_en_char_dur` — paired `*_gain.wav` vs `*_limited.wav`)  
**Machine-Readable Results:** [phase2b_reference_conditioning_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2b_reference_conditioning_results.json)

---

## 1. Key Answer: Can `IndicF5` Preserve Original English Speaker Identity in HI & KN Without Leaking English?

**YES — with the Phase 2B Devanagari phonetic `ref_text` fix (`B_deva_phonetic`) + `-1.0 dBTP` soft-knee limiter — BUT NOT YET verified for production until 3 remaining gaps are closed.**

| Evidence Metric | `A_en_exact` *(broken)* | **`B_deva_phonetic` *(fixed)*** | `D_en_char_dur` *(UTF-8 fix only)* | `Indic Parler-TTS` *(no cloning)* |
|---|---:|---:|---:|---:|
| **English Prefix Leakage (HI)** | **`83.3%` (`5/6`)** ❌ | **`0.0%` (`0/6`)** ✅ | **`0.0%` (`0/6`)** ✅ | N/A (`0%`) |
| **Hindi CER Med / Mean** *(Whisper `small` proxy)* | `0.550 / 0.501` ❌ | **`0.212 / 0.236`** ⚠️ | `0.252 / 0.304` | **`0.080–0.096`** (`Aman`/`Rani`) ✅ |
| **Sim to OWN Original EN Ref** *(proxy only)* | `0.8362` *(inflated by leak!)* | **`0.7678`** (`0.83–0.85` on medium clips!) | `0.7423` | **Not supported** |
| **Speaker Margin (Own − Other EN Ref)** | `+0.1367` *(inflated)* | **`+0.1402`** *(higher even without leak!)* | `+0.1187` | N/A |
| **Peak Clipping (`-1.0 dBTP` limiter)** | `2/10 → 0/10` | `1/10 →` **`0/10`** (`ΔDR = -0.01 dB`) | `1/10 → 0/10` | **`0/222`** |
| **Emotion / Style Control** | Indirect only | Indirect only (**no emotion knob**) | Indirect only | **Explicit (`calm→energetic`)** ✅ |
| **Male Human EN Ref Verified?** | **NO** | **NO** | **NO** | Yes (`Aman`, `Rohit`, `Suresh`, `Chetan`) |
| **Warm RTF (medium clip, `nfe=32`)** | `1.58–2.88×` | **`2.11–3.40×`** *(~`1.28×` at `nfe=16`)* | `2.25–3.72×` | `2.90–3.10×` |
| **Peak VRAM (6 GB GPU)** | `1.39 GiB` | **`1.37 GiB`** | `1.37 GiB` | `2.28–2.79 GiB` |

> [!WARNING]
> **Cross-Lingual Proxy & Honesty Disclosure:**  
> `Resemblyzer` embeddings are trained primarily on English; `0.7678` (overall) and `0.833–0.847` (medium `seg08`) are **encouraging proxies — NOT proof of 100% human-identical voice cloning.** Blind native Hindi & Kannada human listening is mandatory before claiming real-world similarity.

---

## 2. Why `B_deva_phonetic` Beat `D_en_char_dur` AND `C_knda_phonetic`

1. **Zero leak (`0/6`):** Fixing the 3× UTF-8 byte bug **alone** (`D_en_char_dur`) eliminated prefix leakage — **proving UTF-8 byte miscalculation caused the runaway + tail leak!**
2. **Better cross-lingual identity margin (`+0.1402` vs `+0.1187`):** Rendering the spoken English phonetically in **Devanagari** (`B_deva_phonetic`) gave the Indic-trained acoustic encoder better alignment with the English reference audio than raw Latin script (`D_en_char_dur`).
3. **Better Hindi accuracy (`0.2364` mean CER vs `0.2734` `C` / `0.3041` `D`)** and **cleanest dynamic range (`66.72 dB`)**.
4. **Even stronger on medium-length sentences (`seg08`):** `HOST` reached `sim=0.833`, `CER=0.114`, `dur=3.13 s` (slot `3.68 s`); `GUEST` reached `sim=0.847`, `CER=0.182`, `dur=3.67 s` (slot `3.68 s`).
5. **Remaining limitation — Emotion & Short Clips:**
   - No explicit emotion steering per utterance (`IndicF5` mirrors reference prosody only).
   - Very short utterances (`<15 chars`, like `seg00`) compressed to `0.60–0.80 s` and dropped initial `"एक"` — needs a **minimum duration floor** (`>=1.0–1.1 s`).
   - Kannada pronunciation (`kn seg00/seg08`) still requires **native Kannada human listening** (automated Whisper `small` CER is invalid for Kannada).

---

## 3. Updated Phase 2B Decision (No Production Integration Yet)

- **Status:** **`B_deva_phonetic` + `-1.0 dBTP` soft-knee limiter** **UNBLOCKS `IndicF5` technically** for further full-scale **96-clip validation** — **it is NO LONGER rejected for English prefix leakage!**
- **Do NOT integrate into the production Flask website yet.** Remaining validation gates before production approval:
  1. Add a **minimum duration floor** for short utterances (`<20 chars`) so onsets like `"एक"` are not dropped.
  2. Run a **full 96-clip Phase 2C re-benchmark** using `B_deva_phonetic` (plus `C_knda_phonetic` if testing Kannada-specific optimality) + `-1.0 dBTP` soft-knee limiter + `nfe_step=16` vs `32` quality check.
  3. Add **at least 1–2 authorized real human male-presenting English references** with verified transcripts.
  4. Complete **blind native Hindi & Kannada human listening** (`B_deva_phonetic` vs `Parler-TTS` vs English source refs) — especially checking Kannada pronunciation and perceived speaker match.
  5. Keep **`Indic Parler-TTS` + Phase 2A preprocessing** as the **interim baseline** (still superior for explicit emotion control, verified low HI CER `0.080–0.096`, and male/female catalogue coverage today).
  6. **Punjabi policy enforced:** Zero Punjabi added to production or the website voice registry.
