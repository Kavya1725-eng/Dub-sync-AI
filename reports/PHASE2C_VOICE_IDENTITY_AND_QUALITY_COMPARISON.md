# PHASE 2C — Voice Identity, Quality & Cross-Phase Comparison (`2A → 2B → 2C`)

**Date:** 2026-12-27  
**Machine-Readable Evidence:** [indicf5_voice_preservation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_voice_preservation_results.json) · [phase2b_reference_conditioning_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2b_reference_conditioning_results.json) · [phase2c_full_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_full_validation_results.json)

---

## 1. Cross-Phase Comparison Matrix (Measured Data Only)

| Metric | Phase 2A (`A_en_exact`, n=96) | Phase 2B (`B_deva_phonetic`, n=10)* | **Phase 2C (`B_deva_phonetic` + `min_1.1s` + `-1.0 dBTP`, n=96)** | `Indic Parler-TTS` Interim Baseline *(no cloning)* |
|---|---:|---:|---:|---:|
| **English Prefix Leakage (HI)** | **`34/48 (70.8%)`** ❌ | **`0/6 (0.0%)`** ✅ | **`0 / 48 (0.0%)`** ✅ | N/A (`0%`) |
| **Hindi CER Med / Mean** *(Whisper `small`)* | `0.603–0.743` / `0.657–0.801` | `0.212 / 0.236` | **`0.2225 / 0.2587`** (`GUEST: 0.207/0.228`) | **`0.080–0.096`** (`Aman`/`Rani`) |
| **Kannada ASR CER** | *BLOCKED* | *BLOCKED* | *BLOCKED (no native KN ASR cached)* | *BLOCKED* |
| **Clipping (Post-Limiter)** | **`26/96 (27.1%)`** ❌ | **`0/10 (0.0%)`** | **`0 / 96 (0.0%)`** *(7 pre-limit → 0; max `-1.03 dBTP`)* | **`0 / 222 (0.0%)`** |
| **Dynamic Range (Mean dB)** | `50.53` | `66.72` | **`56.41`** (`53.45` HI / `59.38` KN) | `42.6–46.1` HI / `38.1` KN |
| **Short-Utt `seg00` `"एक बड़ी गलती"`** | Leak (`GUEST=0.900`) | Truncated (`0.67–0.80 s`) | **Fixed (`1.09–1.10 s`; `HOST=0.200`, `GUEST=0.100`)** | Clean |
| **HI Overflow `>0.05 s` / Mean** | `85.4% / 2.29 s` | — | **`10.4% / 0.022 s`** (`HOST: 4.2% / 0.006 s`!) | `54.2% / 0.22 s` |
| **KN Overflow `>0.05 s` / Mean** | `97.9% / 5.10 s` | — | **`37.5% / 0.571 s`** (`HOST: 29.2% / 0.395 s`) | `79.2% / 1.31 s` |
| **Severe Runaways (`>2× slot`)** | **`59 / 96 (61.5%)`** (`27.72 s`) | `0/10` | **`3 / 96 (3.1%)`** (`11.84 s`, `0` HI, `0` HOST) | `0 / 48` |
| **Resemblyzer Sim Own / Margin** | `0.843 / +0.149` *(inflated!)* | `0.768 / +0.140` | **`0.8111 / +0.1451`** (`100%` `96/96` own>other!) | Not supported |
| **`HOST ↔ GUEST` Gen Cosine Dist** | `0.273` HI / `0.267` KN | — | **`0.3332` HI / `0.3077` KN** | `0.230–0.235` (same-gender) |
| **Median RTF (`nfe_step=32`)** | `2.209×` *(inflated dur!)* | `3.492×` | **`2.986×`** (`HI 3.14×`, `KN 2.69×`, **`GUEST KN 1.94×`**) | `2.90–3.10×` |
| **Real-Time (`RTF <= 1.0`)?** | **NO** | **NO** | **NO** | **NO** |
| **Peak VRAM (Alloc / Reserved)** | `1,484.2 / 1,606.0 MiB` | `1,406.3 MiB` | **`1,436.5 / 1,538.0 MiB`** | `2,280–2,792 MiB` |
| **Max GPU Temp (Steady State)** | `87°C` | `87°C` | **`79–82°C`** *(1 pre-fix `85°C` stop at #20)* | `57°C` |

*\*Methodology comparison note: Phase 2B had `n=10` (short+medium subset, no long clips), so its mean DR and RTF are NOT directly identical-denominator comparisons against `n=96` Phase 2A and Phase 2C. Phase 2A `RTF` appeared lower (`2.21×`) only because the UTF-8 byte bug stretched audio `2.3–3.4×` longer while fixed per-call ref-encoding overhead stayed constant. Phase 2A `Resemblyzer` similarity was inflated by leaked English reference tail audio.*

---

## 2. Honest Limitations & Blockers Remaining

1. **Male Voice Validation: `BLOCKED`** — No authorized real human male-presenting English speaker recording with a verified transcript exists in the workspace. Female-speaker results (`HOST` + `GUEST`) cannot be extrapolated to male voices without testing.
2. **Kannada Automated ASR CER: `BLOCKED`** — No native Kannada ASR model is cached locally; `faster-whisper small` outputs Devanagari for Kannada. Native Kannada human listening (or an Indic ASR like `IndicConformer`) is mandatory.
3. **Human Listening Evaluation (MOS / ABX): `NOT TESTED`** — No fabricated MOS scores reported. Cross-lingual `Resemblyzer` similarity (`0.8111`, `100%` own-beats-other) is an **imperfect English-biased proxy**, NOT proof of identical human perception.
4. **Emotion & Dynamic Prosody Steering:** `IndicF5` has **no explicit emotion knob** (mirrors reference prosody only). `Indic Parler-TTS` retains a clear advantage when per-utterance emotion prompts (`calm`, `warm`, `energetic`) are needed.
5. **Real-Time Target (`RTF <= 1.0`): `FAIL`** — `nfe_step=32` median RTF is `2.986×` (`1.94×` `GUEST KN`); earlier `nfe_step=16` probe reached `1.28–1.29×` (unverified perceptually).
6. **Occasional Long-Utterance Content Drop:** `HOST HI s22` (`CER = 0.750`, `6.67 s` for 121 chars) dropped content and requires human listening / chunking investigation.

---

## 3. Recommendation (STOP GATE — Zero Production Changes)

- **Technical verdict:** Phase 2C **proves** that **`B_deva_phonetic` + `min_1.1s` floor + `-1.0 dBTP` soft-knee limiter** transforms `IndicF5` from broken (`70.8%` leak, `27.1%` clipped, `61.5%` severe runaways, `CER 0.60–0.74`) into a **strong, leak-free (`0%`), clip-free (`0%`), low-VRAM (`1.5 GiB`) female voice-cloning engine** with **dramatically better timing fit (`HI overflow: 10.4% / 0.022 s`)** and **higher speaker separation (`0.333 HI / 0.308 KN`)** than `Parler-TTS`.
- **Production verdict:** **DO NOT integrate into Flask or replace `Parler-TTS` yet.** Complete: (1) blind native Hindi & Kannada human listening (`LISTENING_SHEET_HINDI_PHASE2C.md`, `LISTENING_SHEET_KANNADA_PHASE2C.md`), (2) authorized male human English reference validation, (3) `HOST s22` long-clip inspection, and (4) explicit user approval.
- **Production output languages remain Hindi (`hi`) and Kannada (`kn`) ONLY.** Zero Punjabi in production.
