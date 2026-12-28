# PHASE 2A — Final Comparison: `ai4bharat/IndicF5` vs `Indic Parler-TTS` (vs `Edge-TTS` Baseline)

**Date:** 2026-12-27  
**Corpus:** Identical 48 Phase 0 sentences (`24 HI + 24 KN` from [eval_set.json](file:///d:/projects/DubSync%20AI/voice_engine/phase0/eval_set.json))  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` VRAM)  

> [!IMPORTANT]
> **Conditioning-Mechanism Fairness Warning:**  
> `Indic Parler-TTS` uses **text-description conditioning** (4 named native voices per language + emotion/speed prompt), while `IndicF5` uses **zero-shot reference-audio conditioning**. They are **NOT equivalent voice-cloning setups**; therefore, voice-cloning similarity is reported separately and **NO single blind winner is declared** before resolving `IndicF5`'s English-`ref_text` leak and completing blind native human listening.

---

## 1. Eight-Dimension Side-by-Side Matrix (Measured Numbers Only)

| Dimension | `Indic Parler-TTS` `bf16` *(Phase 0 + Phase 2A trim/`atempo`)* | `ai4bharat/IndicF5` EN-Ref *(96 clips, **raw English `ref_text`**)* | `ai4bharat/IndicF5` Indic-Ref Control *(`PA_CONTROL` `seg08`, n=1/lang)* | `Edge-TTS` Baseline *(Cloud, Phase 0 + `atempo`)* |
|---|---|---|---|---|
| **1. Naturalness / Bandwidth** | **`44.1 kHz`**, `rolloff95`: `16,819 Hz` (HI) / `7,466 Hz` (KN), `e>8k`: `0.61% / 0.44%`, **`0` clipped** | `24 kHz`, `rolloff95`: `6,128 Hz` (HI) / `5,750 Hz` (KN), `e>8k`: `0.12% / 0.08%`, **`26/96 (27.1%)` clipped!** | `24 kHz`, `rolloff95`: `8,127 Hz` (HI) / `5,836 Hz` (KN), `e>8k`: `0.86% / 0.65%`, `1/2` clipped (7 samp) | `16 kHz` stored, `rolloff95`: `4,648 / 4,298 Hz`, `e>8k`: **`0.000%`**, `0` clipped |
| **2. Voice Distinctiveness** | 4 named HI + 4 named KN (**2M+2F each**), same-gender cos dist **`0.230–0.235`** | 2 female-presenting EN refs (`0.209` ref dist) → gen dist **`0.273` HI / `0.267` KN** *(male EN ref unavailable)* | Official repo: `0` native HI, `0` KN male, `PAN_F_00001 & 00002` duplicate (`0.063`) | 1M+1F per lang (same-gender HI `0.053–0.089`) |
| **3. Speaker Identity Preservation (Cloning)** | **NOT supported** (fixed catalogue voices only; no audio-ref cloning) | **`100%` (96/96)** own-beats-other, `sim=0.84–0.85` *(margin `+0.11–0.19`)*, `F0 Δ: −0.45..+0.03 st` — **⚠️ inflated by English tail leak!** | `sim_to_pa_ref = 0.817` (HI) / `0.858` (KN); **ZERO leak** *(not an EN speaker clone)* | **NOT supported** |
| **4. Emotion & Prosody Control** | **Explicit & verified** (`calm < neutral < warm < energetic`; HI `F0 std 3.73→5.15 st`, KN `3.45→4.10 st`) | **Indirect only** (no emotion knob; mirrors ref `energy_std` `−1.7 dB` delta & pitch) | Reference-audio only (`PA_HAPPY` gave `7.24 st` KN `F0 std`) | Flat (`±0.6 dB` volume hack) |
| **5. Hindi Quality (`hi` CER proxy)** | **`0.080` (`Aman`) / `0.096` (`Rani`)** / `0.172` (`Divya` raw) *(best verified HI)* | **`0.6030–0.7434` med** *(corrupted by **EN-tail leak in `58–83%`** of clips!)* | **`0.1364`** (`seg08` clean, **NO leak**) | `0.097` raw / `0.149` after `atempo` |
| **6. Kannada Quality (`kn`)** | `Anu`/`Suresh` **0.00–0.01 s silence**, `11/11` monotonic rate; **needs human MOS** | `0.29–0.36 s` lead silence, severe duration runaways (`max 27.72 s`!); **needs human MOS** | `4.33 s` clean `seg08`; **needs human MOS** | Flat prosody, `158` cloud fallbacks; **needs human MOS** |
| **7. Latency, Cold Load & VRAM** | Load **`103–113 s`** · Warm RTF **`2.90–3.10×`** · Peak VRAM **`2.28–2.79 GiB`** | Load **`7.524 s`** · Warm RTF **`2.21× med` (`nfe=32`) / `1.28–1.29×` (`nfe=16`!)** · Peak VRAM **`1.45–1.57 GiB`** (**`0.0 MiB` drift**) · **`87°C` max** | Same engine (`4.3–4.4 s` clips) | `0 s` load · `0.63–0.73×` RTF (cloud, no SLA) |
| **8. Timing & Alignment (`atempo`)** | After trim: HI `54.2%` ovf (`0.22 s` mean); KN **`79.2%` ovf (`1.31 s` mean)** · `0` runaways `>2×` | HI **`85.4%` ovf (`2.29 s` mean)**; KN **`97.9%` ovf (`5.10 s` mean)** · **`59/96` `>2×` slot!** | `seg08`: HI `4.42 s` (slot `3.68`), KN `4.33 s` (slot `2.24`) | HI `65.6%` (`0.49 s`); KN `78.1%` (`1.07 s`) |

*Note: All Parler vs. IndicF5 speed/VRAM measurements used the same RTX 3050 6 GB GPU. Whisper `small` HI CER is a proxy only; Kannada CER is intentionally omitted because Whisper `small` emits Devanagari for Kannada. Human MOS has not been run yet.*

---

## 2. Clear Architectural Recommendation

| Use Case | Recommended Engine Today | Why (Evidence-Based) |
|---|---|---|
| **Expressive multi-speaker HI & KN (no source cloning required)** | **`Indic Parler-TTS` (`Aman`/`Rani` HI, `Suresh`/`Anu` KN) + preprocessing** | Only engine verified for **clean `44.1 kHz`**, **`0` clipping**, **explicit emotion/rate steering**, **low HI CER (`0.080–0.096`)**, **no duration runaways**, and **Apache-2.0** license |
| **Zero-shot source-speaker voice cloning (EN → HI/KN)** | **DO NOT deploy raw EN-ref `IndicF5` yet!** | Raw English `ref_text` leaks garbled English tail audio into **`58–83%`** of Hindi clips and causes **`27.7 s` Kannada runaways** + **`27.1%` clipping**. Test **Indic-script phonetic `ref_text`** or **native-script speaker references** (+ peak limiter) first! |
| **Zero-shot Indic-to-Indic voice cloning (with consented HI/KN WAV + exact Indic transcript)** | **`IndicF5` (promising candidate — needs 48-clip native-ref test + peak limiter!)** | **`15×` faster load (`7.5 s`)**, **`~2×` lower VRAM (`1.57 GiB`, `0.0 MiB` drift)**, **`1.28–1.29×` RTF at `nfe_step=16`**, clean `PA_CONTROL` `seg08` (**`CER=0.1364`**, no leak!) |
| **25-min fast draft / cloud fallback** | **`Edge-TTS` (speaker-locked fallback, explicit `Fast Mode`)** | `0.63–0.73×` cloud RTF when user explicitly chooses speed over offline privacy/expressiveness |

### Bottom Line
- **Best overall production baseline RIGHT NOW:** **`Indic Parler-TTS` + Phase 2A preprocessing (`text_normalizer.py`, `silence_trimmer.py`, `duration_fit.py` FFmpeg `atempo`)**.
- **Do NOT declare `IndicF5` ready for English-to-Hindi/Kannada voice cloning yet.** It showed strong **acoustic/timbre transfer potential** (`+10.87 Hz` F0 delta, `-1.70 dB` energy delta, `1.57 GiB` VRAM, `1.28×` RTF at `nfe=16`), **but** English Latin `ref_text` alignment leakage and `27.1%` clipping are **hard blockers** until fixed and re-verified with native human listening.
