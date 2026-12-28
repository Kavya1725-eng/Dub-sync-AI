# PHASE 2D — Forensic Failure Case Analysis (`Phase 2C` 96-Clip Benchmark)

**Date:** 2026-12-27  
**Method:** Pure CPU analysis — Whisper `small` (`beam_size=5, temperature=0.0, word_timestamps=True`), RMS envelope internal-gap scan (`>250 ms` at `−30 dB` below peak), and character-rate / slot-density audit. Zero GPU load, zero production edits.  
**Raw Forensics JSON:** [phase2d_failure_forensics.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/phase2d_failure_forensics.json)

---

## 1. Headline Diagnosis: Apparent Outliers vs. Real Root Causes

| Case | Phase 2C Alert | Phase 2D Root Cause | Origin Layer | Actionable Fix |
|---|---|---|---|---|
| **`HOST HI s22`** (`long`, `slot=9.08 s`, `dur=6.67 s`) | `CER = 0.750` *(missing clause)* | **FALSE ALARM (Scorer Drop!)** — `beam_size=1` dropped the first half. Exact same WAV at `beam_size=5` scored **`CER = 0.1146`**, every word intact (`0.00–6.6+ s`)! | **ASR Evaluation** (`beam=1`) | Use `beam_size=5` in evaluation scripts + human listening. |
| **`HOST HI s07`** (`short`, `dur=1.63 s`) | `CER = 0.391` | **FALSE ALARM (Scorer Drop!)** — `beam_size=5` scored **`CER = 0.043`** (`"एक बडी गलती है कि बहुत से लोग"`). | **ASR Evaluation** (`beam=1`) | Same as above. |
| **`GUEST/HOST HI s20`** (`long`, years `2013–2017`) | `CER = 0.482 / 0.447` | **FALSE ALARM (Digit Format!)** — Whisper emitted ASCII `"2013 से 2017"` while normalized ref spelled `"दो हज़ार तेरह से दो हज़ार सत्रह"`. Audio is intelligible. | **ASR Evaluation** (ITN mismatch) | Run ITN normalization on ASR hypothesis before CER calculation. |
| **`GUEST KN s04` (`short`), `s14` (`med`), `s22` (`long`)** | **3 `>2× slot` "runaways"** (`4.45 s`, `5.44 s`, `11.84 s`) | **NOT TTS runaways!** Actual speaking rate was **normal** (`14.8–15.4 chars/s`), while slots demanded physically impossible **`31.6–36.8 chars/s`** (`2.1×–2.4×` faster than human speech!). | **Translation Density / Slot Timing** | Upstream concise translation budgeting (`target_cps <= 14.5`) before TTS. |
| **All 18 Kannada Overflows (`>0.05 s`)** | `37.5%` (`18/48`) | **`16/18 (88.9%)`** = `translation_density_slot_overload` (`>=20 chars/s`); **`2/18 (11.1%)`** = `moderate_text_expansion_and_ref_cadence`. **`0`** caused by prefix leaks or duration bugs! | **Translation / NLLB Expansion** | Enforce length-aware NLLB translation + selective pause borrowing. |
| **`HOST/GUEST HI s02`** (`ठंडी कॉफी पर अच्छा निर्णय`) | `CER = 0.500 / 0.409` *(unchanged at `beam=5`)* | **REAL mild pronunciation softening:** retroflex `ठ→त`, `ण→न` (`"तन्टी कोफी पच्छा निरने"` / `"तन्दी कोफी पर अच्छा निरने"`). | **TTS Generation** | Verify perceptually in blind listening (`HI-03`). |
| **`HOST/GUEST HI s03`** (`नए नुस्खे बाहर.`) | `CER = 0.462` → `0.462 / 0.308` (`beam=5`) | **REAL mild fusion / short tightness:** `"नए नुस्खे"` fused (`"नैनुस के बाहर"` / `"ने नुस के बहार"`). | **TTS Generation / Short Floor** | Compare `min_1_0s` vs `min_1_1s` in listening sheet. |
| **`HOST HI s01`** (`मैं एक वाक्य कहने जा रहा हूँ, और`) | `CER = 0.440 → 0.480` (`beam=5`) | **REAL slight slur/omission:** `"एक"` dropped/slurred (`"में बाखे के ने जारहूं और"`). | **TTS Generation** (fast `1.72 s` short clause) | Flagged for human listening. |
| **`HOST/GUEST HI s10`** (`अध्ययन`) | `CER = 0.387/0.355 → 0.355/0.323` (`beam=5`) | **REAL conjunct softening:** complex cluster `"अध्ययन"` rendered `"दियन"` / `"द्द्दियन"`. | **TTS Generation** | Verify in human listening. |

---

## 2. All 11 Hindi Outliers (`beam_size=1` vs `beam_size=5`)

| Speaker / Seg | Bucket | Dur (s) | `beam=1` CER | **`beam=5` CER** | Verdict |
|---|---|---:|---:|---:|---|
| `HOST s22` | `long` | `6.67` | `0.750` | **`0.115`** | **Whisper `beam=1` false alarm** (clause complete!) |
| `HOST s07` | `short` | `1.63` | `0.391` | **`0.043`** | **Whisper `beam=1` false alarm** |
| `HOST s02` | `short` | `1.50` | `0.500` | `0.500` | Real mild retroflex softening (verify by ear) |
| `GUEST s20` | `long` | `6.86` | `0.482` | `0.471` | Digit-vs-word ITN mismatch (`2013–2017`) |
| `HOST s20` | `long` | `5.85` | `0.447` | `0.471` | Digit-vs-word ITN mismatch (`2013–2017`) |
| `HOST s01` | `short` | `1.72` | `0.440` | `0.480` | Real short-clause slur (`"एक वाक्य"`) |
| `HOST s03` | `short` | `1.09` | `0.462` | `0.462` | Real mild fusion (`"नए नुस्खे"`) |
| `GUEST s03` | `short` | `1.10` | `0.462` | **`0.308`** | Mild fusion + `beam=1` penalty |
| `GUEST s02` | `short` | `1.76` | `0.409` | `0.409` | Mild retroflex softening |
| `HOST s10` | `medium` | `2.14` | `0.387` | `0.355` | Complex conjunct `"अध्ययन"` |
| `GUEST s10` | `medium` | `2.52` | `0.355` | `0.323` | Complex conjunct `"अध्ययन"` |

---

## 3. All 3 `GUEST` Kannada `>2× Slot` Overflows (Root Cause Proof)

| Seg | Bucket | Slot (s) | Trimmed (s) | Ratio | Required Slot CPS | Actual Gen CPS | KN/EN Char Ratio | Primary Root Cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `GUEST kn s04` | `short` | `1.74` | `4.15` | **`2.39×`** | **`36.8`** | `15.4` *(normal!)* | `1.07` | `translation_density_slot_overload` (`64` chars in `1.74 s`!) |
| `GUEST kn s22` | `long` | `5.22` | `11.58` | **`2.22×`** | **`32.8`** | `14.8` *(normal!)* | `1.33` | `translation_density_slot_overload` |
| `GUEST kn s14` | `medium` | `2.50` | `5.24` | **`2.10×`** | **`31.6`** | `15.1` *(normal!)* | `1.36` | `translation_density_slot_overload` |

---

## 4. Internal Pause Scan (`>250 ms` at `−30 dB` Below Peak)

- **Hindi:** `13 / 48` clips contain an internal gap `>250 ms` (longest: `GUEST s21` **`820 ms`**, `GUEST s20` **`460 ms`**, `GUEST s19` **`450 ms`** — long multi-clause sentences with commas/questions).
- **Kannada:** `25 / 48` clips contain an internal gap `>250 ms` (longest: `GUEST s21` **`670 ms`**, `GUEST s20` **`660 ms`**, `HOST s23` **`630 ms`**, `HOST s17` **`580 ms`** — long multi-clause sentences).
- **Listening check needed:** Confirm whether those `580–820 ms` gaps sound like natural clause breaths or awkward dead pauses (`KN-11`, `KN-12`, `HI-12`).
