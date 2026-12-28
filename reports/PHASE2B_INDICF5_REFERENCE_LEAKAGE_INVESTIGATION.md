# PHASE 2B — `ai4bharat/IndicF5` English Reference-Text Prefix Leakage Investigation

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Isolated Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.46.1`, `numpy 2.5.5`, `vocos 0.1.0`, `x-transformers 1.42.10`)  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` VRAM)  
**Machine-Readable Results:** [phase2b_reference_conditioning_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2b_reference_conditioning_results.json)  
**Punjabi Policy:** **Zero Punjabi added to production or website voice registry.**

---

## 1. Root Causes Identified Directly in `IndicF5` Source Code (Unmodified)

### Root Cause A — 3× UTF-8 Byte-Length Duration Bug (`temp/IndicF5_repo/f5_tts/infer/utils_infer.py:441–444`)
```python
ref_text_len = len(ref_text.encode("utf-8"))   # English ASCII = 1 byte / char
gen_text_len = len(gen_text.encode("utf-8"))   # Hindi/Kannada UTF-8 = 3 bytes / char
duration = ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len / speed)
```
- **`SPEAKER_00_HOST_clean` (`7.65 s`):** `149 chars` = **`149 UTF-8 bytes`** (`19.48 bytes/s`).
- **`SPEAKER_01_GUEST_clean` (`4.03 s`):** `65 chars` = **`65 UTF-8 bytes`** (`16.13 bytes/s`).
- Typical Hindi/Kannada text encodes at **`~45–55 UTF-8 bytes/s`**. Dividing Indic UTF-8 byte length by English ASCII byte length **over-allocates `~2.3×–3.4×` too many mel frames**, forcing the flow-matching `DiT` to stretch speech and **fill excess frames by leaking/repeating the tail of the English reference audio** at the start of the output!
- The same UTF-8 byte bug also affects `chunk_text(max_chars=...)` at `utils_infer.py:372`.

### Root Cause B — Hard-Clipping Loudness Boost (`hf_cache/.../model.py:117–120`)
```python
target_dBFS = -20.0
change_in_dBFS = target_dBFS - audio_segment.dBFS
audio_segment = audio_segment.apply_gain(change_in_dBFS)
```
- Applies a flat RMS boost with **no true-peak limiter**, slamming high-crest peaks into `0 dBFS` (`26/96 = 27.1%` clipped in Phase 2A).

### Root Cause C — Mismatched Bundled Reference Transcripts (Stage 1)
Re-verified both clean derived slices (`originals untouched`) via `faster-whisper small` (`beam_size=5, temperature=0.0, word_timestamps=True`) — **100% word-for-word match** to `beam_size=1`:
- **`SPEAKER_00_HOST_clean.wav` (`7.65 s`, `[1.40..9.05 s]`):**
  - *Original `.txt` (wrong):* `"Hello and welcome back to the podcast. If you're new here, my name is Sheen and I'm a scientist."`
  - *Verified spoken audio:* `"Hello, and welcome back to the podcast. If you're new here, my name is Sheena. I'm your host, and today we're joined by the wonderful Dr. Sana Sajan."` (`149 B`)
- **`SPEAKER_01_GUEST_clean.wav` (`4.03 s`, `[4.25..8.28 s]`):**
  - *Original `.txt` (wrong):* `"Thank you so much for having me here, Sheen. Thank you. How are you doing? I'm doing good."`
  - *Verified spoken audio:* `"I'm so excited to be here because, you know, it's just every day."` (`65 B`)

---

## 2. Controlled 4-Condition Experiment (`40` Clips, Fixed Seed `20260412`)

Identical checkpoint (`strict=True`, `447/447`, `max_abs_diff=0.0`, cold load `5.008 s`), identical seed (`20260412`), `nfe_step=32`, `cfg_strength=2.0`, `speed=1.0`, **2 speakers × 5 sentences (`HI seg00/08/09`, `KN seg00/08`) × 4 conditions**:
- **`A_en_exact`:** Exact spoken English Latin `ref_text` (default UTF-8 byte duration — reproduces Phase 2A bug).
- **`B_deva_phonetic`:** Carefully rendered **Devanagari phonetic transliteration** of the spoken English *(sound, NOT translation!)*.
- **`C_knda_phonetic`:** Carefully rendered **Kannada-script phonetic transliteration** of the spoken English *(sound, NOT translation!)*.
- **`D_en_char_dur`:** Exact English Latin `ref_text` WITH **character-proportional `fix_duration`** *(isolates the UTF-8 3× byte bug!)*.

| Condition (`n=10` each) | HI Prefix Leak (`>1.3×`) | HI CER Med / Mean *(limited)* | Mean Dur Overall / HI / KN | Wall Mean / Med RTF | Sim to OWN EN Ref | Margin (Own−Other) | Clipped Gain → Limited | DR Gain → Lim (dB) | Max Limiter GR (dB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`A_en_exact`** *(buggy baseline)* | **`5/6 (83.3%)`** | `0.5500 / 0.5010` | `5.33 / 4.81 / 6.12 s` | `11.89 s / 2.21×` | `0.8362`* | `+0.1367`* | `2/10 → 0/10` | `56.38 → 56.38` | `2.96` |
| **`B_deva_phonetic`** *(best overall)* | **`0/6 (0.0%)`** | **`0.2116 / 0.2364`** | **`2.27 / 2.05 / 2.61 s`** | `8.20 s / 3.49×` | **`0.7678`** | **`+0.1402`** | `1/10 → 0/10` | **`66.73 → 66.72`** | `2.30` |
| **`C_knda_phonetic`** | **`0/6 (0.0%)`** | **`0.2022`** `/ 0.2734` | `2.03 / 1.83 / 2.33 s` | **`7.81 s`** `/ 3.95×` | **`0.7690`** | `+0.1289` | `1/10 → 0/10` | `61.51 → 61.51` | `1.73` |
| **`D_en_char_dur`** *(UTF-8 fix only)* | **`0/6 (0.0%)`** | `0.2522 / 0.3041` | `2.07 / 1.93 / 2.27 s` | `8.00 s / 3.83×` | `0.7423` | `+0.1187` | `1/10 → 0/10` | `59.64 → 59.64` | `1.72` |

*\*`A_en_exact` similarity is inflated by leaked English reference-tail audio inside the generated Hindi/Kannada output.*

### Verbatim Whisper Hindi Transcripts (`seg08` & `seg09` — Complete Elimination of Leakage)
- **`HOST HI seg08`** *(target: `यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे।`, slot `3.68 s`)*
  - `A_en_exact` (`7.25 s`, `CER=0.614`): `"दे चनी वूनोर्फा दर सांसांत यह दो दोस्तों के बीच है..."` (**LEAKED `"wonderful Dr. Sana Sajan"`**)
  - **`B_deva_phonetic` (`3.13 s`, `CER=0.114`, `sim=0.833`):** `"ये दो दोस्तो के बीच है, जो कुछ महीनो के बाद पकड रहे थे।"` (**ZERO LEAK**)
  - `C_knda_phonetic` (`2.60 s`, `CER=0.204`, `sim=0.862`): `"या दो दोस्तो के बीच है जो कुछ मेंनो के बाट पकर रहे थे"` (**ZERO LEAK**)
  - `D_en_char_dur` (`2.89 s`, `CER=0.204`, `sim=0.824`): `"यह 2 दूस्तो के बीच यह जो कुछ महीनो के बाद पकड रहे थे"` (**ZERO LEAK**)
- **`GUEST HI seg08`** *(target same, slot `3.68 s`)*
  - `A_en_exact` (`8.66 s`, `CER=0.477`): `"एच्छे जोस्फी इवरीजेई यह दो दोस्तों के बीच है..."` (**LEAKED `"it's just every day"`**)
  - **`B_deva_phonetic` (`3.67 s`, `CER=0.182`, `sim=0.847`):** `"या दो दोस्तों के बीज या जो कुछ महीनो के बाद पकर रहे थे"` (**ZERO LEAK, exact slot match!**)
- **`GUEST HI seg09`** *(target: `तो यह एक उचित संवाद होगा आप और मैं`, slot `3.30 s`)*
  - `A_en_exact` (`5.13 s`, `CER=0.500`): `"एच यच एरीज़ेई तो यह एक उचित समवाद होगा आप और में"` (**LEAKED**)
  - **`C_knda_phonetic` (`2.05 s`, `CER=0.115`, `sim=0.784`):** `"तो ये एक उचिज समवाद होगा आप और मैं"` (**ZERO LEAK**)
  - **`B_deva_phonetic` (`2.17 s`, `CER=0.192`, `sim=0.793`):** `"तो ये उचिद समवाद होगा आप और मैं"` (**ZERO LEAK**)

### New Minor Defect Caught on Very Short Utterances (`seg00`, `11 chars`)
- On `"एक बड़ी गलती"` (`seg00`), `B`/`C`/`D` generated **`0.57–0.80 s`** (slightly too short/fast — clipping the leading `"एक"` onset!). **`A_en_exact`** kept `"एक"` only because the UTF-8 bug padded `dur` to `1.59–1.90 s`.
- **Fix for Phase 2C:** Add a **minimum target speech duration floor** (`>= 1.0–1.1 s` or `speed=0.85–0.90` when `len(gen_chars) < 20`) — never rely on the broken UTF-8 duration bug!

---

## 3. Stage 4 — True-Peak Clipping & `-1.0 dBTP` Soft-Knee Limiter Verification

- **4×-oversampled true-peak limiter (`-1.0 dBTP`, soft-knee `tanh` above `0.75 × ceiling`)** eliminated **`100%` of clipping across all 40 clips (`5/40 → 0/40`)**.
- **Dynamic range delta:** **`0.00 to −0.01 dB`** (zero pumping/squashing!).
- **Max gain reduction:** **`1.72–2.96 dB`** (gentle transient-only limiting).
- **Hindi CER delta (gain → limited):** `A: 0.5614 → 0.5500`, **`B: 0.2308 → 0.2116`**, `C: 0.1909 → 0.2022`, `D: 0.2522 → 0.2522` (no intelligibility loss!).
- **All `40/40` WAVs valid** (`24 kHz`, mono, PCM-16).

---

## 4. Stage 6 — Performance & Thermal Results

- **Wall-clock latency dropped significantly on medium clips:** e.g. `HOST HI seg08`: `15.65 s → 10.61 s` (**`-32%`**); `GUEST HI seg08`: `13.67 s → 7.75 s` (**`-43%`**).
- **Why median `RTF` looks higher (`3.49×–3.95×` vs `2.21×`):** Fixed `~5–7 s` per-call reference-encoding overhead divided by tiny `0.57–0.80 s` `seg00` outputs! Medium-clip `RTF` for `GUEST seg08` was **`2.08–2.11×`**.
- **Real-time (`RTF < 1.0`) NOT achieved.**
- **Peak VRAM:** **`1,406.0–1,406.3 MiB`** (`B`/`C`/`D`) vs `1,422.6 MiB` (`A`).
- **Thermal honesty note:** Even with a `thermal_guard(threshold_c=80, max_wait_s=12.0)` pause between calls, sustained laptop GPU temperature reached **`86–87°C`** (12 s wait is insufficient to dissipate heat back below 80°C on a laptop chassis). Recommend longer idle cooldowns, cooling pad, or `nfe_step=16` (`~2×` lower GPU compute) in future long runs.
