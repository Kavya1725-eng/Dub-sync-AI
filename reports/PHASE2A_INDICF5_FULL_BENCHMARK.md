# PHASE 2A — Full `ai4bharat/IndicF5` Human Voice-Preservation & Performance Benchmark

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.46.1`, `numpy 2.5.5`, `vocos 0.1.0`, `x-transformers 1.42.10`)  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` total, idle `0 MiB / 46°C / 7.51 W`)  
**Model:** `ai4bharat/IndicF5` (revision `fb652a96e508091045890dae5bb99fe511facbcf`, `MIT`, offline `HF_HUB_OFFLINE=1`, `TORCH_COMPILE_DISABLE=1`)  
**Machine-Readable Results:** [indicf5_full_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_full_results.json) · [indicf5_voice_preservation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_voice_preservation_results.json) · [speaker_profiles_phase2a.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/speaker_profiles_phase2a.json)

> [!IMPORTANT]
> **Critical Production Discovery (English Latin `ref_text` Leakage):**  
> Even though all 52 ASCII letters exist in `IndicF5`'s `vocab.txt` (`2,545` tokens), `IndicF5` was trained on **11 Indic languages (1,417 hrs)** — **NOT English**. Passing raw English `ref_audio` + English Latin `ref_text` caused the tail of the English reference audio to **leak/repeat as garbled pseudo-Hindi/Kannada** at the start of **`83.3%` (`20/24`) of `HOST` HI clips** and **`58.3%` (`14/24`) of `GUEST` HI clips**. On the exact same `seg08` sentence using an **Indic-script reference (`PA_CONTROL`, Punjabi Gurmukhi)**, duration dropped from **`7.25–8.66 s → 4.42 s`** and Hindi Whisper CER dropped from **`0.70–0.86 → 0.1364`** with **zero leaked prefix**.

---

## 1. Checkpoint Integrity Verification (`strict=True`)

- **Verified live before the 96-clip run** (full forensic breakdown in [PHASE2A_INDICF5_CHECKPOINT_VERIFICATION.md](file:///d:/projects/DubSync%20AI/reports/PHASE2A_INDICF5_CHECKPOINT_VERIFICATION.md)):
  - **`447 / 447`** checkpoint tensors loaded into `INF5Model` via in-memory `safetensors.torch.load_file` → `load_state_dict(..., strict=True)`.
  - **`0`** missing keys, **`0`** unexpected keys, **`0`** shape/dtype mismatches.
  - **`max_abs_diff = 0.0`** across all 447 tensors post-reload.
  - **All 16 GRN & Vocos ConvNeXt LayerScale tensors verified bit-identical (`0.0`)** (pre-reload `AutoModel.from_pretrained()` alone left the 8 GRN tensors newly initialized with errors up to **`0.321738005`**).
  - Original checkpoint (`1,402,789,408` B) and [temp/IndicF5_repo/](file:///d:/projects/DubSync%20AI/temp/IndicF5_repo/) untouched.

---

## 2. Phase 1 & 2 — Source Human Voice Reference Audit & Profiles

Original files under [speaker_voice_profiles/](file:///d:/projects/DubSync%20AI/speaker_voice_profiles/) were **never modified**. Sliding-window Resemblyzer purity checks and Whisper `small` alignment exposed **two major defects** in the original bundled reference files:

| Speaker | Original File Issues Found | Clean Derived Slice (`work\refs_derived\`) | Voice Presentation | Duration / SR | SNR Est. | F0 Med / Std | Centroid / Rolloff95 | Active WPM | Energy Std |
|---|---|---|---|---|---:|---|---|---|---|
| **`SPEAKER_00_HOST`** | `0.00–1.40 s` intro/non-main audio (`cos_sim=0.467`); bundled `.txt` (`"...I'm a scientist"`) **mismatch** | `1.40–9.05 s`: *"Hello, and welcome back to the podcast. If you're new here, my name is Sheena. I'm your host, and today we're joined by the wonderful Dr. Sana Sajan."* *(ASR-verified)* | Female-presenting *(verified via F0/centroid)* | `7.65 s` / `24 kHz` mono | `26.41 dB` | `207.7 Hz` / `2.76 st` | `1,658 Hz` / `5,215 Hz` | `277.3` | `10.53 dB` |
| **`SPEAKER_01_GUEST`** | Turn-switch/interjection at `2.05–3.70 s` (`cos_sim=0.48–0.59`); bundled `.txt` **mismatch** | `4.25–8.28 s`: *"I'm so excited to be here because, you know, it's just every day."* *(ASR-verified)* | Female-presenting *(verified via F0/centroid)* | `4.03 s` / `24 kHz` mono | `28.24 dB` | `199.5 Hz` / `2.25 st` | `2,276 Hz` / `7,348 Hz` | `258.7` | `12.53 dB` |

- **Inter-speaker separation (clean derived copies):** cosine similarity **`0.7906`** (`cos_dist = 0.2094`, improved from raw `0.8452` / `0.1548`).
- **Missing Male Reference Limitation:** **Zero** authorized real human male-presenting English speaker references with verified transcripts exist in the workspace (`temp/bench_profiles/` and `temp/section1_validation/` are also female-presenting; `evaluation_dataset/english/` contains synthetic `16 kHz` fixtures). **Male human EN→HI/KN voice preservation could NOT be benchmarked.**
- **Proper-noun note:** Derived transcripts are **ASR-verified** (`faster-whisper small`), pending human confirmation of `"Sheena"` / `"Dr. Sana Sajan"`.

---

## 3. Real-Time Performance, VRAM & Thermal Stability (96 Clips + `nfe_step` Probe)

Full matrix: **2 English speakers × 48 Phase 0 sentences (24 HI + 24 KN) = 96 sequential CUDA inferences**, default `nfe_step=32`, eager CUDA (`TORCH_COMPILE_DISABLE=1`).

| Metric | Cold Load / First Call | Warm 95 Clips (`nfe_step=32`) | All 96 Clips | Hindi (n=48) | Kannada (n=48) |
|---|---:|---:|---:|---:|---:|
| **Model cold-start load** | **`7.524 s`** *(15× faster than Parler)* | — *(persistent worker)* | — | — | — |
| **First inference latency** | **`9.366 s`** (`dur=1.589 s`, `RTF=5.895×`) | — | — | — | — |
| **Wall time (mean / med / p95)** | — | `19.57 / 15.57 / 42.89 s` | `19.47 / 15.52 / 42.79 s` | `16.28 / 13.27 / 31.84 s` | `22.65 / 18.93 / 45.76 s` |
| **RTF (mean / med / p95)** | `5.895×` | **`2.382× / 2.209× / 3.626×`** | `2.418× / 2.209× / 3.861×` | `2.485× / 2.199× / 3.944×` | `2.351× / 2.225× / 3.695×` |
| **RTF `< 1.0` achieved?** | **NO** | **NO** (`min=1.667×`, `max=5.895×`) | **NO** | **NO** | **NO** |
| **Peak VRAM (alloc / reserved)** | `1,397.4 / 1,430.0 MiB` | **`1,484.2 / 1,606.0 MiB`** | `1,484.2 / 1,606.0 MiB` | `1,478.3 / 1,606.0 MiB` | `1,484.2 / 1,606.0 MiB` |
| **GPU Util / Temp / Avg Power** | `70°C` | **`99.1%` / `87°C` max / `55.12 W`** | `99.1%` / `87°C` / `55.32 W` | `98.7%` / `87°C` / `58.52 W` | `99.5%` / `87°C` / `52.12 W` |

- **VRAM Leak Stability (96 Sequential Inferences):** `post_load = 1,346.0 MiB` → `warm_start = 1,354.1 MiB` → `warm_mid = 1,354.1 MiB` → `warm_end = 1,354.1 MiB` (**`0.0 MiB` drift!**). Process RSS dropped `2,364.1 → 471.1 MiB` after PyTorch/OS warmup & GC.
- **Persistent-Worker Benefit:** Avoids `7.524 s` reload + `~1.8 s` first-call overhead per job (`cold_first=5.895× RTF` vs `warm_med=2.209× RTF`).
- **Thermal Finding:** Sustained sequential generation pushed RTX 3050 laptop GPU to **`87°C`** (`~99%` util).
- **`nfe_step` Speed Probe (Warm `SPEAKER_00_HOST`, `seg08`, separate from main 96):**
  - **Hindi `seg08` (`7.25 s`):** `nfe_step=32`: `18.41 s` (`2.54× RTF`) → **`nfe_step=16`: `9.26 s` (`1.28× RTF`, `1.99×` faster!)**
  - **Kannada `seg08` (`7.10 s`):** `nfe_step=32`: `18.37 s` (`2.59× RTF`) → **`nfe_step=16`: `9.19 s` (`1.29× RTF`, `2.00×` faster!)**
  - *Note:* `nfe_step=16` approaches real-time (`1.28–1.29×`) but is **still `>1.0×`**, and perceptual quality vs `nfe_step=32` requires human listening. Batching was not benchmarked in this run.

---

## 4. Speech Quality, Intelligibility & Prefix-Leak Findings

| Group (n each) | Decodable / NaN | Raw Clipped | Fitted Clipped | Lead / Trail Sil (mean) | DR Raw → `atempo` (dB) | Rolloff95 (Hz) | `e>4k` / `e>8k` (%) | F0 Med (Hz) | F0 Std (st) | HI Whisper CER Med (Raw → Fit)* |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| **`HOST` HI (24)** | `100%` / `0` | **`9/24`** | `6/24` | `0.34 / 0.07 s` | `48.4 → 37.6` | `5,260` | `0.93 / 0.14` | `208.3` | `3.85` | **`0.7434 → 0.7320`** *(prefix leak!)* |
| **`HOST` KN (24)** | `100%` / `0` | **`10/24`** | `2/24` | `0.36 / 0.07 s` | `47.7 → 39.1` | `4,877` | `0.71 / 0.10` | `205.3` | `3.86` | *(omitted — Whisper invalid for KN)* |
| **`GUEST` HI (24)** | `100%` / `0` | `4/24` | `1/24` | `0.38 / 0.18 s` | `55.2 → 45.5` | `6,996` | `1.04 / 0.11` | `196.8` | `3.21` | **`0.6030 → 0.6026`** *(prefix leak!)* |
| **`GUEST` KN (24)** | `100%` / `0` | `3/24` | `0/24` | `0.29 / 0.07 s` | `50.8 → 46.5` | `6,622` | `0.56 / 0.06` | `195.0` | `3.40` | *(omitted — Whisper invalid for KN)* |
| **`PA_CONTROL` HI `seg08` (1)** | `100%` / `0` | **`1/1` (7 samp)** | — | `0.42 / 0.01 s` | `39.3` | `8,127` | `2.16 / 0.86` | `229.8` | `3.57` | **`0.1364`** *(clean, NO leak!)* |
| **`PA_CONTROL` KN `seg08` (1)** | `100%` / `0` | `0/1` | — | `0.38 / 0.00 s` | `41.9` | `5,836` | `1.66 / 0.65` | `211.4` | `7.24` | *(omitted — Whisper invalid for KN)* |

*\*Whisper `small` CPU/int8 (`beam=1`, `vad=False`) is an automated proxy ONLY — NOT a substitute for native listening. Kannada CER is intentionally omitted because Whisper `small` emits Devanagari for Kannada.*

- **Clipping Defect (`26/96 = 27.1%` raw, max `33` samples):** IndicF5's internal RMS scaling (`target_rms=0.1`) hits `1.0` full-scale peak on high-crest utterances without a peak limiter. Applying `-1.0 dBTP` peak limiting/normalization before PCM-16 save is **mandatory** for production.
- **Root Cause of High EN-ref Hindi CER (`0.60–0.74`):** Whisper transcripts confirm **`20/24` (`83.3%`) `HOST` HI** and **`14/24` (`58.3%`) `GUEST` HI** clips have `>1.3×` expected length due to garbled **English reference-tail leakage** at the start of the utterance (e.g., `"...Dr. Sana Sajan"` → `"1. For on doors and sand."`; `"...it's just every day"` → `"ये स्रीजे"` / `"इचोच इडिजेई"`), followed by intelligible Hindi (clean `seg09` reached **`CER=0.0769`**!).
- **Single-pass `atempo` distortion:** `atempo` had near-zero intelligibility penalty (`ΔCER med = -0.0114 HOST / -0.0004 GUEST`), though DR dropped `48.4 → 37.6 dB` (`HOST`) and `55.2 → 45.5 dB` (`GUEST`) partly due to heavy clamping at `1.18×` + WSOLA peak envelope shifts.

---

## 5. Phase 4 & 6 — Speaker Identity, Emotion & Prosody Preservation

| Speaker / Lang | Sim to OWN Ref (mean ± std) | Sim to OTHER Ref | Margin (Own−Other) | Own Beats Other | Within-Lang Pairwise Sim | HI↔KN Consistency | F0 Δ vs Ref (med st) | MFCC L2 Own vs Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HOST` HI (24)** | `0.8474 ± 0.0446` | `0.6631` | **`+0.1843`** | `24/24 (100%)` | `0.8989` | `0.9050` | **`+0.025 st`** | `20.43` vs `52.82` |
| **`HOST` KN (24)** | `0.8493 ± 0.0362` | `0.6629` | **`+0.1864`** | `24/24 (100%)` | `0.9165` | `0.9050` | **`-0.350 st`** | `17.84` vs `57.19` |
| **`GUEST` HI (24)** | `0.8404 ± 0.0259` | `0.7252` | **`+0.1151`** | `24/24 (100%)` | `0.9084` | `0.8999` | **`-0.400 st`** | `28.42` vs `44.40` |
| **`GUEST` KN (24)** | `0.8364 ± 0.0252` | `0.7254` | **`+0.1110`** | `24/24 (100%)` | `0.9127` | `0.8999` | **`-0.450 st`** | `33.91` vs `34.44` |

- **Generated `HOST` vs `GUEST` separation:** `mean_sim = 0.7266` (`dist = 0.2734`) HI; `0.7334` (`dist = 0.2666`) KN — **stronger separation than Parler's same-gender pairs (`0.230–0.235`)**.
- **Genuine acoustic tracking beyond embeddings:** Paired sentence delta (`HOST − GUEST`) was **`+10.87 Hz`** F0 median (source refs: `+8.23 Hz`) and **`-1.70 dB`** energy std (source refs: `-2.00 dB`); `GUEST` retained brighter `rolloff95` (`6,809 Hz` vs `5,069 Hz`, matching source `7,348 Hz` vs `5,215 Hz`).
- **Imperfect Proxy Warning:** Cross-lingual `Resemblyzer` scores (`0.84–0.85`) are **PARTLY INFLATED** by the leaked English reference tail at the start of those clips. On leak-free `PA_CONTROL seg08`, `sim_to_pa_ref` was **`0.8173` (HI)** / **`0.8583` (KN)** (and only `0.5289/0.5720` vs `HOST` EN ref). Human ABX/MOS listening is mandatory before claiming real human similarity.
- **Emotion & Prosody Transfer:** IndicF5 has **no explicit emotion/style control**. Measured `final_f0_delta_st` by lexical cue: `happy_positive` `+1.258 st` (n=6), `concerned_hesitant` `+0.587 st` (n=12), `questioning` `+0.366 st` (n=16; all `question`-tagged `+0.323 st`), `neutral_conversational` `-0.323 st` (n=56), `emphatic` `-1.492 st` (n=6), `ellipsis_pause` `-1.642 st` (n=6). Acoustic emotion mirroring is **weak/indirect** (reference-only); real dynamic emotion steering per utterance requires either per-emotion reference clips or **Parler-TTS** text prompts.

---

## 6. Phase 7 — Pause, Duration & Alignment Analysis

| Bucket (n=16 each) | Mean Slot (s) | Mean Raw Dur (s) | Max Raw Dur (s) | Mean Overflow after `atempo 1.18×` (s) | Mean RTF |
|---|---:|---:|---:|---:|---:|
| **HI `short`** | `1.25` | `3.23` | `4.77` | `1.24` | `3.19×` |
| **HI `medium`** | `3.55` | `6.95` | `11.84` | `2.07` | `2.22×` |
| **HI `long`** | `6.85` | `12.48` | `22.91` | `3.54` | `2.04×` |
| **KN `short`** | `1.57` | `4.60` | `10.52` | `2.04` | `2.86×` |
| **KN `medium`** | `3.37` | `8.79` | `12.85` | `3.83` | `2.16×` |
| **KN `long`** | `6.00` | **`18.53`** | **`27.72`** | **`9.44`** | `2.03×` |

- **Overall EN-ref alignment (`n=96`):** Only **`6.2%`** fell naturally in `[0.88–1.18×]`; **`91.7%`** overflowed `>0.05 s`; **`59/96` (`61.5%`)** were severe runaways (`>2× slot`!), peaking at **`27.72 s`** (`GUEST kn/long`) — driven by the **combination** of English-tail prefix leak + Kannada NLLB text expansion!
- **`seg08` Proof — EN-ref vs Indic-script `PA_CONTROL`:**
  - **HI `seg08` (`slot=3.68 s`):** `HOST=7.25 s`, `GUEST=8.66 s` → **`PA_CONTROL=4.42 s`**
  - **KN `seg08` (`slot=2.24 s`):** `HOST=7.10 s`, `GUEST=8.48 s` → **`PA_CONTROL=4.33 s`**
- **Category tags:** `numbers_dates` (`HI CER med=0.4573`, mean overflow `6.52 s`), `question` (`0.5963`, `4.81 s`), `conversational` (`0.6230`, `4.69 s`), `ellipsis_pause` (`0.8621`, `1.42 s`), `acronym` (`NYU`/`AQI` KN, mean overflow **`9.44 s`**).
- **Important distinction:** Natural pause preservation (silence trimming + single-pass `atempo` + upstream concise translation budgeting) is distinct from word-level lip-sync (`Wav2Lip`). No linear interpolation, abrupt word cutting, or destructive repeated stretching was used.

---

## 7. Measured vs. Estimate vs. Unverified Claims

- **Measured:** Checkpoint 447/447 `strict=True`, 96 EN-ref clips + 2 `PA_CONTROL` clips + 4 `nfe_step` probes, VRAM/RSS/temp/RTF, Resemblyzer cosine sims, F0/MFCC/rolloff/DR/clipping, Whisper HI CER, `atempo` overflow.
- **Unverified / Pending Human Listening:** Native Hindi & Kannada MOS, naturalness, accent bleed, actual perceived speaker identity (without English prefix leak), `nfe_step=16` audio quality, and male human EN-ref performance.
- **Not Yet Tested:** Devanagari/Kannada phonetic transliteration of English `ref_text` (hypothesis to eliminate English prefix leak!), Indic-script ASR (`IndicConformer`) for Kannada, and safe GPU batching.
