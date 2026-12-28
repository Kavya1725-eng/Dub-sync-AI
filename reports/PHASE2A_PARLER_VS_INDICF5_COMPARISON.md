# PHASE 2A — Fair Comparison: Edge-TTS Baseline vs Indic Parler-TTS vs IndicF5

**Date:** 2026-12-26  
**Corpus:** Identical 48 Phase 0 sentences (`24 HI + 24 KN` across `short`/`medium`/`long` buckets) from `voice_engine/phase0/eval_set.json`  
**Honesty Rule:** Metrics for `IndicF5` are marked **`BLOCKED (403 GatedRepoError)`** — never estimated or fabricated.

---

## 1. Side-by-Side Comparison Matrix — Hindi (`hi`)

| Metric | A. Edge-TTS Baseline *(Phase 0 + Phase 2A `atempo`)* | B. Indic Parler-TTS `bf16` *(Phase 0 + Phase 2A trim/`atempo`)* | C. IndicF5 `fp16` |
|---|---|---|---|
| **Execution Location** | Cloud (unofficial `edge-tts` → `gTTS` fallback) | **Local Offline GPU** (RTX 3050 6 GB) | Local Offline GPU *(not yet run)* |
| **License (Model)** | Proprietary cloud ToS (**commercial risk**) | **Apache-2.0** (HF gated, access OK) | **MIT** (HF gated, **`403` blocked**) |
| **Native Sample Rate** | 24 kHz (app stores **16 kHz**) | **44,100 Hz** (preserved in Phase 2A) | 24,000 Hz *(per repo code)* |
| **High-Freq Energy `> 8 kHz`** | **`0.000%`** (lost at 16 kHz) | **`0.612% → 0.646%`** (after `atempo`) | *BLOCKED* |
| **95% Spectral Rolloff** | `4,648 Hz` | **`16,819 Hz`** | *BLOCKED* |
| **Pitch Expressiveness (`F0 std st`)** | `4.75 st` (`Swara`) | **`5.26 st`** (`Divya`), `3.56–4.60 st` (`Rani`/`Aman`/`Rohit`) | *BLOCKED* |
| **Dynamic Range (raw → old `DurationController`)** | `49.1 → 18.5 dB` (**`-30.6 dB` collapse**) | N/A (`fit_errors=0`) | *BLOCKED* |
| **Dynamic Range (raw → new FFmpeg `atempo`)** | `62.17 → 61.31 dB` (**`-0.86 dB`**) | **`42.61 → 42.82 dB` (`+0.21 dB`)** | *BLOCKED* |
| **HI CER Med (raw → old `DurationController`)** | `0.121 → 0.316` (**`+0.195`**) | N/A | *BLOCKED* |
| **HI CER Med (before → after `atempo`, Phase 2A)** | **`0.1396 → 0.1488` (`+0.0092`)** | `0.2661 → 0.2945` *(mean `0.3093 → 0.3006`)* | *BLOCKED* |
| **Distinct Same-Gender Voices** | **1M + 1F** (cosine dist `0.053–0.089`) | **2M + 2F verified** (`0.235` diff same-gender) | *0 native HI prompts in repo* |
| **Style / Emotion Control** | Flat (`±0.6 dB` volume hack) | **Real** (`calm < neutral < warm < energetic`) | Reference-audio conditioned |
| **Dead Air (raw → after `silence_trimmer.py`)** | `0.00–0.15 s` | `Divya`: **`1.732 s` → removed**; `Aman`/`Rani`: `~0.4 s → removed` | *BLOCKED* |
| **Rate Monotonicity (raw → after trim)** | Fixed SSML rate | **`2/12 → 6/12`** (`fast/slow 1.022 → 0.908`) | *BLOCKED* |
| **Time-Fit Overflow (`>1.18×` raw slot, no pause abs.)** | `65.6%` (`mean 0.487 s`) | `54.2%` (`mean 0.215 s` after trim) | *BLOCKED* |
| **Cold Load / RTF** | `0 s` / `0.732×` (cloud) | `103–113 s` / **`2.90–3.10×`** | *BLOCKED* |
| **Peak PyTorch VRAM** | `0 MB` | **`2.28–2.79 GiB`** | *BLOCKED* |
| **Human MOS (Native HI)** | *Pending listening panel* | *Pending listening panel* | *BLOCKED* |

---

## 2. Side-by-Side Comparison Matrix — Kannada (`kn`)

| Metric | A. Edge-TTS Baseline *(Phase 0 + Phase 2A `atempo`)* | B. Indic Parler-TTS `bf16` *(Phase 0 + Phase 2A trim/`atempo`)* | C. IndicF5 `fp16` |
|---|---|---|---|
| **Execution Location** | Cloud (`edge-tts` → `gTTS` fallback) | **Local Offline GPU** (RTX 3050 6 GB) | Local Offline GPU *(not yet run)* |
| **Native Sample Rate** | 24 kHz (app stores **16 kHz**) | **44,100 Hz** (preserved in Phase 2A) | 24,000 Hz *(per repo code)* |
| **High-Freq Energy `> 8 kHz`** | **`0.000%`** | **`0.437% → 0.478%`** (after `atempo`) | *BLOCKED* |
| **95% Spectral Rolloff** | `4,298 Hz` | **`7,466 Hz`** | *BLOCKED* |
| **Pitch Expressiveness (`F0 std st`)** | `3.38 st` (`Sapna`) | **`3.50 st`** (`Anu`), **`4.59 st`** (`Suresh`), `4.24 st` (`Vidya`) | *BLOCKED* |
| **Dynamic Range (raw → old `DurationController`)** | `35.1 → 16.4 dB` (**`-18.7 dB` collapse**, **2 linear bugs**) | N/A | *BLOCKED* |
| **Dynamic Range (raw → new FFmpeg `atempo`)** | `63.79 → 61.06 dB` (**`-2.73 dB`**, **0 bugs**) | **`38.34 → 37.66 dB` (`-0.68 dB`, 0 bugs)** | *BLOCKED* |
| **Pronunciation CER (Whisper `small`)** | *Invalid (outputs Devanagari)* | *Invalid (outputs Devanagari)* | *BLOCKED* |
| **Distinct Same-Gender Voices** | **1M + 1F** (`0.167–0.190` w/ pitch shift) | **2M + 2F verified** (`0.230` diff same-gender) | *1 F prompt (`KAN_F_HAPPY_00001`, no transcript)* |
| **Emotion Support** | Flat (`±0.6 dB` volume hack) | **Officially emotion-tuned** (`calm < neutral < warm < energetic`) | Reference-audio conditioned |
| **Dead Air (raw → after `silence_trimmer.py`)** | `0.00–0.12 s` | `Anu`/`Suresh`: **`0.00–0.02 s`**; `Vidya`: **`1.101 s` → removed** | *BLOCKED* |
| **Rate Monotonicity (raw → after trim)** | Fixed SSML rate | **`11/11 → 11/11`** (`fast/slow = 0.831`) | *BLOCKED* |
| **Time-Fit Overflow (`>1.18×` raw slot, no pause abs.)** | `78.1%` (`mean 1.071 s`) | `79.2%` (`mean 1.311 s`) — *NLLB expansion problem* | *BLOCKED* |
| **Cold Load / RTF** | `0 s` / `0.630×` (cloud) | `103–113 s` / **`2.90–3.10×`** | *BLOCKED* |
| **Peak PyTorch VRAM** | `0 MB` | **`2.28–2.79 GiB`** | *BLOCKED* |
| **Human MOS (Native KN)** | *Pending listening panel* | *Pending listening panel* | *BLOCKED* |

---

## 3. Fair Multi-Metric Verdict (Interim — Pending IndicF5 Access + Human Listening)

- **No single winner is declared yet** because `IndicF5` could not be benchmarked (`403 GatedRepoError`) and blind native human listening MOS has not been completed.
- **On currently verified offline metrics:** **`Indic Parler-TTS` decisively outperforms `Edge-TTS`** on audio bandwidth (`>8 kHz`: `0.61%`/`0.44%` vs `0.00%`), true multi-speaker distinction (`0.230–0.235` vs `0.053–0.089` HI), real emotion steering, offline reproducibility, and Apache-2.0 licensing — **once paired with `silence_trimmer.py` and `duration_fit.py` (FFmpeg `atempo`).**
- **On speed & long-video latency:** **`Edge-TTS` remains ~4× faster** (`0.63–0.73× RTF` vs `2.9–3.1× RTF`), though vulnerable to cloud dropouts (`158` logged fallbacks).
- **On structural Kannada overflow:** Neither TTS engine solves it alone; **translation conciseness budgeting (`required_cps ≤ 14.5`)** is mandatory upstream.
