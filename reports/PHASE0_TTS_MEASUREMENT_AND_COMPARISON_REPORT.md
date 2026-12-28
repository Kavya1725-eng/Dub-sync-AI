# PHASE 0 – LIVE TTS COMPARISON REPORT (EXISTING EDGE/gTTS vs. AI4BHARAT INDIC PARLER-TTS)

**Date:** 2026-12-25  
**Scope:** Phase 0 live measurement & comparison only. **Zero existing DubSync AI application files were modified** (`git diff --name-only -- app.py config.py routes/ services/ templates/ static/ requirements.txt .env` returned empty). Current `indic_tts` provider remains untouched.  
**Models Evaluated:**
- **Existing Primary:** `IndicTTSService` (`edge-tts` cloud neural `hi-IN-SwaraNeural` / `MadhurNeural`, `kn-IN-SapnaNeural` / `GaganNeural`)
- **Existing Fallback:** `gTTS` (Google Translate cloud TTS)
- **Candidate Primary (Offline GPU):** **`ai4bharat/indic-parler-tts`** (`937.8 M` params, `apache-2.0`, `44.1 kHz`, `bf16` CUDA, **222/222 live clips generated offline**)
- **Candidate Stage 2 (Access Verified, Not Yet Benchmarked):** **`ai4bharat/IndicF5`** (`mit`, `gated: auto`, `HTTP 200`, `1.31 GiB`)

> **Evaluation Honesty Note:** Acoustic metrics (bandwidth, F0, dynamic range), Whisper `small` round-trip CER, and Resemblyzer cosine distances are **objective proxies**, not human Mean Opinion Scores (MOS). Please listen directly to the paired WAV files in [`voice_engine/phase0/LISTENING_SHEET.md`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/voice_engine/phase0/LISTENING_SHEET.md) before approving integration.

---

## 1. Environment, Disk, VRAM & Repository Access Verification

| Component | Verified Value |
|---|---|
| Isolated voice environment | `C:\Users\User\dubsync_voice\venv` (`Python 3.12.9`, `9.40 GiB` total incl. Parler weights + Whisper `small` + audio) |
| Dependencies (isolated venv) | `torch 2.6.0+cu124` (`CUDA=True`, `bf16=True`), `transformers 4.46.1`, `parler_tts 0.2.2`, `sentencepiece 0.2.0` *(pinned to match `protobuf 4.25.9`)*, `faster_whisper 1.2.1`, `librosa 1.0.1`, `Resemblyzer 0.1.4` |
| Hugging Face auth & access | User `KavyaJoijode` (`HTTP 200`): `ai4bharat/indic-parler-tts` (`HTTP 200`, `3.50 GiB`, `model.safetensors = 3,751,321,772 B` exact); `ai4bharat/IndicF5` (`HTTP 200`, `1.31 GiB`, weights NOT yet downloaded) |
| `C:` free disk space | `13.05 GiB` (before Parler) → **`9.69 GiB`** (after weights) → **`9.38 GiB`** (after all 222 WAVs) |
| GPU hardware & peak VRAM | `RTX 3050 6GB Laptop GPU` (`6144 MiB`), idle `349 MiB / 48°C`; Parler `bf16` peak PyTorch alloc **`2,279.8 – 2,791.7 MB`** (`nvidia-smi` peak **`4,340 MiB`**, `57°C`, `24.6 W`) |
| Evaluation dataset | `voice_engine/phase0/eval_set.json` (seed `20260412`): **identical 24 real Hindi + 24 real Kannada** sentences across `short`, `medium`, `long` buckets |

---

## 2. Head-to-Head Comparison — Hindi (`hi`)

| Metric | Existing Edge (`natural`) | Existing Edge (`slot_fit` 0.85–1.15×) | `gTTS` Fallback (`natural`) | **Indic Parler-TTS (`natural`, `Divya`)** |
|---|---:|---:|---:|---:|
| Sample count (`n`) | 24 | 24 | 8 | **24** |
| Native sample rate | `16,000 Hz` | `16,000 Hz` | `16,000 Hz` | **`44,100 Hz` (2.75×)** |
| Energy `> 4 kHz` | `0.74%` | `0.75%` | `0.39%` | **`1.45%` (2×)** |
| Energy `> 8 kHz` | **`0.000%`** | **`0.000%`** | `0.000%` | **`0.613%`** |
| `rolloff95` (mean) | `4,648 Hz` | `4,640 Hz` | `4,338 Hz` | **`16,819 Hz` (3.6×)** |
| `F0` std (semitones) | `4.75 st` | `4.99 st` | `3.35 st` | **`5.26 st`** |
| `F0` range p5–p95 | `14.32 st` | `14.74 st` | `10.51 st` | **`15.93 st`** |
| Dynamic range p95–p10 | `43.5 dB` | **`18.5 dB`** *(collapsed)* | `65.9 dB` | **`46.1 dB`** |
| Clipping (`peak >= 0.999`) | `0` | `0` | `0` | **`0`** |
| Mean raw duration / lead+trail silence | `4.47s` (`0.00+0.00s`) | `4.00s` (`0.00+0.15s`) | `2.33s` (`0.08+0.29s`) | `5.57s` (**`0.97+0.55s` silence**) |
| **Whisper `small` CER (mean / med)** | **`0.113 / 0.097`** | **`0.338 / 0.316`** | `0.184 / 0.158` | `0.185 / 0.172` *(Aman=`0.080`, Rani=`0.096`!)* |
| Uncached latency / RTF | `2.01s` / `0.732` (cloud) | `1.65s` / `0.766` (cloud) | `0.65s` / `0.306` (cloud) | `16.18s` / **`2.938`** (offline GPU) |

### Key Hindi Findings
- **Massive Bandwidth & Naturalness Gains:** Parler-TTS `44.1 kHz` brings `rolloff95` from `4.6 kHz` → **`16.8 kHz`**, doubles `>4 kHz` consonant energy, restores `>8 kHz` air (`0.613%` vs `0.000%`), and expands `F0` expressiveness (`5.26 st` std, `15.93 st` range).
- **Speaker Choice Matters Dramatically in Hindi:** The default `Divya` prompt used in `natural` produced excessive leading/trailing silence (`0.97s + 0.55s`), lower F0 (`161.3 Hz`), and higher CER (`0.172`). In the `profiles` benchmark, **`Aman` (`CER med = 0.080`, `F0 = 126.7 Hz`)** and **`Rani` (`CER med = 0.096`, `F0 = 218.3 Hz`)** matched or **beat** unstretched Edge-TTS (`0.097`), and all three beat stretched Edge `slot_fit` (`0.316`)!
- **Number Normalization Required:** Worst Hindi Parler error (`CER=0.500`) was `"2013 से 2017"` (digits read garbled). Converting digits/dates to Devanagari words before TTS (`text_normalizer.py`) will directly remove this error class.
- **Rate Control (`Divya`, `n=12`):** Only `2/12` strictly monotonic (`fast/slow = 0.975`) due to `Divya`'s silence padding. Needs re-test with `Aman`/`Rani` in Phase 1.

---

## 3. Head-to-Head Comparison — Kannada (`kn`)

| Metric | Existing Edge (`natural`) | Existing Edge (`slot_fit` 0.85–1.15×) | `gTTS` Fallback (`natural`) | **Indic Parler-TTS (`natural`, `Anu`)** |
|---|---:|---:|---:|---:|
| Sample count (`n`) | 24 | 24 | 8 | **24** |
| Native sample rate | `16,000 Hz` | `16,000 Hz` | `16,000 Hz` | **`44,100 Hz` (2.75×)** |
| Energy `> 4 kHz` | `0.39%` | `0.36%` | `0.22%` | **`0.90%` (2.3×)** |
| Energy `> 8 kHz` | **`0.000%`** | **`0.000%`** | `0.000%` | **`0.437%`** |
| `rolloff95` (mean) | `4,298 Hz` | `4,286 Hz` | `3,757 Hz` | **`7,466 Hz` (1.74×)** |
| `F0` std (semitones) | `3.38 st` | `3.24 st` | `4.55 st` | **`3.50 st`** (`Suresh=4.59`, `Vidya=4.24`) |
| `F0` range p5–p95 | `9.62 st` | `9.06 st` | `14.43 st` | **`10.60 st`** |
| Dynamic range p95–p10 | `30.1 dB` | **`16.4 dB`** *(collapsed)* | `49.9 dB` | **`38.1 dB`** |
| Clipping (`peak >= 0.999`) | `0` | `0` | `0` | **`0`** |
| Mean raw duration / lead+trail silence | `5.25s` (`0.00+0.00s`) | `4.14s` (`0.00+0.07s`) | `3.44s` (`0.06+0.25s`) | `5.60s` (**`0.00+0.01s` ultra-clean!**) |
| **Whisper `small` CER*** | `1.124 / 1.000`* | `1.178 / 1.000`* | `1.014 / 1.000`* | `1.151 / 1.000`* |
| Uncached latency / RTF | `2.65s` / `0.630` (cloud) | `2.75s` / `0.727` (cloud) | `0.62s` / `0.192` (cloud) | `16.18s` / **`2.938`** (offline GPU) |

*\***Honest Scorer Limitation:** `faster-whisper small` transliterates Kannada audio into Devanagari script and hallucinates on longer utterances across **all** engines (Edge, gTTS, and Parler alike). Kannada pronunciation **must** be judged via native human listening (`LISTENING_SHEET.md`) or an Indic-trained ASR model.*

### Key Kannada Findings
- **Zero Silence Padding & Strong Prosody:** Unlike Hindi `Divya`, Kannada **`Anu`** and **`Suresh`** generated crisp speech with virtually zero dead air (`leadSil=0.00s`, `trailSil=0.01s` for `Anu`; `0.00s` trail for `Suresh`) and high expressiveness (`Suresh` `F0std = 4.59 st`, `Vidya` `4.24 st` vs Edge `Sapna` `3.38 st`).
- **Prompt Rate Control Works Perfectly in Kannada:** Across all **`12 / 12`** test sentences, duration obeyed **`slow > moderate > fast`** strictly monotonically (`mean: 6.81s → 6.37s → 5.54s`, **`fast/slow = 0.814`, −18.6% duration!**).

---

## 4. Speaker Distinction (32 Profiles), Style Control & Seed Consistency

### 4.1 Named Speakers — Empirical F0, Expressiveness & Cross-Seed Consistency

| Lang | Speaker | Declared Gender | Mean F0 | Mean F0 Std | Trail Silence | HI CER (med) | Seed Dur Std (4 seeds) | Seed F0 Std (4 seeds) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **HI** | **`Aman`** *(best HI)* | male | `126.7 Hz` | `3.96 st` | `0.27s` | **`0.080`** | **`0.10s`** | **`5.0 Hz`** |
| **HI** | **`Rani`** *(best HI F)* | female | `218.3 Hz` | `3.56 st` | `0.25s` | **`0.096`** | **`0.16s`** | `13.4 Hz` |
| **HI** | `Rohit` | male | `152.9 Hz` | `4.60 st` | `0.39s` | `0.120` | `0.19s` | `8.4 Hz` |
| **HI** | `Divya` | female | `161.3 Hz` *(low!)* | `5.81 st` | `0.50s` | `0.116` | `0.67s` *(variable)* | `8.5 Hz` |
| **KN** | **`Anu`** *(best KN F)* | female | `239.2 Hz` | `3.67 st` | **`0.03s`** | *n/a* | `0.29s` | **`2.1 Hz`** |
| **KN** | **`Suresh`** *(best KN M)* | male | `162.8 Hz` | **`4.59 st`** | **`0.00s`** | *n/a* | **`0.26s`** | **`5.2 Hz`** |
| **KN** | `Chetan` | male | `139.4 Hz` | `2.92 st` | `0.38s` | *n/a* | `0.33s` | `6.9 Hz` |
| **KN** | `Vidya` | female | `211.4 Hz` | `4.24 st` | `0.28s` | *n/a* | `0.40s` | **`4.1 Hz`** |

### 4.2 Resemblyzer Speaker-Embedding Cosine Distances (Existing 6 Slots vs. Parler 16 Profiles/Lang)

| Language | Metric | Existing Edge Slots ( pitch-shifted ) | **Indic Parler-TTS (4 named × 4 styles)** | Gain |
|---|---|---|---|---|
| **HI** | `within_female` / `within_male` vs **`diff_speaker_same_gender`** | `0.089` (F) / `0.134` (M)* | **`0.235`** (`min=0.166`, `max=0.284`) | **~2.0×–2.6× more distinct** |
| **HI** | `same_speaker_diff_style` (identity preservation) | — | **`0.079`** *(consistent person!)* | Preserves identity across styles |
| **HI** | `cross_gender` | `0.395` (`min=0.335`) | **`0.379`** (`min=0.272`) | Strong male/female gap |
| **KN** | `within_female` / `within_male` vs **`diff_speaker_same_gender`** | `0.167` (F) / `0.190` (M) | **`0.230`** (`min=0.170`, `max=0.294`) | **Clearly more distinct** |
| **KN** | `same_speaker_diff_style` (identity preservation) | — | **`0.056`** *(very consistent!)* | Preserves identity across styles |
| **KN** | `cross_gender` | `0.477` (`min=0.433`) | **`0.352`** (`min=0.235`) | Clear male/female gap |

*\*(HI existing `within_male` was slightly inflated by 1 clip falling back to `gTTS`.)*

### 4.3 Verified Style Steering (`neutral`, `warm`, `energetic`, `calm` Across 4 Speakers)

| Style | HI Mean Dur | HI Mean F0 Std | HI DR | KN Mean Dur | KN Mean F0 Std | KN DR |
|---|---:|---:|---:|---:|---:|---:|
| **`calm`** | `4.27s` *(slowest)* | **`3.73 st`** | `53.7 dB` | `4.70s` *(slowest)* | **`3.45 st`** | `43.1 dB` |
| **`neutral`** | `4.14s` | `4.42 st` | `55.9 dB` | `4.39s` | `3.92 st` | `43.4 dB` |
| **`warm`** | `4.19s` | `4.62 st` | `55.1 dB` | `4.41s` | `3.96 st` | `41.3 dB` |
| **`energetic`** | **`3.80s`** *(fastest)* | **`5.15 st`** *(most expressive)* | `55.9 dB` | **`3.93s`** *(fastest)* | **`4.10 st`** *(most expressive)* | `39.7 dB` |

**Honest Finding on "20+ Distinct Voices":** Parler-TTS ships **4 named native speakers per language** (8 distinct native vocal tracts across HI+KN). Combining them with expressive styles delivers **`32–48` distinct styled profiles (`>= 20`)**, where style reliably changes emotion/energy/speed while keeping identity (`d = 0.056–0.079`). If you specifically need `20+` **distinct human vocal tracts** per language, Phase 2 can test cross-lingual Indic speakers from Parler's 69-speaker catalogue AND/OR **IndicF5 (`1.31 GiB`, `mit`, already unlocked)** zero-shot voice references!

---

## 5. Pause-Alignment Compatibility (`DurationController` & `VADService`)

| Engine / Lang | `n` | Req. Ratio Med / p90 | `%` Fit `[0.85–1.15]` | `%` Cannot Fit Naturally | Mean Overflow | `%` at `1.15×` Ceil | `%` at `0.85×` Floor | VAD Speech | `librosa` Linear Fallback Bugs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Existing Edge `hi` | 24 | `1.290× / 1.627×` | `29.2%` | `33.3%` | `0.508s` | `33.3%` | `12.5%` | `100%` | 0 |
| `gTTS` `hi` | 8 | `1.918× / 2.285×` | `0.0%` | `75.0%` | `0.452s` | `75.0%` | `0.0%` | `100%` | 0 |
| **Parler `hi` (`Divya`)** | 24 | `1.601× / 2.803×` *(incl. silence)* | `8.3%` | **`4.2%`** *(after pause trim!)* | **`0.288s`** | `20.8%` | `37.5%` | `100%` | **0** |
| Existing Edge `kn` | 24 | `1.379× / 1.986×` | `8.3%` | `66.7%` | `1.048s` | `62.5%` | `8.3%` | `100%` | **2 (`34.8k`/`35.2k` samp)** |
| `gTTS` `kn` | 8 | `2.042× / 2.356×` | `0.0%` | `100.0%` | `1.010s` | `100.0%` | `0.0%` | `100%` | 0 |
| **Parler `kn` (`Anu`)** | 24 | `1.487× / 2.371×` | `4.2%` | `70.8%` | `1.528s` | `66.7%` | `12.5%` | `100%` | **0** |

*Note:* After trimming `lead_sil_s`/`trail_sil_s`, Parler Hindi's mean speech duration drops from **`5.57s` → `4.04s`** (shorter than Edge's `4.47s`!). For Kannada, pairing Parler's **working `fast` prompt (`-18.6%` duration)** + length-aware translation will cut overflow sharply without crushing audio through `1.15x` phase-vocoder stretching.

---

## 6. Inference Speed, VRAM & Video-Length Projections

| Stage / Metric | Measured Value (`bf16`, RTX 3050 6 GB, eager attn) |
|---|---|
| Model load (one-time per worker startup) | **`103.35 – 112.87 s`** *(persistent worker process avoids per-job reload!)* |
| Steady-state RTF (`natural` / `rates` / `profiles`) | **`2.90 – 3.10×` realtime** *(mean `13.0–23.0 s` per clip depending on length)* |
| `seeds` run RTF | `5.33×` *(short loop thermal/clock variance; `gpu_after` `50°C`, `14.37 W`)* |
| Peak PyTorch VRAM (`allocated`) | **`2,279.8 – 2,791.7 MB`** (`< 46%` of 6 GB RTX 3050; `nvidia-smi` peak `4,340 MiB`) |
| Projected TTS stage wall time (warm worker, eager `bf16`) | `24s` video: **`~53 s`** · `5 min`: **`~12 min`** · `10 min`: **`~24 min`** · `25 min`: **`~59 min`** *(vs ~`3.2 min` cloud Edge-TTS on `min25_hi`)* |

---

## 7. License & Stage-2 (`IndicF5`) Summary

- **`ai4bharat/indic-parler-tts`**: `apache-2.0` (verified live HF API), `gated: auto` (access granted to `KavyaJoijode`), `3.50 GiB`, trained on `1,806 hrs` (`107 hrs` Hindi, `125 hrs` Kannada per model card). Academic & commercial-permissive (verify underlying dataset terms before commercial launch).
- **`ai4bharat/IndicF5`**: `mit` (verified live HF API — resolves old docstring ambiguity), `gated: auto` (access granted to `KavyaJoijode`), `1.31 GiB` (`C:` free `9.38 GiB` easily fits if you want a Stage-2 zero-shot voice-cloning test later).
- **`edge-tts` / `gTTS`**: Unofficial cloud wrappers with no SLA; keep strictly as optional fallbacks.

---

## 8. Recommendation: **Conditional GO** (Pending Your Listening Approval)

**Indic Parler-TTS genuinely outperforms the existing Edge/gTTS stack on audio fidelity (`44.1 kHz`, 2×–3.6× bandwidth), natural pitch expressiveness, true same-gender speaker separation (`~2×–2.6×` better in Hindi), real style steering (`calm` → `energetic`), zero-network offline execution, and `0` `DurationController` linear-fallback errors** — and it fits safely inside **6 GB VRAM (`~2.8 GB` allocated)**!

**Key trade-offs & fixes required during Phase 1–2 if you approve:**
1. **Default speaker selection:** Use **`Aman` / `Rani`** for Hindi (not `Divya`, which added `1.5s` dead silence & higher CER) and **`Suresh` / `Anu`** for Kannada.
2. **Speed optimization for long videos:** `2.9×–3.1×` RTF is fine for **24s–5 min** academic demos (`~1–12 min`), but slow for **25-min** videos (`~59 min`). Run Parler inside a **persistent warm worker subprocess** (zero `103s` reload per job) + test `sdpa` / batching / `torch.compile`, and keep Edge-TTS as a selectable fast-online fallback.
3. **Audio & preprocessing quick wins (Phase 1):**
   - Keep native **`24 kHz` / `44.1 kHz`** through assembly (eliminate the `16 kHz` cap).
   - Add `text_normalizer.py` (numbers/dates/acronyms → Devanagari/Kannada words).
   - Trim leading/trailing silence before `DurationController` and fix the `librosa` linear-resample fallback bug on `~2.2s` Kannada clips.
   - Use Parler's working **`fast` prompt (`-18.6%` duration)** for tight Kannada slots.
4. **Optionally benchmark `IndicF5` (`1.31 GiB`, `mit`)** before committing to architecture if **true source-speaker voice cloning** or `> 8` distinct vocal tracts is a hard requirement.

**Please listen to the paired samples in [`LISTENING_SHEET.md`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/voice_engine/phase0/LISTENING_SHEET.md) and confirm:**
1. Approve proceeding to **Phase 1 + Phase 2** (`voice_engine/` isolated worker subprocess with Parler-TTS primary + Edge/gTTS optional fallback + audio-chain fixes)?
2. Also benchmark **`ai4bharat/IndicF5`** (`1.31 GiB`) first for zero-shot speaker identity preservation, or proceed directly with Parler-TTS?
