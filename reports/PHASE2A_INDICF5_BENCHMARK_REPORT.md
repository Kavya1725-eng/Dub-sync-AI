# PHASE 2A — `ai4bharat/IndicF5` Installation, Preprocessing Benchmark & Status Report

**Date:** 2026-12-26  
**Project:** DubSync AI — Lip-Sync Oriented Automatic Video Dubbing with Pause Alignment  
**Environment Used:** `C:\Users\User\dubsync_voice\venv` (Python 3.12.9, PyTorch `2.6.0+cu124`, CUDA `True`, `bf16=True`, `transformers 4.46.1`, `numpy 2.5.5`, `scipy 1.18.1`, `librosa 1.0.1`)  
**Hardware:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` total, `487 MiB` used / `5,515 MiB` free idle, `38°C`), Disk `C:` **`9.67 GiB` free**  
**Main Application Modified:** **NO** (strictly isolated; zero changes to `app.py`, `config.py`, `routes/`, `services/`, `templates/`, `static/`, `requirements.txt`, `.env`, or PostgreSQL)

---

## 1. Executive Summary & Blocker Status

> [!IMPORTANT]
> **`ai4bharat/IndicF5` live inference benchmarking is BLOCKED at Hugging Face gated-repository authentication (`403 GatedRepoError`).** No fake or estimated IndicF5 synthesis scores are reported below.

| Component | Status | Verified Result |
|---|---|---|
| **Pre-flight Disk / GPU / Env Check** | ✅ Complete | `9.67 GiB` free on `C:`, RTX 3050 idle `5,515 MiB` free (`38°C`), `IndicF5` repo size **`1.31 GiB`** (`model.safetensors = 1,337.80 MiB`) |
| **Hugging Face Access (`KavyaJoijode`)** | ⛔ **BLOCKED** | `ai4bharat/indic-parler-tts`: **`OK`**; `ai4bharat/IndicF5`: **`403 GatedRepoError`** on `config.json` (`auth_check` failed) |
| **IndicF5 Dependency Compatibility** | ⚠️ Audited (no installs run) | `transformers 4.46.1` satisfies `<4.50`. **Conflict:** upstream `requirements.txt` pins `numpy<=1.26.4`, while isolated venv has **`numpy 2.5.5`**. 11 missing pure-Python inference packages resolve cleanly via `--no-deps` dry-run without downgrading `numpy`/`torch`/`transformers`/`parler_tts` |
| **IndicF5 Weights Download & CUDA Inference** | ⛔ **NOT EXECUTED** | Blocked by `403 GatedRepoError`; awaiting user license acceptance at `https://huggingface.co/ai4bharat/IndicF5` |
| **Isolated Preprocessing Modules (4)** | ✅ Complete & Benchmarked | `text_normalizer.py`, `silence_trimmer.py`, `duration_fit.py`, `audio_quality_analyzer.py` tested on real Phase 0 Edge-TTS + Indic Parler-TTS WAVs |
| **Official Prompt Speaker Audit** | ✅ Complete | 7 official WAV prompts inspected; **0 native Hindi prompts**, **0 Kannada male prompts**, and **2 Punjabi prompts are likely the same speaker** (`cosine_dist = 0.0627`) |
| **Reproducible `bench_indicf5.py`** | ✅ Ready | Pre-wired for exact 48 Phase 0 sentences; runs immediately once HF access is granted |

---

## 2. `ai4bharat/IndicF5` Repository & Compatibility Audit

- **Repository:** `ai4bharat/IndicF5` (commit SHA `fb652a96e508`, `gated: auto`, `private: False`)
- **Model License:** **`mit`** (confirmed via HF `card_data.license`)
- **Training Data (per `temp/IndicF5_repo/README.md`):** 1,417 hours from **Rasa**, **IndicTTS**, **LIMMITS**, and **IndicVoices-R** *(individual dataset licenses must be verified before commercial cloning/redistribution)*
- **Supported Languages (11):** Assamese, Bengali, Gujarati, **Hindi**, **Kannada**, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu
- **Total Download Size:** **`1.31 GiB`** (`model.safetensors = 1,337.80 MiB`; leaving `~8.36 GiB` free on `C:` after download)
- **Native Output Rate:** `24,000 Hz` (`hop_length=256`, `nfe_step=32`, `cfg_strength=2.0`, `chunk_text(max_chars=135)`)
- **Missing Inference Dependencies (Dry-Run Verified — NOT yet installed):**
  `accelerate-1.16.0`, `cached_path-1.8.10`, `ema-pytorch-0.8.6`, `hydra-core-1.3.8`, `jieba-0.42.1`, `pydub-0.25.1`, `pypinyin-0.56.0`, `torchdiffeq-0.2.5`, `transformers-stream-generator-0.0.5`, `vocos-0.1.0`, `x-transformers-2.35.24`
- **Excluded Unnecessary / Conflicting Pins:**
  - `numpy<=1.26.4` (**conflict** with `numpy 2.5.5` / `scipy 1.18.1` — must NOT blindly downgrade inside Parler venv!)
  - `wandb` and `bitsandbytes` (not required for inference)
- **FFmpeg Discovery Note:** System PATH resolves `ffmpeg` to a broken `panda3d_tools` shim (`WinError 623`). `duration_fit.py` explicitly resolves DubSync AI's working **FFmpeg v7.1** executable at `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe`.
- **Whisper Scorer Note:** Attempted default HF cache download of `faster-whisper-small` left a `268 MB` `.incomplete` blob, which was caught and **deleted** to protect `C:` disk space. Scoring switched to the already-cached `faster-whisper-small` inside `C:\Users\User\dubsync_voice\hf_cache\whisper` (`cpu/int8`, zero new download; CUDA mode threw `cublas64_12.dll` missing).

### Exact Action Required to Unblock IndicF5 Benchmarking
1. Open `https://huggingface.co/ai4bharat/IndicF5` while signed into Hugging Face account **`KavyaJoijode`**.
2. Accept the gated-repository access terms.
3. Run:
   ```powershell
   C:\Users\User\dubsync_voice\venv\Scripts\python.exe voice_engine\phase2a\bench_indicf5.py --check
   ```
4. Once `hf_access_granted: true`, install the 11 lightweight deps (`--no-deps` safe pass after inspecting `einops`/`torch` compatibility) and execute `bench_indicf5.py --run all` with authorized reference audio + exact transcript.

---

## 3. Experimental Preprocessing Modules — Measured Results (Phase 2A)

All 4 experimental modules were executed against the **real Phase 0 audio corpus** (32 Edge/gTTS HI + 32 Edge/gTTS KN + 24 Parler HI + 24 Parler KN + 32 Parler profiles + 23 Parler rate triplets). Results saved to [preprocessing_eval.json](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/voice_engine/phase2a/results/preprocessing_eval.json).

### 3.1 `text_normalizer.py` (Hindi & Kannada ITN)
- **Eval-set coverage (`48` Phase 0 sentences):**
  - **Hindi:** **`9 / 24`** sentences normalized (`2013`, `2017`, `10`, Devanagari danda `।`, ellipsis `...` → `,`).
  - **Kannada:** **`7 / 24`** sentences normalized (`2013`, `10`, acronyms **`NYU` → `ಎನ್ ವೈ ಯು`**, **`AQI` → `ಎ ಕ್ಯೂ ಐ`**, ellipsis `...` → `,`).
- **Stress cases verified:**
  - HI: `₹500`, `12.5%`, `15/08/2026`, `9:30 AM`, `25 min`, `6 GB`, `10 km`, Devanagari digits `२०१३`/`२०१७`, 10-digit phone number → clean spoken Devanagari.
  - KN: `₹500`, `12.5%`, `15/08/2026`, `9:30 AM`, `25 min`, `6 GB`, `10 km`, `NYU`, `AQI` → clean spoken Kannada.
- **Honest linguistic limitation found:** Case-suffix sandhi in Kannada (e.g., `2013 ರಲ್ಲಿ` currently expands to `ಎರಡು ಸಾವಿರದ ಹದಿಮೂರು ರಲ್ಲಿ` instead of fused spoken `ಹದಿಮೂರರಲ್ಲಿ`). Refine in Phase 2B before production integration.

### 3.2 `silence_trimmer.py` (Consonant-Safe Edge Trimming, `45 ms` Onset / `65 ms` Decay Margin)
| Parler Speaker (8 clips each) | Mean Raw Dur (s) | Mean Trimmed Dur (s) | Lead Removed (s) | Trail Removed (s) | Total Dead Air Removed |
|---|---:|---:|---:|---:|---:|
| **HI `Aman` (M)** | 3.734 | 3.318 | 0.211 | 0.206 | 0.417 s |
| **HI `Divya` (F)** | **4.920** | **3.187** | **1.278** | **0.454** | **1.732 s (`-35.2%`)** |
| **HI `Rani` (F)** | 3.622 | 3.227 | 0.201 | 0.194 | 0.395 s |
| **HI `Rohit` (M)** | 4.124 | 3.414 | 0.375 | 0.335 | 0.710 s |
| **KN `Anu` (F)** | 3.924 | 3.901 | **0.000** | 0.023 | 0.023 s |
| **KN `Chetan` (M)** | 3.895 | 3.436 | 0.116 | 0.343 | 0.459 s |
| **KN `Suresh` (M)** | 3.847 | 3.847 | **0.000** | **0.000** | **0.000 s** |
| **KN `Vidya` (F)** | **5.763** | **4.662** | **0.872** | **0.229** | **1.101 s (`-19.1%`)** |

**Impact on Parler Natural Timing & Rate Control:**
- **HI `natural` (`Divya`, n=24):** mean duration **`5.568 s → 4.124 s`** (max lead removed `1.736 s`); clips exceeding `1.18×` raw slot dropped **`18/24 → 14/24`**.
- **HI rate-prompt monotonicity (`Divya`, 12 triplets):** jumped **`2/12 → 6/12` (`3×`)**, `mean fast/slow` **`1.022 → 0.908`**!
- **KN rate-prompt monotonicity (`Anu`, 11 complete triplets):** preserved **`11/11 → 11/11`** (`mean fast/slow = 0.831`).
- **KN `natural` (`Anu`, n=24):** `mean lead removed = 0.000 s`, `raw >1.18× slot = 19/24` unchanged — **re-confirming Kannada overflow is translation length/CPS, not silence padding.**

### 3.3 `duration_fit.py` (Single-Pass FFmpeg `atempo` at Native SR) vs Old `DurationController`
| Group | Native SR Preserved | DR Before → After (dB) | `e>8kHz` Before → After (%) | HI Whisper `small` CER Med (Before → After) | HI CER Mean (Before → After) | Clipped | `np.interp` Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Old `DurationController` — Edge HI** *(Phase 0)* | 16 kHz | **`49.1 → 18.5` (`-30.6 dB`!)** | 0.000 → 0.000 | **`0.121 → 0.316` (`+0.195`!)** | `0.113 → 0.338` | 0 | 0 |
| **New `atempo` — Edge HI** *(n=32 incl. gTTS)* | **100%** (16 kHz) | **`62.17 → 61.31` (`-0.86 dB`)** | 0.000 → 0.000 | **`0.1396 → 0.1488` (`+0.0092`)** | `0.1951 → 0.2056` | **0** | **0** |
| **Old `DurationController` — Edge KN** *(Phase 0)* | 16 kHz | **`35.1 → 16.4` (`-18.7 dB`!)** | 0.000 → 0.000 | *(invalid KN scorer)* | — | 0 | **2 bugs** |
| **New `atempo` — Edge KN** *(n=32 incl. gTTS)* | **100%** (16 kHz) | **`63.79 → 61.06` (`-2.73 dB`)** | 0.000 → 0.000 | *(invalid KN scorer)* | — | **0** | **0** |
| **New `atempo` — Parler HI** *(n=24, trimmed)* | **100% (`44.1 kHz`)** | **`42.61 → 42.82` (`+0.21 dB`)** | **`0.612 → 0.646`** | `0.2661 → 0.2945` (`+0.0284`) | **`0.3093 → 0.3006` (`-0.0087`)** | **0** | **0** |
| **New `atempo` — Parler KN** *(n=24, trimmed)* | **100% (`44.1 kHz`)** | **`38.34 → 37.66` (`-0.68 dB`)** | **`0.437 → 0.478`** | *(invalid KN scorer)* | — | **0** | **0** |

> **Honest Scorer Note:** Phase 2A `parler_hi` raw CER (`0.2661` med) used `beam_size=1`, `vad_filter=False` on trimmed `Divya` clips (so it is higher in absolute value than Phase 0's `0.172`). The **controlled before-vs-after delta under identical settings** (`-0.0087` mean / `+0.0284` med for Parler HI; **`+0.0092` med for Edge HI vs `+0.195` old**) is the valid distortion comparison. **Kannada CER is intentionally NOT reported** because `faster-whisper small` transliterates Kannada into Devanagari script.

---

## 4. Official `IndicF5` Prompt Audit & 20+ Speaker Feasibility

All 7 WAV files bundled in `temp/IndicF5_repo/prompts/` (`48 kHz`, mono) were inspected and encoded with Resemblyzer (`official_prompts_speaker_audit.json`):

| Prompt File | Language | Duration | Peak / RMS | Distinctness Finding |
|---|---|---:|---:|---|
| `KAN_F_HAPPY_00001.wav` | Kannada (F) | 11.57 s | 0.168 / 0.0293 | Distinct (`0.210–0.388` from others). **No bundled transcript file!** |
| `MAR_F_HAPPY_00001.wav` | Marathi (F) | 4.85 s | 0.283 / 0.0371 | `0.1480` vs `MAR_F_WIKI_00001` (borderline — below `0.16` threshold!) |
| `MAR_F_WIKI_00001.wav` | Marathi (F) | 5.99 s | 0.501 / 0.0647 | Distinct from cross-lang (`0.192–0.351`) |
| `MAR_M_WIKI_00001.wav` | Marathi (M) | 8.72 s | 0.501 / 0.0704 | Clearly distinct male (`0.350–0.389`) |
| `PAN_F_HAPPY_00001.wav` | Punjabi (F) | 8.10 s | 0.265 / 0.0247 | **`0.0627` vs `PAN_F_HAPPY_00002` → likely SAME speaker!** (Transcript in README) |
| `PAN_F_HAPPY_00002.wav` | Punjabi (F) | 6.91 s | 0.257 / 0.0235 | Likely duplicate identity of `PAN_F_HAPPY_00001` |
| `TAM_F_HAPPY_00001.wav` | Tamil (F) | 6.29 s | 0.314 / 0.0518 | Distinct (`0.178–0.350`) |

**Key Findings for Achieving 20+ Genuinely Distinct Voices:**
1. Bundled `IndicF5` prompts contain **0 native Hindi references** and **0 Kannada male references**. Using Marathi/Punjabi references for Hindi dubbing risks subtle cross-lingual accent bleed.
2. Counting prompt files blindly overcounts identities (`PAN_F_HAPPY_00001` & `00002` = cosine distance **`0.0627`**).
3. **Speaker-embedding thresholds (e.g., `0.16`) remain experimental** until validated against blind native human ABX listening.
4. Real path to **20–24 distinct identities** remains:
   - **8 verified Tier-1 Parler-TTS speakers** (`4 HI + 4 KN`, Phase 0 measured)
   - **+ Tier-2 cross-lingual Parler-TTS speakers** (audit required!)
   - **+ Tier-3 consented native HI/KN voice-actor recordings** (`5–12 s` clean `24/48 kHz` WAV + exact transcript + signed release) for `IndicF5` zero-shot conditioning.

---

## 5. Acceptance Criteria Checklist (Phase 2A)

| Criterion | Edge-TTS Baseline | Indic Parler-TTS | IndicF5 |
|---|---|---|---|
| Natural human-like speech | Verified proxy (flat prosody) | Verified proxy (richer F0/44.1 kHz); **needs human MOS** | ⛔ Blocked (`403 GatedRepoError`) |
| Native HI/KN pronunciation | HI CER med `0.113` (raw); KN human audit pending | HI CER med `0.172–0.185` (raw; digits fail w/o ITN); KN human audit pending | ⛔ Blocked |
| Stable speaker identity | Poor same-gender (`0.053`–`0.089` HI) + `158` fallbacks | Strong (`0.230–0.235` diff same-gender vs `0.056–0.079` style) | ⛔ Blocked |
| Expressive controlled emotion | No (`±0.6 dB` volume hack) | Yes (`calm < neutral < warm < energetic` measured) | ⛔ Blocked |
| Low speech distortion (time-fit) | ❌ Old `DR -30.6 dB` / ✅ New `atempo -0.86 dB` | ✅ New `atempo +0.21 dB HI / -0.68 dB KN`, `0` clipped | ⛔ Blocked |
| Unexpected silence / clipping | Low silence, `0` clipped | ⚠️ `Divya`/`Vidya` dead air **fixed by `silence_trimmer.py`** | ⛔ Blocked |
| Acceptable GPU VRAM (6 GB) | 0 MB (cloud) | ✅ **`2.28–2.79 GiB` PyTorch peak** | ⛔ Blocked |
| Reproducible results | Cloud-dependent (network drops) | ✅ Offline (`100%` local, fixed seeds) | ⛔ Blocked |

**Next Step:** Do NOT integrate into DubSync AI yet. Accept `ai4bharat/IndicF5` gated terms at Hugging Face so the blocked IndicF5 rows above can be executed with real measured data.
