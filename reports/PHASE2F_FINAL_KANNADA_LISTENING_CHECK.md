# PHASE 2F — Final Kannada Listening Check (`C0` vs `C4`)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Interactive Listening Interface:** [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html)  
**Source Metrics JSON:** [phase2f_performance_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/results/phase2f_performance_results.json)  
**Audio Root:** `C:\Users\User\dubsync_voice\work\audio\phase2f_perf\`  
**Human Evaluation Status:** **PENDING** (zero human scores or Kannada ASR CER fabricated)  
**Kannada Automated ASR CER:** **BLOCKED** (no verified native Kannada ASR model cached locally; `faster-whisper small` emits Devanagari for Kannada audio)

---

## 1. Pair Equivalence Verification (`6/6` PASS)

Read-only verification performed directly on `phase2f_performance_results.json` and WAV file headers (`wave.open`) comparing `C0_baseline_fp32_nfe32` vs `C4_refcache_bf16_nfe16`:

| Check | Result | Verified Detail |
|---|---|---|
| Exact `(speaker_id, seg_idx)` keys match | **PASS (`6/6`)** | `SPEAKER_00_HOST` & `SPEAKER_01_GUEST` × `s00`, `s14`, `s22` |
| Identical target Kannada text | **PASS (`6/6`)** | `c0.text == c4.text` exact Unicode match on every pair |
| Identical slot duration & bucket | **PASS (`6/6`)** | `1.52 s` (`short`), `2.50 s` (`medium`), `5.22 s` (`long`) |
| Identical short-utterance floor state | **PASS (`6/6`)** | `floor_applied = false` on all 6 Kannada pairs |
| Identical derived English reference WAV | **PASS (`6/6`)** | `SPEAKER_00_HOST_clean.wav` (`7.65 s`), `SPEAKER_01_GUEST_clean.wav` (`4.03 s`) |
| Identical WAV encoding | **PASS (`14/14`)** | `24,000 Hz`, mono (`1 ch`), `16-bit PCM` (12 generated + 2 refs) |
| All 3 audio variants present on disk | **PASS (`36/36`)** | Limited (`*.wav`), Trimmed (`*_trim.wav`), Duration-Fit (`*_fit.wav`) exist for both `C0` and `C4` |
| Random seed & post-processing guardrails | **PASS (`6/6`)** | `seed=20260412`, `B_deva_phonetic`, `-1.0 dBTP` soft-knee limiter, conditional `+0.50 s` pause borrow |

> **Verified minor boundary difference (`256 samples = 10.67 ms`):** Every `C0` limited WAV is exactly `256` samples (`512` bytes, 1 mel hop at `HOP=256`, `24 kHz`) longer than its `C4` counterpart (`mel.shape[1]` vs `aud.shape[-1] // HOP` slice index in `infer_process` vs `run_single_cached`). It is uniform across all 6 pairs and does not truncate speech.

---

## 2. The Six Kannada Comparison Pairs

### Original English Speaker References (Verified Clean Slices)
| Speaker | Derived Clean Reference | Slice & Acoustics | ASR-Verified Reference Transcript |
|---|---|---|---|
| `SPEAKER_00_HOST` (female-presenting) | `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav` | `[1.40–9.05 s]`, `7.65 s`, `24 kHz` mono, `F0 med 207.73 Hz`, `SNR 26.41 dB` | `"Hello, and welcome back to the podcast. If you're new here, my name is Sheena. I'm your host, and today we're joined by the wonderful Dr. Sana Sajan."` |
| `SPEAKER_01_GUEST` (female-presenting) | `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_01_GUEST_clean.wav` | `[4.25–8.28 s]`, `4.03 s`, `24 kHz` mono, `F0 med 199.50 Hz`, `SNR 28.24 dB` | `"I'm so excited to be here because, you know, it's just every day."` |

*(Raw un-sliced originals remain untouched at `D:\projects\DubSync AI\speaker_voice_profiles\speaker_00_reference.wav` and `speaker_01_reference.wav`; they contain intro/turn-switch segments, so the listening interface plays the verified clean slices used during synthesis.)*

### Pair Inventory & Measured Objective Comparison (`C0` vs `C4`)

| Pair ID | Speaker · Seg (Bucket, Slot) | Target Kannada Text & Provenance | English Source Sentence (`eval_set.json`) | Config | Dur (s) | Wall (s) / RTF | TP (dBTP) | DR (dB) | F0 Med (Hz) / Std (st) | Sim Own / Margin | Strict / Final Ovf (s) |
|---|---|---|---|---|---:|---|---:|---:|---|---:|---:|
| **`KN-P1`** | `HOST` · `s00` (`short`, `1.52 s`) | `ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.` *(eval_set original)* | *The election campaign was going on.* | `C0` | `1.7387` | `9.282 / 5.338×` | `-2.26` | `76.44` | `210.14 / 2.863` | `0.7844 / +0.2076` | `0.0064 / 0.0064` |
| | | | | `C4` | `1.7280` | `2.113 / 1.223×` | `-4.78` | `76.73` | `210.14 / 2.844` | `0.7695 / +0.2341` | `0.0000 / 0.0000` |
| **`KN-P2`** | `HOST` · `s14` (`medium`, `2.50 s`) | `ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.` *(Phase 2E revised)* | *world was different, then I graduated almost 10 years ago.* | `C0` | `3.3173` | `10.900 / 3.286×` | `-2.08` | `32.42` | `206.53 / 4.997` | `0.8003 / +0.1852` | `0.1625 / 0.0028` *(borrow)* |
| | | | | `C4` | `3.3067` | `2.358 / 0.713×` | `-2.13` | `33.18` | `205.34 / 5.014` | `0.7949 / +0.1731` | `0.1694 / 0.0077` *(borrow)* |
| **`KN-P3`** | `HOST` · `s22` (`long`, `5.22 s`) | `ತರಗತಿಯಲ್ಲಿ ಅವಳನ್ನ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಸಂಕೋಚ. ಹೇಗೆ ಕೇಳಲಿ?` *(Phase 2E revised)* | *say I have a question in a class, and I wanted to ask her if I'm feeling super shy and uncomfortable. How do I do it? When you go* | `C0` | `4.2240` | `12.376 / 2.930×` | `-1.47` | `57.36` | `205.34 / 2.672` | `0.8254 / +0.1577` | `0.0000 / 0.0000` |
| | | | | `C4` | `4.2133` | `2.768 / 0.657×` | `-1.38` | `59.29` | `198.92 / 2.722` | `0.8341 / +0.1738` | `0.0000 / 0.0000` |
| **`KN-P4`** | `GUEST` · `s00` (`short`, `1.52 s`) | `ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.` *(eval_set original)* | *The election campaign was going on.* | `C0` | `2.0373` | `6.211 / 3.049×` | `-3.70` | `77.78` | `216.30 / 5.171` | `0.7713 / +0.0994` | `0.0084 / 0.0084` |
| | | | | `C4` | `2.0267` | `1.652 / 0.815×` | `-2.94` | `77.47` | `217.55 / 5.015` | `0.7640 / +0.1044` | `0.0106 / 0.0106` |
| **`KN-P5`** | `GUEST` · `s14` (`medium`, `2.50 s`) | `ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.` *(Phase 2E revised)* | *world was different, then I graduated almost 10 years ago.* | `C0` | `3.8933` | `7.745 / 1.989×` | `-2.38` | `42.99` | `196.07 / 3.758` | `0.7878 / +0.0595` | `0.6303 / 0.1303` *(borrow)* |
| | | | | `C4` | `3.8827` | `2.029 / 0.523×` | `-3.32` | `43.64` | `197.21 / 3.491` | `0.7897 / +0.0596` | `0.6296 / 0.1296` *(borrow)* |
| **`KN-P6`** | `GUEST` · `s22` (`long`, `5.22 s`) | `ತರಗತಿಯಲ್ಲಿ ಅವಳನ್ನ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಸಂಕೋಚ. ಹೇಗೆ ಕೇಳಲಿ?` *(Phase 2E revised)* | *say I have a question in a class, and I wanted to ask her if I'm feeling super shy and uncomfortable. How do I do it? When you go* | `C0` | `4.9600` | `9.132 / 1.841×` | `-2.50` | `47.85` | `188.30 / 3.591` | `0.8067 / +0.0937` | `0.0000 / 0.0000` |
| | | | | `C4` | `4.9493` | `2.211 / 0.447×` | `-2.83` | `43.34` | `201.82 / 3.791` | `0.8075 / +0.0951` | `0.0000 / 0.0000` |

### Exact Speedup & Acoustic Delta Summary Across These 6 Pairs
- **Per-pair speedups (`C0 / C4` wall time):** `KN-P1`: **`4.39×`** · `KN-P2`: **`4.62×`** · `KN-P3`: **`4.47×`** · `KN-P4`: **`3.76×`** · `KN-P5`: **`3.82×`** · `KN-P6`: **`4.13×`** (`55.65 s → 13.13 s` total, **`4.24×`** across the 6 Kannada clips).
- **Specific items worth extra listening attention:**
  - **`KN-P1` (`HOST s00`):** `C4` true peak is `2.52 dB` quieter (`-4.78` vs `-2.26 dBTP`) — listen for onset crispness and perceived loudness.
  - **`KN-P5` (`GUEST s14`):** Tightest speaker margin (`+0.0595` / `+0.0596`) and `0.13 s` final overflow even with `+0.50 s` pause borrow — check the **Duration-Fit** toggle in the HTML UI for any rushed syllables.
  - **`KN-P6` (`GUEST s22`):** Largest measured acoustic delta — `F0 med` shifted `188.30 → 201.82 Hz` (`+1.20 st`, closer to `GUEST` reference `199.50 Hz`) and `DR` shifted `47.85 → 43.34 dB` (`-4.51 dB`). Check naturalness, emotion, and question-final intonation on `ಹೇಗೆ ಕೇಳಲಿ?`.

---

## 3. Exact WAV Paths

| Pair | C0 Limited (`C:\Users\User\dubsync_voice\work\audio\phase2f_perf\C0_baseline_fp32_nfe32\`) | C4 Limited (`C:\Users\User\dubsync_voice\work\audio\phase2f_perf\C4_refcache_bf16_nfe16\`) |
|---|---|---|
| `KN-P1` | `SPEAKER_00_HOST_kn_s00.wav` *(83,500 B)* | `SPEAKER_00_HOST_kn_s00.wav` *(82,988 B)* |
| `KN-P2` | `SPEAKER_00_HOST_kn_s14.wav` *(159,276 B)* | `SPEAKER_00_HOST_kn_s14.wav` *(158,764 B)* |
| `KN-P3` | `SPEAKER_00_HOST_kn_s22.wav` *(202,796 B)* | `SPEAKER_00_HOST_kn_s22.wav` *(202,284 B)* |
| `KN-P4` | `SPEAKER_01_GUEST_kn_s00.wav` *(97,836 B)* | `SPEAKER_01_GUEST_kn_s00.wav` *(97,324 B)* |
| `KN-P5` | `SPEAKER_01_GUEST_kn_s14.wav` *(186,924 B)* | `SPEAKER_01_GUEST_kn_s14.wav` *(186,412 B)* |
| `KN-P6` | `SPEAKER_01_GUEST_kn_s22.wav` *(238,124 B)* | `SPEAKER_01_GUEST_kn_s22.wav` *(237,612 B)* |

*(Each file also has sibling `*_trim.wav` and `*_fit.wav` variants selectable directly in the HTML interface.)*

---

## 4. Human Evaluation Rubric (No Scores Pre-Filled)

Rate **C0** and **C4** separately using closed-back headphones in a quiet environment (use the **Blind mode** toggle in [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) if you want unbiased A/B playback before revealing labels):

| Pair | Speaker · Seg | Preferred (`C0`/`C4`/`Tie`/`Bad`) | C0 Pron / Nat / ID / Emo / Pause (1–5) | C4 Pron / Nat / ID / Emo / Pause (1–5) | Missing / Repeated (`C0` / `C4`) | Audible Artefacts (`C0` / `C4`) | Notes |
|---|---|---|---|---|---|---|---|
| `KN-P1` | `HOST · s00` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |
| `KN-P2` | `HOST · s14` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |
| `KN-P3` | `HOST · s22` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |
| `KN-P4` | `GUEST · s00` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |
| `KN-P5` | `GUEST · s14` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |
| `KN-P6` | `GUEST · s22` | `PENDING` | `— / — / — / — / —` | `— / — / — / — / —` | `— / —` | `— / —` | |

### Scoring Anchors
1. **Kannada pronunciation (`1–5`):** Accuracy of conjunct consonants, vowel length, retroflex sounds, and natural spoken phrasing.
2. **Naturalness (`1–5`):** Human-like flow vs synthetic/flat/choppy delivery.
3. **Voice identity (`1–5`):** Recognisability relative to the derived English reference slice (note: cross-lingual voice match is perceptual, not proved by Resemblyzer alone).
4. **Emotional delivery (`1–5`):** Match to source tone (declarative statement on `s00`/`s14`; shy, inquisitive question on `s22`).
5. **Pause quality (`1–5`):** Natural comma/period phrasing without dead air or cut-off endings.
6. **Missing or repeated words:** Flag any omitted syllable/word, duplicated word, or slurred phrase.
7. **Audible artefacts:** Flag metallic/robotic ringing, muffled/buzzy BF16 distortion, clipping, clicks/pops, or dead air.

---

## 5. How to Use the Listening Interface
1. Open [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) in Chrome or Edge.
2. *(Optional)* Click **Mode: Labeled (C0 / C4)** to switch to randomized **Blind (Sample A / B)** mode before listening.
3. Play the **Original English Reference**, then play **C0** and **C4** separately (the interface auto-pauses the previous player so tracks never overlap).
4. Switch **Audio variant** between **Limited (Full)**, **Trimmed**, and **Duration-Fit** to inspect raw synthesis vs timeline-fitted speech (especially on `KN-P2` and `KN-P5`).
5. Enter your scores and click **Export JSON**, **Export CSV**, or **Copy MD Table** to record your actual human evaluation.

---

## 6. Environment Protection & Stop Gate
- **Modified files:** Only the two new Phase 2F listening deliverables (`reports/PHASE2F_FINAL_KANNADA_LISTENING_CHECK.md` and `voice_engine/phase2f/phase2f_kannada_listening.html`).
- **Untouched:** Main Flask app, PostgreSQL, Parler-TTS, original `speaker_voice_profiles/`, `temp/IndicF5_repo/`, all WAV files, and all Phase 2A–2F benchmark JSONs/reports. Production languages remain **Hindi (`hi`) and Kannada (`kn`) ONLY**.
- **STOP GATE:** Comparison materials prepared and verified. No production integration performed. Please complete your listening evaluation and share your verdict (or exported JSON/CSV) before deciding between `C4` (`bf16/nfe=16`), `C3` (`bf16/nfe=24`), or `C2` (`bf16/nfe=32`).
