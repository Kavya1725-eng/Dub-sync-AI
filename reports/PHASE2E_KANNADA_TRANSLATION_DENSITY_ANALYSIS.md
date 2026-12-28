# PHASE 2E — Kannada Translation-Density Analysis & Revisions

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Machine-Readable Results:** [phase2e_kannada_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2e/results/phase2e_kannada_validation_results.json)  
**Isolated Audio Directory:** `C:\Users\User\dubsync_voice\work\audio\phase2e_kannada\` *(Phase 2A–2D untouched)*  
**Production Languages:** **Hindi (`hi`) and Kannada (`kn`) ONLY** — zero Punjabi anywhere.

---

## 1. Stage 1 & 2 — Root Cause Classification of All 18 Kannada Overflow Cases

Across the 48 Kannada clips in Phase 2C, **18 clips** overflowed `>0.05 s` after single-pass `atempo` (`1.18×`). They came from **11 unique sentences** (`s04, s08, s10, s14, s15, s16, s17, s18, s20, s22, s23`):

| Classification | Count | % | Finding |
|---|---:|---:|---|
| **1. Translation-density slot overload** (`≥20 chars/s` required) | **`16 / 18`** | `88.9%` | Verbose formal NLLB Kannada forced `20.1–36.8 chars/s` into slots where natural human speech is `14.8–17.9 chars/s` |
| **2. Moderate translation expansion + ref cadence** | **`2 / 18`** | `11.1%` | `GUEST s23` (`19.9 chars/s`), `GUEST s18` (`15.1 chars/s`, borderline `0.06 s` overflow) |
| **3. Incorrect tight slot allocation** *(co-factor on `s04` & `s14`)* | *(2 unique)* | — | `s04` (`60 EN chars` in `1.74 s` = `34.5 EN chars/s`!) and `s14` (`58 EN chars` in `2.50 s` = `23.2 EN chars/s`) had tight source timestamp windows |
| **4. TTS duration estimation bug** | **`0 / 18`** | `0.0%` | No IndicF5 bug detected (`actual_gen_cps` matched natural `14.8–19.1 chars/s`) |

---

## 2. Stage 3 — Original NLLB vs. Concise Meaning-Preserving Spoken Kannada (`11` Unique Sentences)

All names (`Trump`), numbers (`10` / `ಹತ್ತು`), and technical acronyms (`NYU` → `ಎನ್ ವೈ ಯು`, `AQI` → `ಎ ಕ್ಯೂ ಐ`) were preserved verbatim. **Zero** unnatural abbreviations used.

| Seg | Slot (s) | Original NLLB (Chars) | Revised Natural Spoken Kannada (Chars) | Reduction | Meaning & Tone Note |
|---|---:|---|---|---:|---|
| **`s04`** | `1.74` | `ನಿಮಗೆ ತಿಳಿದಿರುವಂತೆ, ನಿಮಗಿಂತ ಸ್ವಲ್ಪ ಹಿರಿಯ ವ್ಯಕ್ತಿಯೊಬ್ಬರು ಇದ್ದಾರೆ.` (`64c`) | `ನಿಮಗೆ ಗೊತ್ತಲ್ಲ, ನಿಮಗಿಂತ ಸ್ವಲ್ಪ ದೊಡ್ಡವರಿರ್ತಾರೆ.` (`46c`) | **`-28.1%`** | Preserved conversational `"you know"` + *"slightly older person"* |
| **`s08`** | `2.24` | `ನಿಮ್ಮ ಕಾರ್ಯಕ್ಷಮತೆಯ ಮೇಲೆ ಒತ್ತಡ. ಅದು ಸುಂದರವಾಗಿರುತ್ತದೆ.` (`52c`) | `ನಿಮ್ಮ ಕೆಲಸದ ಮೇಲೆ ಒತ್ತಡ. ಅದು ಚೆನ್ನಾಗಿರುತ್ತೆ.` (`43c`) | **`-17.3%`** | Preserved performance pressure + *"that's beautiful"* |
| **`s10`** | `2.73` | `ಮುಂದಿನ ವರ್ಷ ನಾನು ಹತ್ತು ವರ್ಷ ಹಳೆಯ ವಿದ್ಯಾರ್ಥಿಯಾಗಲಿದ್ದೇನೆ.` (`55c`) | `ಮುಂದಿನ ವರ್ಷಕ್ಕೆ ಹತ್ತು ವರ್ಷದ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.` (`43c`) | **`-21.8%`** | Preserved *"next year"*, *"10 years"*, *"alumni"* |
| **`s14`** | `2.50` | `ಪ್ರಪಂಚವು ವಿಭಿನ್ನವಾಗಿತ್ತು, ನಂತರ ನಾನು ಸುಮಾರು ಹತ್ತು ವರ್ಷಗಳ ಹಿಂದೆ ಪದವಿ ಪಡೆದಿದ್ದೇನೆ.` (`79c`) | `ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.` (`58c`) | **`-26.6%`** | Natural spoken phrasing (`ಬೇರೆ ಇತ್ತು` / `ಮುಗಿಸಿದೆ`) |
| **`s15`** | `3.14` | `ಹಾಗಾಗಿ ಟ್ರಂಪ್ ಅವರು ಅಧ್ಯಕ್ಷರಾಗಲು ಪ್ರಾರಂಭಿಸಿದರು. ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.` (`76c`) | `ಟ್ರಂಪ್ ಅಧ್ಯಕ್ಷರಾಗ್ತಿದ್ರು, ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೀತಿತ್ತು.` (`51c`) | **`-32.9%`** | Preserved `Trump` + campaign |
| **`s16`** | `5.37` | `ನೀವು ಅದನ್ನು ನೋಡಬೇಕೆಂದು ನಾನು ಬಯಸಲಿಲ್ಲ, ಆದರೆ ಈಗ ನೀವು ಅದನ್ನು ಹೇಳಿದ್ದೀರಿ, ನೀವು ಎನ್ ವೈ ಯು ಯಲ್ಲಿ ಅಧ್ಯಯನ ಮಾಡಿದ್ದೀರಿ, ಪಾಲ್ ಸೈನ್ಸ್ ಅನ್ನು ಅಧ್ಯಯನ ಮಾಡಿದ್ದೀರಿ.` (`146c`) | `ನೀವು ಅದನ್ನ ನೋಡೋದು ಬೇಡ ಅಂದುಕೊಂಡೆ, ಈಗ ಹೇಳಿದ್ರಿ — ಎನ್ ವೈ ಯು ನಲ್ಲಿ ಪಾಲ್ ಸೈನ್ಸ್ ಓದಿದ್ರಿ.` (`83c`) | **`-43.2%`** | Removed duplicate *"ಅಧ್ಯಯನ ಮಾಡಿದ್ದೀರಿ"*; preserved `NYU`, `Paul Science` |
| **`s17`** | `6.82` | `ಆದ್ದರಿಂದ, ಪ್ರಪಂಚವು ನಾನು ಹತ್ತು ವರ್ಷಗಳ ಹಿಂದೆ ಪದವಿ ಪಡೆದಿದ್ದಕ್ಕಿಂತ ಭಿನ್ನವಾಗಿತ್ತು. ಮುಂದಿನ ವರ್ಷ ನಾನು ಹತ್ತು ವರ್ಷಗಳ ಕಾಲ ಹಳೆಯ ವಿದ್ಯಾರ್ಥಿಯಾಗಲಿದ್ದೇನೆ.` (`139c`) | `ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದಾಗ ಜಗತ್ತು ಬೇರೆ ಇತ್ತು. ಮುಂದಿನ ವರ್ಷಕ್ಕೆ ಹತ್ತು ವರ್ಷದ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.` (`95c`) | **`-31.7%`** | Preserved both 10-year facts naturally |
| **`s18`** | `8.10` | `ನೀವು ಭಾರತಕ್ಕೆ ಮರಳಲು ನಿರ್ಧರಿಸಿದ್ದೀರಿ. ಯಾಕೆ? ನೀವು ಉತ್ತಮ ಎ ಕ್ಯೂ ಐ ಮತ್ತು ವಿಭಿನ್ನ ಜಗತ್ತಿನೊಂದಿಗೆ ಅಲ್ಲಿನ ಜೀವನವನ್ನು ಆರಿಸಬಹುದಿತ್ತು.` (`122c`) | `ಭಾರತಕ್ಕೆ ವಾಪಸ್ ಬರೋಕೆ ಯಾಕೆ ನಿರ್ಧರಿಸಿದ್ರಿ? ಒಳ್ಳೆ ಎ ಕ್ಯೂ ಐ ಇರೋ ಬೇರೆ ಜಗತ್ತಲ್ಲಿ ಇರಬಹುದಿತ್ತು.` (`87c`) | **`-28.7%`** | Preserved `India`, `Why?`, `AQI`, different world |
| **`s20`** | `5.02` | `ಒಂದು ತರಗತಿಯಲ್ಲಿ ನಾನು ಪ್ರಶ್ನೆಯನ್ನು ಕೇಳುತ್ತಿದ್ದೇನೆ, ಮತ್ತು ನಾನು ಅದನ್ನು ಕೇಳಲು ಬಯಸುತ್ತೇನೆ, ಆದರೆ ನಾನು ಸೂಪರ್ ನಾಚಿಕೆ ಮತ್ತು ನನಗೆ ಆತ್ಮವಿಶ್ವಾಸವಿಲ್ಲ.` (`137c`) | `ತರಗತಿಯಲ್ಲಿ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಆತ್ಮವಿಶ್ವಾಸ ಇಲ್ಲ.` (`66c`) | **`-51.8%`** | Removed 4× redundant `ನಾನು`; preserved class, shy, not confident |
| **`s22`** | `5.22` | `ಒಂದು ತರಗತಿಯಲ್ಲಿ ನಾನು ಒಂದು ಪ್ರಶ್ನೆ ಹೊಂದಿದ್ದೇನೆ, ಮತ್ತು ನಾನು ಅವಳನ್ನು ಕೇಳಲು ಬಯಸುತ್ತೇನೆ ನಾನು ಸೂಪರ್ ನಾಚಿಕೆ ಮತ್ತು ಅನಾನುಕೂಲತೆಯನ್ನು ಅನುಭವಿಸುತ್ತಿದ್ದೇನೆ. ನಾನು ಅದನ್ನು ಹೇಗೆ ಮಾಡುತ್ತೇನೆ?` (`171c`) | `ತರಗತಿಯಲ್ಲಿ ಅವಳನ್ನ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಸಂಕೋಚ. ಹೇಗೆ ಕೇಳಲಿ?` (`74c`) | **`-56.7%`** | Replaced 35-char `ಅನಾನುಕೂಲತೆಯನ್ನು ಅನುಭವಿಸುತ್ತಿದ್ದೇನೆ` with natural `ಸಂಕೋಚ` |
| **`s23`** | `6.54` | `ಹಾಗಾಗಿ, ನಾನು ಹತ್ತು ವರ್ಷಗಳ ಹಿಂದೆ ಪದವಿ ಪಡೆದಿದ್ದಕ್ಕಿಂತ ಜಗತ್ತು ಭಿನ್ನವಾಗಿತ್ತು. ಮುಂದಿನ ಹತ್ತು ವರ್ಷಗಳ ಕಾಲ ನಾನು ಹಳೆಯ ವಿದ್ಯಾರ್ಥಿಯಾಗಲಿದ್ದೇನೆ.` (`130c`) | `ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದಾಗ ಜಗತ್ತು ಬೇರೆ ಇತ್ತು. ಇನ್ನು ಹತ್ತು ವರ್ಷ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.` (`84c`) | **`-35.4%`** | Preserved both 10-year clauses |

> **Honest Kannada Evaluation Note:** **Automated Kannada CER is NOT reported** because no verified native Kannada ASR model is cached locally (`faster-whisper small` emits Devanagari for Kannada). Human listening review of the 18 revised WAVs under `C:\Users\User\dubsync_voice\work\audio\phase2e_kannada\limited\` is recommended to verify semantic equivalence and natural spoken delivery.
