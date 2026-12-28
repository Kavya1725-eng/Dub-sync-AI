# DubSync AI — Phase 4: Translation Quality & Segmentation Validation

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Model:** `facebook/nllb-200-distilled-600M` (`rev f8d333a098d19b4fd9a8b18f94170487ad3f821d`, local CUDA `float16`)  
**Baseline JSON:** [first_complete_shorts_dub_results.json](file:///d:/projects/DubSync%20AI/reports/first_complete_shorts_dub_results.json)  
**Phase 4 JSON:** [phase4_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase4_validation_results.json)  
**Overall Verdict:** **`PASS` (segmentation + interjection completeness fixed)** | **`BLOCKED` (Kannada automated ASR CER)** | **`PENDING` (human native-language rating)**

---

## 1. Root Cause Identified in Baseline Renders

During the baseline Hindi and Kannada renders ([FINAL_FIRST_COMPLETE_DUBBING_VALIDATION.md](file:///d:/projects/DubSync%20AI/reports/FINAL_FIRST_COMPLETE_DUBBING_VALIDATION.md)), NLLB-200 received **7 fragmented ASR chunks** and translated each chunk independently without cross-chunk context:

- `"And not just that, all right? If you're a South Indian,"` (seg 1)
- `"this is not how you"` (seg 2)
- `"talk. This is how you're"` (seg 3)
- `"supposed to talk."` (seg 4)
- `"If you have a nice accent or something, that means you're faking it."` (seg 5)
- `"If you cannot have a"` (seg 6)
- `"nice accent. Correct."` (seg 7)

This produced:
1. Mid-sentence literal translations (e.g., HI `"यह नहीं है कि आप कैसे"` / `"बात करने के लिए कहा जाता है."`, KN `"ಈ ನೀವು ಹೇಗೆ ಅಲ್ಲ"` / `"ಮಾತಾಡಬೇಕಿತ್ತು."`).
2. **Dropped trailing interjection `"Correct."`** in Kannada segment 7 (`"ಸುಂದರ ಉಚ್ಚಾರಣೆ."` instead of including `"ಸರಿ."`).

---

## 2. Implemented Fixes ([translator_service.py](file:///d:/projects/DubSync%20AI/services/translator_service.py) & [dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py))

1. **`merge_fragmented_segments_for_translation()`:** Merges mid-sentence ASR fragments into sentence-coherent units while retaining start/end span timestamps and dominant speaker attribution before calling NLLB-200.
2. **`ensure_trailing_interjection_preserved()`:** Detects dropped short trailing interjections (such as `"Correct."`) after NLLB generation and explicitly restores the target-language equivalent (`kn → ಸರಿ.`, `hi → सही।`) with an observable `[TRANSLATION_COMPLETENESS]` log entry.

### Unit Check Results
- **`sentence_merging_7_to_3`:** **`PASS`** (`7` raw ASR fragments → `3` coherent sentence units)
  - Unit 1 (`0.00–4.72 s`, `SPEAKER_00`): `"And not just that, all right? If you're a South Indian, this is not how you talk. This is how you're supposed to talk."`
  - Unit 2 (`4.84–8.00 s`, `SPEAKER_03`): `"If you have a nice accent or something, that means you're faking it."`
  - Unit 3 (`8.14–9.88 s`, `SPEAKER_00`): `"If you cannot have a nice accent. Correct."`
- **`interjection_completeness_guard`:** **`PASS`**
  - KN restored: `"ನೀವು ಸುಂದರ ಉಚ್ಚಾರಣೆಯನ್ನು ಹೊಂದಲು ಸಾಧ್ಯವಿಲ್ಲ. ಸರಿ."`
  - HI restored: `"यदि आपके पास अच्छा उच्चारण नहीं हो सकता। सही।"`

---

## 3. Before vs. After Full-Pipeline Translations

### Hindi (`hi` → `hin_Deva`)

| Metric | Baseline (`indic_tts`, 7 raw chunks) | Phase 4 (`IndicF5`, 3 merged units) |
|---|---|---|
| Raw ASR segments | `7` | `7` |
| NLLB translation units | `7` | **`3`** |
| NLLB stage time | `11.660 s` *(cold load)* | `19.053 s` *(includes cold load `10.45 s` + 4-speaker `INDICF5_REF_PREP`)* |
| Trailing `"Correct."` preserved | Yes (`"सही."`) | **Yes (`"सही."`)** |

**Exact Phase 4 Hindi Output Units:**
1. **`[0.00–4.72 s | SPEAKER_00]`** `"और सिर्फ इतना ही नहीं, अगर आप दक्षिण भारतीय हैं, तो आप इस तरह से बात नहीं करते हैं. यह है कि आप कैसे बात करनी चाहिए."`
2. **`[4.84–8.00 s | SPEAKER_03]`** `"यदि आपके पास एक अच्छा उच्चारण या कुछ ऐसा है, तो इसका मतलब है कि आप इसे नकली कर रहे हैं।"`
3. **`[8.14–9.88 s | SPEAKER_00]`** `"यदि आप एक अच्छा उच्चारण नहीं कर सकते हैं. सही."`

**Honest Quality Note (Hindi):**
- Eliminated fragmented `"यह नहीं है कि आप कैसे"` / `"बात करने के लिए कहा जाता है."` splits.
- Minor phrasing roughness remains in raw NLLB-600M output: `"यह है कि आप कैसे बात करनी चाहिए."` (slightly literal; `"आपको ऐसे बात करनी चाहिए।"` would sound more idiomatic) and `"all right?"` was softened/omitted in unit 1.

---

### Kannada (`kn` → `kan_Knda`)

| Metric | Baseline (`indic_tts`, 7 raw chunks) | Phase 4 (`IndicF5`, 3 merged units) |
|---|---|---|
| Raw ASR segments | `7` | `7` |
| NLLB translation units | `7` | **`3`** |
| NLLB translate call (`dubsync.log`) | `0.693 s` *(warm)* | **`0.70 s`** *(warm; stage total `6.674 s` includes 4-speaker `INDICF5_REF_PREP`)* |
| Trailing `"Correct."` preserved | **NO (dropped!)** | **YES (`"ಸರಿ."` — live-restored!)** |

**Exact Live Log Confirmation (`dubsync.log`):**
```
[2026-12-27 12:19:56] [INFO] [dubsync:dubbing_pipeline.py:1036]: [Job b7ff2dac-0d87-490d-9567-afa77b77d648] Merged 7 fragmented ASR segments -> 3 sentence-coherent unit(s) before NLLB translation.
[2026-12-27 12:19:57] [INFO] [dubsync:translator_service.py:800]: [TRANSLATION_COMPLETENESS] Restored dropped trailing interjection 'correct' (kn).
[2026-12-27 12:19:57] [INFO] [dubsync:translator_service.py:836]: Successfully translated 3 segments to Kannada in 0.70s.
```

**Exact Phase 4 Kannada Output Units:**
1. **`[0.00–4.72 s | SPEAKER_00]`** `"ಮತ್ತು ಅದಷ್ಟೇ ಅಲ್ಲ, ನೀವು ದಕ್ಷಿಣ ಭಾರತೀಯರಾಗಿದ್ದರೆ, ನೀವು ಹೀಗೆ ಮಾತನಾಡಬಾರದು. ನೀವು ಹೀಗೆ ಮಾತನಾಡಬೇಕು."`
2. **`[4.84–8.00 s | SPEAKER_03]`** `"ನೀವು ಒಂದು ಸುಂದರ ಉಚ್ಚಾರಣೆ ಅಥವಾ ಏನಾದರೂ ಹೊಂದಿದ್ದರೆ, ನೀವು ಅದನ್ನು ನಟಿಸುತ್ತಿದ್ದೀರಿ ಎಂದು ಅರ್ಥ."`
3. **`[8.14–9.88 s | SPEAKER_00]`** `"ನೀವು ಉತ್ತಮ ಉಚ್ಚಾರಣೆಯನ್ನು ಹೊಂದಲು ಸಾಧ್ಯವಾಗದಿದ್ದರೆ. ಸರಿ."`

**Honest Quality Note (Kannada):**
- Massive readability improvement over baseline (`"ಈ ನೀವು ಹೇಗೆ ಅಲ್ಲ ಮಾತನಾಡು. ಈ ರೀತಿ ನೀನು ಮಾತಾಡಬೇಕಿತ್ತು."` → natural `"ನೀವು ಹೀಗೆ ಮಾತನಾಡಬಾರದು. ನೀವು ಹೀಗೆ ಮಾತನಾಡಬೇಕು."`).
- Dropped `"Correct."` was caught and restored live as **`"ಸರಿ."`**.
- Note: Unit 3 `"ಸಾಧ್ಯವಾಗದಿದ್ದರೆ."` is slightly conditional ("if you can't have a good accent") rather than declarative ("you cannot have..."), and `"all right?"` in unit 1 is omitted by NLLB-600M. Both reflect NLLB-600M phrasing limits rather than dropped chunks.

---

## 4. Gate Summary

| Check | Status | Notes |
|---|---|---|
| Fragmented ASR merging (`7 → 3` units) | **`PASS`** | Verified in unit tests + live HI & KN runs |
| Dropped `"Correct."` restoration (KN & HI) | **`PASS`** | Verified live (`[TRANSLATION_COMPLETENESS]` triggered on KN) |
| Complete sentence context & grammar improvement | **`PASS`** | Major improvement over fragmented baseline; minor NLLB-600M literalism noted |
| Automated Kannada ASR CER | **`BLOCKED`** | No verified Kannada ASR evaluation model available |
| Native-language human evaluation | **`PENDING`** | No human evaluator ratings recorded |
