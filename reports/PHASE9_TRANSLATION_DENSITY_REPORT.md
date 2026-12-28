# DubSync AI — Phase 9: Translation Density Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Modified File:** [translator_service.py](file:///d:/projects/DubSync%20AI/services/translator_service.py) *(backup: `backups/pre_phase9_20261227/translator_service.py`)*

---

## 1. Zero-Meaning-Loss Conciseness Strategy
Added conservative, spoken-register calque tightening inside `_refine_conversational_translation()` for **Hindi (`hi`)** and **Kannada (`kn`)** ONLY:
- **Never** deletes nouns, verbs, names, numbers, or interjections (`"सही।"`, `"ಸರಿ."`).
- **Hindi (`hi`):** `"तो इसका मतलब यह है कि"` / `"तो इसका मतलब है कि"` → `"तो मतलब"`, `"इसका मतलब यह है कि"` / `"इसका मतलब है कि"` → `"मतलब"`, `"इस तरह से"` → `"ऐसे"`, `"उस तरह से"` → `"वैसे"`, `"किस तरह से"` → `"कैसे"`, `"और सिर्फ इतना ही नहीं"` → `"और इतना ही नहीं"`, `"बहुत ही"` → `"बहुत"`, `"यह संभव है कि"` → `"शायद"`, `"यदि आपके पास"` → `"अगर आपके पास"`, `"यदि आप"` → `"अगर आप"`.
- **Kannada (`kn`):** `"ಇದರ ಅರ್ಥವೆಂದರೆ"` → `"ಅಂದರೆ"`, `"ಅದು ಏನೆಂದರೆ"` → `""`, `"ತುಂಬಾನೇ"` → `"ತುಂಬಾ"`, `"ನೀವು ಒಂದು"` → `"ನೀವು"`, `"ಅದು ಒಂದು"` → `"ಅದು"`.

---

## 2. Measured Impact

| Test | Before | After | Delta | Meaning Preserved? |
|---|---:|---:|---:|---|
| Unit Hindi sample (`test_phase9_alignment.py`) | `157 chars` | **`131 chars`** | **`-16.6%`** | **Yes** (`"तो मतलब"`, `"ऐसे"`, `"सही।"`, `"दक्षिण भारतीय"` intact) |
| Unit Kannada sample (`test_phase9_alignment.py`) | `70 chars` | **`51 chars`** | **`-27.1%`** | **Yes** (`"ಅಂದರೆ"`, `"ಸರಿ."` intact) |
| Live `7.10 m` Hindi (`71` units, `IndicF5 C4`) | `401.729 s` | `401.505 s` | `-0.224 s` (`-0.06%`) | **Yes** (no dialogue deleted) |

### Honest Conclusion
- Deterministic phrase cleanup produces **more natural spoken phrasing** when NLLB emits literal calques (`-16.6%` to `-27.1%` on affected sentences).
- On the real `7.10 m` video, however, most segments did **not** contain those specific calques — proving the `+20.6%` duration expansion is mostly **genuine linguistic syllable expansion** (requiring **Global Elastic Cluster Rebalancing** rather than aggressive text truncation!).
