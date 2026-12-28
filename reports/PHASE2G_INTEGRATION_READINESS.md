# PHASE 2G — Integration Readiness Assessment

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Isolated Adapter:** `voice_engine/phase2g/`  
**Overall Phase 2G Verdict:** **PASS (Isolated Adapter Ready)**  
**Production Flask Integration Verdict:** **PENDING HUMAN APPROVAL (NOT STARTED)**

---

## 1. Readiness Gate Matrix

| Gate | Status | Evidence / Rationale |
|---|---|---|
| Isolated package & clean API | **PASS** | `voice_engine/phase2g/` implements exact `generate_speech(...)` contract with typed errors |
| Checkpoint integrity (`strict=True`) | **PASS** | `447/447` tensors, `0` missing/unexpected, `max_abs_diff = 0.0`, SHA-256 verified |
| Bit-level parity vs Phase 2F `C4` | **PASS** | `4/6` exact (`0` diff), `2/6` within `1` LSB (`-90.3 dBFS`), `0.0 s` dur delta, exact TP match |
| Hindi & Kannada only enforcement | **PASS** | Punjabi (`pa`) & all other codes raise `UnsupportedLanguageError` |
| Speaker reference isolation | **PASS** | SHA-256 binding blocks cross-speaker override, duplicate rebind & silent substitution |
| Audio safety (`NaN`/`Inf`/`-1 dBTP`/atomic) | **PASS** | Validated in unit + GPU runs (`0` clipped, valid headers, no temp leftovers) |
| Non-destructive duration & overflow | **PASS** | `min_1.1s`, `0.88x–1.18x` bounds, conditional `+0.50 s` borrow, honest overflow metadata |
| GPU thermal & memory safety | **PASS** | Peak `2,120 MiB` reserved (`<35%` VRAM), max `73°C`, hard stop at `>=85°C` enforced |
| Production file protection | **PASS** | Zero modifications to Flask, PostgreSQL, Parler-TTS, originals, or Phase 2A–2F artifacts |
| **Kannada automated ASR CER** | **BLOCKED** | No verified native Kannada ASR cached locally |
| **Human listening sign-off (`C0` vs `C4`)** | **PENDING** | Prepared in [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) — user evaluation pending |
| **Authorized male English voice validation** | **BLOCKED** | Only two female-presenting English reference speakers available |
| **Full end-to-end dubbing pipeline RTF** | **NOT TESTED** | Only isolated TTS RTF (`0.63×` med / `0.91×` mean) measured in Phase 2G |

---

## 2. Recommended Integration Architecture (Future Phase 3 — Requires Approval)

1. **Out-of-process persistent GPU worker** (runs inside `C:\Users\User\dubsync_voice\venv`, NOT the main Flask `.venv`) communicating over localhost IPC / queue with Flask so package versions (`torch 2.6.0+cu124`, `numpy 2.5.5`, `transformers 4.46.1`) never conflict with Flask or Parler-TTS.
2. **Keep Parler-TTS intact as fallback / A/B route** behind an explicit engine feature flag (`engine="indicf5"` vs `"parler"`).
3. **Pass verified Devanagari phonetic `reference_text`** (`B_deva_phonetic`) for English source references — never raw ASCII English `ref_text` (causes prefix leakage).
4. **Keep `C4` (`balanced`) as default**, exposing `C3` (`high`) and `C2` (`max_quality`) as explicit per-job config flags. Never expose `C5` (`FP16`) or `C6`/`C7` (`batch=2`).
5. **Enforce single-job GPU serialization & `>=85°C` thermal backoff** in the worker loop (laptop GPU shares thermal headroom).
6. **Surface `overflow_detected` & `kannada_density_advisory`** to the translation stage so concise Kannada re-translation runs *before* any audio time-stretching.

---

## 3. Key Integration Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Dual Python environment conflict (Flask `.venv` vs `dubsync_voice\venv`) | High | Run Phase 2G adapter in a dedicated subprocess/worker; never pip-install IndicF5 into Flask `.venv` |
| Unverified raw English `ref_text` causing prefix leakage | High | Require phonetic Indic-script `reference_text` in worker contract (validated upstream before synthesis) |
| User-uploaded videos with noisy/overlapping speaker refs | Medium | Reuse clean-segment diarization extraction + SNR/duration validation (`validate_reference_wav`) |
| Sustained laptop GPU heat on 25-min+ videos | Medium | Keep `cool_if_warm` (`>=72°C`) + hard abort (`>=85°C`) enabled in persistent worker |
| Unchecked male-speaker cloning quality | Medium | Complete authorized male English speaker test before promising universal voice-cloning parity |
| `verify_sha256=True` adds `~3.5 s` cold startup | Low | Acceptable on a persistent worker (paid once at boot, not per utterance) |

---

## 4. STRICT STOP GATE

**Phase 2G is COMPLETE (`PASS` for isolated adapter readiness).**  
**NO production integration has been performed.** Do NOT integrate into Flask, modify PostgreSQL, replace Parler-TTS, add Punjabi, or deploy until the user explicitly reviews:
1. Optional quick ear-check on [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) (`C0` vs `C4` Kannada), and
2. Formal approval to begin **Phase 3 (isolated worker process + Flask feature-flag integration)**.
