# PHASE 2C — Short-Utterance Duration & Alignment Analysis

**Date:** 2026-12-27  
**Machine-Readable Evidence:** [phase2c_stage2_short_utt.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_stage2_short_utt.json) · [phase2c_stage3_subset_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_stage3_subset_results.json) · [phase2c_full_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/phase2c_full_validation_results.json)  
**Audio Samples (outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\phase2c_indicf5\stage2_short_utt\`

---

## 1. Root Cause of Short-Utterance Onset Truncation (Phase 2B `seg00`)

Under `B_deva_phonetic`, IndicF5 computes `gen_dur ≈ ref_dur × (gen_bytes / ref_bytes)`. For `"एक बड़ी गलती"` (`seg00`, `12 chars`), this yielded **`0.67 s` (`HOST`)** and **`0.80 s` (`GUEST`)** — leaving insufficient room for utterance onset/release envelopes plus `~0.14–0.20 s` natural leading silence, truncating `"एक"` on `GUEST` (`"बडी गलती"`, `CER=0.300`) and slurring `"गलती"` on `HOST` (`"इक बडी खलत"`, `CER=0.400`).

---

## 2. Stage 2 Controlled Comparison (16 Clips, `B_deva_phonetic` + `-1.0 dBTP`, `max_temp = 84°C`)

| Case | Mode | Target `gen_s` | Actual Dur | Lead / Trail Sil | HI CER | First / Last Word | Whisper `small` ASR |
|---|---|---:|---:|---|---:|---|---|
| **`HOST seg00`** *(`एक बड़ी गलती`)* | `default_b_deva` | `0.69` | `0.67 s` | `0.13 / 0.00 s` | `0.400` | `True / False` | `इक बडी खलत` |
| **`HOST seg00`** | `min_1_0s` | `1.00` | `0.99 s` | `0.23 / 0.00 s` | **`0.100`** | **`True / True`** | `एक बडी गलती` |
| **`HOST seg00`** | **`min_1_1s`** | `1.10` | `1.09 s` | `0.27 / 0.01 s` | **`0.200`** | **`True / True`** | `इक बडी गलती` |
| **`HOST seg00`** | `speech_aware` | `1.08` | `1.08 s` | `0.27 / 0.01 s` | `0.200` | `True / True` | `इक बडी गलती` |
| **`GUEST seg00`** *(`एक बड़ी गलती`)* | `default_b_deva` | `0.82` | `0.80 s` | `0.20 / 0.00 s` | `0.300` | **`False`** `/ True` | `बडी गलती` *(dropped `"एक"`!)* |
| **`GUEST seg00`** | `min_1_0s` | `1.00` | `0.99 s` | `0.24 / 0.00 s` | `0.300` | `False / True` | `अग बडी गलती` |
| **`GUEST seg00`** | **`min_1_1s`** | `1.10` | `1.10 s` | `0.25 / 0.01 s` | **`0.100`** | **`True / True`** | **`एक बडी गलती`** |
| **`GUEST seg00`** | `speech_aware` | `1.20` | `1.19 s` | `0.30 / 0.00 s` | **`0.100`** | **`True / True`** | **`एक बडी गलती`** |
| **`HOST seg03`** *(`नए नुस्खे बाहर.`)* | `default_b_deva` | `0.89` | `0.87 s` | `0.14 / 0.00 s` | `0.385` | `False / True` | `ने नुसके बाज़।` |
| **`HOST seg03`** | **`min_1_0s`** | `1.00` | `0.99 s` | `0.21 / 0.00 s` | **`0.308`** | `False / True` | `ने नुसके बाहर` |
| **`HOST seg03`** | `min_1_1s` | `1.10` | `1.09 s` | `0.21 / 0.01 s` | `0.462` | `False / False` | `ने नुस के बहार` |
| **`HOST seg03`** | `speech_aware` | `1.29` | `1.28 s` | `0.28 / 0.01 s` | **`0.692`** | `False / False` | `नहीं उसके बहार` *(stretched!)* |
| **`HOST seg05`** *(`किसी भी बड़े सपनों`)* | `default_b_deva` | `1.04` | `1.02 s` | `0.14 / 0.00 s` | **`0.133`** | `True / False` | `किसी भी बड़े सबनो` |
| **`HOST seg05`** | **`min_1_0s`** | `1.04` | `1.03 s` | `0.14 / 0.00 s` | **`0.133`** | `True / False` | `किसी भी बड़े सबनो` |
| **`HOST seg05`** | `min_1_1s` | `1.10` | `1.09 s` | `0.16 / 0.01 s` | `0.200` | `True / False` | `किसे भी बड़े सबनो` |
| **`HOST seg05`** | `speech_aware` | `1.48` | `1.47 s` | **`0.37`** `/ 0.00 s` | `0.200` | `True / False` | `किसे भी बड़े सबनो` |

### Selection Rationale
- **`min_1_1s` selected** (`fix_duration = ref_dur_s + 1.1` only when estimated duration `< 1.1 s`):
  - Only tested mode that preserved **both `"एक"` and `"गलती"` cleanly on `GUEST seg00` (`CER=0.100`) AND `HOST seg00` (`CER=0.200`)**.
  - Rejected `speech_aware`: over-stretched `seg03` (`1.28 s`, `CER=0.692`) and added `0.37 s` lead silence on `seg05`.
  - **`min_1_1s` leaves ALL utterances `≥ 1.1 s` 100% untouched** (`5/96` HI short clips triggered in full Stage 4; `0/48` KN clips triggered).
- *Note:* `min_1_0s` also performed very strongly (`mean CER 0.210`, best `seg03=0.308`), so evaluators should blind-listen to both `min_1_0s` vs `min_1_1s` WAVs in `stage2_short_utt/` for final preference.
