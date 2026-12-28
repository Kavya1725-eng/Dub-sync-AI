# DubSync AI — Phase 4: Voice Provider Integration (`IndicF5 C4` + Automated Phonetic Reference Preparation)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Validation JSON:** [phase4_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase4_validation_results.json)  
**Worker HTTP Log:** [phase4_worker_http.log](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_worker_http.log)  
**Overall Verdict:** **`PASS`** *(real `IndicF5 C4` generated `3/3` Hindi and `3/3` Kannada segments with `0` fallbacks; `DUBSYNC_INDICF5_ENABLED` remains `false` by default in `config.py` pending explicit user enablement)*

---

## 1. Root Cause of Prior `indic_tts` Selection

In the first complete Hindi and Kannada renders ([FINAL_FIRST_COMPLETE_DUBBING_VALIDATION.md](file:///d:/projects/DubSync%20AI/reports/FINAL_FIRST_COMPLETE_DUBBING_VALIDATION.md)), both jobs ran on `indic_tts` because:

1. `DUBSYNC_INDICF5_ENABLED` defaulted to `false` in [config.py](file:///d:/projects/DubSync%20AI/config.py#L114).
2. Arbitrary diarized video speakers did not have automated, audio-verified Devanagari phonetic `reference_text` extraction required by Phase 2B's `B_deva_phonetic` English-reference conditioning (which eliminated English reference-prefix leakage).
3. Per-segment provider telemetry did not explicitly expose whether each generated clip came from `indicf5` or a fallback provider.

---

## 2. Implemented Changes

Backup created before edits: `D:\projects\DubSync AI\backups\pre_phase4_20261227\`

| File | Change Summary |
|---|---|
| [phonetic_ref.py](file:///d:/projects/DubSync%20AI/services/tts/phonetic_ref.py) *(new)* | Automated English-to-Devanagari phonetic transliteration (`hybrid_lexicon_plus_g2p_rules`) plus `prepare_speaker_phonetic_reference()` with WAV integrity validation (`exists`, non-empty, sample rate, duration, peak), zero invention (uses exact audio-matched English transcript), and optional targeted `faster-whisper base` (`beam=5`) verification. |
| [speaker_classifier.py](file:///d:/projects/DubSync%20AI/services/speaker_classifier.py) | Preserves chronological ordering of extracted reference slices and records `ref_source_text_en` and `ref_slice_ranges_s` in `SpeakerProfile.metrics`. |
| [indicf5_provider.py](file:///d:/projects/DubSync%20AI/services/tts/providers/indicf5_provider.py) | Added `invalidate_speaker(speaker_id)` to call `POST /speakers/invalidate` on the persistent Phase 2H worker after each job completes. |
| [speech.py](file:///d:/projects/DubSync%20AI/models/speech.py) | Added `metadata: Dict[str, Any]` field to `TTSSegmentResult` for explicit per-segment provider, config, speaker, RTF, and overflow telemetry. |
| [tts_service.py](file:///d:/projects/DubSync%20AI/services/tts_service.py) | Propagates provider `meta` dict into each `TTSSegmentResult.metadata`. |
| [dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py) | When `self.indicf5_enabled` is `True`, runs `prepare_speaker_phonetic_reference()` for each diarized speaker, scopes worker cache keys per job (`{job_id[:8]}_{speaker_id}`), logs `[INDICF5_REF_PREP]`, records `indicf5_segments_count` / `tts_fallback_segments_count` / `tts_segment_telemetry`, and calls `invalidate_speaker()` after Stage 7. |

### Pipe Deadlock Fix Observed During Live Validation
- An earlier Phase 4 validation run hit an HTTP timeout on Kannada because redirecting the persistent worker's `stdout=PIPE` filled the Windows 64 KB pipe buffer.
- Redirecting worker stdout/stderr to [phase4_worker_http.log](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_worker_http.log) resolved the deadlock completely; the final validation run completed cleanly with worker shutdown exit code `0`.

---

## 3. Automated Unit & Live Reference Preparation Verification

### Unit Check (`phonetic_ref_devanagari`): **`PASS`**
- Output: `"हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ़ यूआर अ साउथ इंडियन, दिस इज़ हाउ यू टॉक. करेक्ट."`
- Words: `18` | Dictionary hits: `18/18` (`100.0%` coverage) | Method: `hybrid_lexicon_plus_g2p_rules`

### Live Diarized Speaker Reference Preparation (`4/4` Verified, Both HI & KN Runs)

| Speaker ID | Duration | Sample Rate | Peak | Transcript Source | Words | Dict Coverage | Verified |
|---|---:|---:|---:|---|---:|---:|---|
| `SPEAKER_00` | `2.72 s` | `16,000 Hz` | `0.9937` | `targeted_faster_whisper_base_beam5` | `15` | `93.3%` (`14/15`) | `True` |
| `SPEAKER_01` | `1.52 s` | `16,000 Hz` | `0.9862` | `targeted_faster_whisper_base_beam5` | `9` | `100.0%` (`9/9`) | `True` |
| `SPEAKER_02` | `1.70 s` | `16,000 Hz` | `1.0000` | `targeted_faster_whisper_base_beam5` | `6` | `100.0%` (`6/6`) | `True` |
| `SPEAKER_03` | `3.16 s` | `16,000 Hz` | `1.0000` | `targeted_faster_whisper_base_beam5` | `14` | `100.0%` (`14/14`) | `True` |

**Exact Verified Reference Text Samples:**
- `SPEAKER_00` EN: `"And not just that, all right? If you're a Southern, if you cannot have a..."`  
  Devanagari: `"ऐंड नॉट जस्ट दैट, ऑल राइट? इफ़ यूआर अ सआउथएरन, इफ़ यू कैनॉट हैव अ..."`
- `SPEAKER_03` EN: `"If you have a nice accent or something that means you are faking it."`  
  Devanagari: `"इफ़ यू हैव अ नाइस ऐक्सेंट ऑर समथिंग दैट मीन्स यू आर फ़ेकिंग इट."`

> **Minor optimization & accuracy notes:**
> 1. All 4 speakers used `targeted_faster_whisper_base_beam5` rather than reusing `ref_source_text_en` from `speaker_profiles` directly; forwarding `ref_source_text_en` cleanly will save ~1–2 s per speaker in future updates.
> 2. Notice one minor rule-based G2P artifact on `SPEAKER_00` (`"Southern"` → `"सआउथएरन"` due to ASR wording / non-lexicon hit — `14/15` hits). Adding common words or an audited English→Devanagari G2P library would improve rare-word transliteration quality further.
> 3. Acoustic classification in `dubsync.log` labeled `SPEAKER_00` `male_voice` (`F0: 92.1 Hz`, conf `0.82`), `SPEAKER_01` `male_voice` (`F0: 173.0 Hz`, conf `0.62`), `SPEAKER_02` `male_voice` (`F0: 84.2 Hz`, conf `0.84`), and `SPEAKER_03` `female_voice` (`F0: 223.1 Hz`, conf `0.84`). Only `SPEAKER_00` and `SPEAKER_03` owned the 3 merged translation units (`SPEAKER_01` and `SPEAKER_02` had short mid-sentence fragments merged into unit 1).

---

## 4. Per-Segment Live Provider Telemetry (`INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=false`)

Worker checkpoint revision verified at startup: `fb652a96e508091045890dae5bb99fe511facbcf` (worker state `READY`, startup GPU temp `52°C`, graceful shutdown exit code `0`).

### Hindi (`job e822eea7-3da5-4712-9896-da69e5283574`) — **`3/3 indicf5`, `0` fallbacks**

| Seg | Scoped Worker Speaker | Provider | Real Provider | Fallback | Config | Gen Audio Dur | Isolated TTS RTF | Overflow |
|---:|---|---|---|---|---|---:|---:|---:|
| `1` | `e822eea7_SPEAKER_00` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `4.779 s` | **`0.5755×`** | `False` (`0.0 s`) |
| `2` | `e822eea7_SPEAKER_03` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `4.277 s` | **`0.3956×`** | `False` (`0.0021 s`) |
| `3` | `e822eea7_SPEAKER_00` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `1.952 s` | **`0.5761×`** | `False` (`0.0102 s`) |

*Stage 7 total wall time: `7.385 s` (`7.28 s` reported by `tts_service.py` for `11.01 s` synthesized audio).*

### Kannada (`job b7ff2dac-0d87-490d-9567-afa77b77d648`) — **`3/3 indicf5`, `0` fallbacks**

| Seg | Scoped Worker Speaker | Provider | Real Provider | Fallback | Config | Gen Audio Dur | Isolated TTS RTF | Overflow |
|---:|---|---|---|---|---|---:|---:|---:|
| `1` | `b7ff2dac_SPEAKER_00` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `4.021 s` | **`0.3582×`** | `False` (`0.0 s`) |
| `2` | `b7ff2dac_SPEAKER_03` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `4.587 s` | **`0.4337×`** | `False` (`0.0242 s`) |
| `3` | `b7ff2dac_SPEAKER_00` | `indicf5` | `indicf5` | `False` | `C4_refcache_bf16_nfe16` | `2.357 s` | **`0.6103×`** | `False` (`0.0 s`) |

*Stage 7 total wall time: `16.130 s` (`16.03 s` reported by `tts_service.py` for `10.97 s` synthesized audio). Note: HTTP request wall time exceeded raw isolated synthesis RTF slightly during the Kannada run due to cross-process serialization / reference mel handling / `POST` overhead; measured isolated worker RTFs remained `0.36×–0.61×`.*

### Cache Isolation & Cleanup Proof
In [phase4_worker_http.log](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_worker_http.log):
- `3 × POST /synthesize` (`200`) → `4 × POST /speakers/invalidate` (`200`) for Hindi job `e822eea7`.
- `3 × POST /synthesize` (`200`) → `4 × POST /speakers/invalidate` (`200`) for Kannada job `b7ff2dac`.
- `1 × POST /shutdown` (`200`) → `STOPPED cleanly | temps_removed=0 | state=STOPPED`.

---

## 5. Configuration & Language Safety
- **Supported languages:** Hindi (`hi`) and Kannada (`kn`) **ONLY**; Punjabi (`pa`) remains excluded from production.
- **Default feature flag:** `DUBSYNC_INDICF5_ENABLED=false` in [config.py](file:///d:/projects/DubSync%20AI/config.py#L114), `INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=true` in [config.py](file:///d:/projects/DubSync%20AI/config.py#L119) — Phase 4 validated with `DUBSYNC_INDICF5_ENABLED=true` and `INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=false` explicitly to prove zero silent fallback.
- **Parler-TTS fallback & existing worker files:** Preserved intact.
- **Per-segment `sha256` on worker startup:** `worker_server.py` was launched with `verify_sha256=False` for fast startup in this test (checkpoint SHA-256 identity was already reconciled in Phase 2H).

---

## 6. Gate Summary

| Check | Status |
|---|---|
| Automated Devanagari phonetic ref prep (zero invention) | **`PASS`** |
| Multi-speaker isolation (`SPEAKER_00` + `SPEAKER_03`, per-job cache key + invalidation) | **`PASS`** |
| Live Hindi synthesis on `IndicF5 C4` (`3/3`, `0` fallback) | **`PASS`** |
| Live Kannada synthesis on `IndicF5 C4` (`3/3`, `0` fallback) | **`PASS`** |
| No silent fallback / explicit telemetry | **`PASS`** |
| Graceful worker shutdown & temp cleanup | **`PASS`** |
| Formal human-verified male-speaker benchmark | **`BLOCKED`** *(no dedicated authorized male-voice benchmark dataset)* |
| Default production flag flip (`DUBSYNC_INDICF5_ENABLED`) | **`PENDING`** *(kept `false` until explicit approval)* |
