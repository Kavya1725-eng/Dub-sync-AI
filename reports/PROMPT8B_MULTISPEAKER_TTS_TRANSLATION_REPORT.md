# PROMPT 8B — Multi-Speaker Dubbing, Speaker-Specific Voices, Hindi/Kannada Neural TTS & Translation Report

**Project:** DubSync AI (`C:\Users\User\OneDrive\Desktop\projects\DubSync AI`)  
**Phase:** Prompt 8B — Multi-Speaker Diarization, Voice Assignment, Hindi/Kannada TTS, Voice Cloning Governance, Translation Quality & Dataset/Model Licensing  
**Report Date:** 2026-11-19  
**GPU Hardware Verified:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6143.5 MB` VRAM, CUDA `12.4`, PyTorch `2.6.0+cu124`)  

---

## 1. Executive Summary & Prompt 8A Preservation

Prompt 8B upgrades DubSync AI from single-voice / leaky translation behavior into a reliable, multi-speaker Hindi and Kannada dubbing engine with distinct persistent speaker voices, honest TTS telemetry, consent-gated voice cloning safeguards, pure-English NMT inputs, and formal dataset/license governance—while preserving **all Prompt 8A core reliability guarantees** (centralized FFmpeg/FFprobe resolution, `-38.09 dB` to `-71.43 dB` original English dialogue suppression, `0%` sentence truncation via `DurationController` overflow preservation, and inter-stage RTX 3050 6GB VRAM cleanup).

### Key Verified Achievements
- **Speaker Diarization (`SpeakerDiarizationService`, `SpeakerClassifierService`):**
  - Replaced amplitude-sensitive MFCC[0] features with **unit-RMS volume-invariant 64-dim vocal-tract embeddings** (excluding `c0` log-energy), segment/VAD sub-windowing (`0.75s / 0.35s` step for medium turns), and raw cosine pairwise dispersion single-speaker guards.
  - Added calibrated centroid-margin confidence scoring, explicit `is_uncertain` and `uncertainty_reason` flags, `overlap_detected` tracking, and word-level mid-segment interruption splitting (`assign_speakers_to_asr_segments`).
  - Achieved **`0.0000` DER proxy (`100.0%` frame accuracy)** on 1-speaker (`3x` volume jump), 2-speaker alternating, 3-speaker panel, and noisy (`~12 dB` SNR) multi-speaker test clips, plus **`0` voice collisions** across real project videos (`section4b_dual_face_real4.mp4` and `section4b_dual_face_real2.mp4`).
- **Distinct Multi-Speaker Voice Mapping (`VoiceRegistry`, `SpeakerVoiceRegistry`, `DubbingPipeline`):**
  - Expanded [`VoiceRegistry`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/voice_registry.py) from 4 voices to **12 profiles (`6` Hindi + `6` Kannada: `3` male + `3` female per language)**.
  - Updated [`SpeakerVoiceRegistry.register_or_update_speaker`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/speaker_voice_registry.py) to prevent same-voice collisions across up to 6 speakers per job, added `update_speaker_voice_override()`, and wired [`DubbingPipeline`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py) Stage 6 directly to persistent registry assignments.
- **Hindi & Kannada Neural TTS + Honest Telemetry (`IndicTTSService`, `EdgeTTSProvider`, `IndicF5TTSProvider`, `XTTSService`):**
  - Verified live Microsoft Edge Neural synthesis (`hi-IN-MadhurNeural`, `hi-IN-SwaraNeural`, `kn-IN-GaganNeural`, `kn-IN-SapnaNeural`) with native neural prosody profiles producing measurable acoustic differentiation (`14.92 Hz`–`35.58 Hz` F0 spread within same-gender sets) and **`0` clipped samples** at `-20.0 dBFS` across all 12 voices.
  - Implemented missing `XTTSService.is_available()`, enforced strict Kannada rejection on `XTTS-v2` (Hindi-only), and standardized honest telemetry (`real_provider`, `actual_inference_device`, `is_fallback`, `fallback_reason`, `voice_generation_mode`).
- **Consent-Gated Voice Cloning & Similarity (`VoiceProfileService`):**
  - Strictly enforces `consent_status == "authorized"`, blocks unauthorized public-figure cloning (`is_public_figure=True`), safely downgrades short (`< 1.0s`) or noisy (`SNR < 8.0 dB`) references from `actual_voice_cloning` to `preset_voice_assignment`, and adds `evaluate_voice_similarity()`.
- **Translation Fixes (`CustomDictionaryService`, `TranslatorService`, `CommercialTranslationProvider`):**
  - Eliminated pre-translation Indic script injection via pure-English lookup (`find_matching_entries()`) paired with post-translation terminology enforcement (`enforce_glossary_on_translation()`).
  - Replaced hardcoded benchmark regexes with generalized conversational English preprocessing and Devanagari/Kannada combining-matra-safe morphosyntactic post-editing rules.
  - Added the missing `>>kan<< ` target language token for Kannada in `CommercialTranslationProvider.prepare_source_input()`.
- **Complete Verification After Final Edit:**
  - **`76 / 76` passed (`0` failed)** across the offline Prompt 8B + Prompt 8A + legacy regression suites, and **`25 / 25` passed (`0` failed)** across live neural TTS validation and voice routing suites (**`101 / 101` total passed**).

---

## 2. Modified & Created Files Index

| Component / Area | File | Summary of Prompt 8B Work |
| :--- | :--- | :--- |
| Diarization | [`services/diarization_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py) | Volume-invariant MFCC[1:20] + spectral features, sub-windowing, single-speaker dispersion guard, centroid-margin confidence, `is_uncertain` / `overlap_detected` fields, interruption word-splitting |
| Speaker Embedding & Re-ID | [`services/speaker_classifier.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/speaker_classifier.py) | Unit-RMS normalized 64-dim embeddings excluding `c0`, top-SNR multi-slice reference export, `is_uncertain` metric & camera-cut re-identification |
| Voice Catalog | [`services/tts/voice_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/voice_registry.py) | Expanded catalog to 6 Hindi + 6 Kannada distinct voice profiles (`_01`, `_02`, `_03` per gender) |
| Job Voice Locking | [`services/voice_cloning/speaker_voice_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/speaker_voice_registry.py) | Non-colliding job-level voice pool selection, persistent embeddings, `update_speaker_voice_override()` |
| Cloning & Consent Gate | [`services/voice_cloning/voice_profile_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/voice_profile_service.py) | Strict consent gate, public-figure cloning block, SNR/duration quality downgrade, `evaluate_voice_similarity()` |
| Hindi & Kannada TTS | [`services/indic_tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py) | Wired all 12 voice IDs with native neural prosody profiles and honest fallback/device telemetry |
| Edge Neural Provider | [`services/tts/providers/edge_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py) | Mapped all 12 voice IDs to Microsoft Edge Neural shortnames with SSML prosody conditioning |
| IndicF5 Provider | [`services/tts/providers/indicf5_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/indicf5_provider.py) | Honest `real_provider`, `actual_inference_device`, `voice_generation_mode`, and gated fallback reporting |
| XTTS Provider | [`services/tts/xtts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/xtts_service.py) | Implemented `is_available()`, strict Hindi-only guard (`xtts_v2_unsupported_language_kn`), honest fallback telemetry |
| Glossary & Dictionary | [`services/custom_dictionary_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/custom_dictionary_service.py) | Pure-English matching (`find_matching_entries()`) and post-translation glossary enforcement (`enforce_glossary_on_translation()`) |
| NMT Translator | [`services/translator_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py) | Generalized conversational preprocessing, combining-matra-safe Hindi/Kannada post-editing, CPU offload support |
| Commercial Translation | [`services/providers/translation/commercial_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/translation/commercial_provider.py) | Added `>>kan<< ` token in `prepare_source_input()` for `opus-mt-en-dra`, pure-English input + post-translation glossary enforcement |
| Pipeline Wiring | [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py) | Pure-English Stage 6 NMT, post-translation dictionary enforcement, locked `SpeakerVoiceRegistry` resolution |
| Dataset Governance | [`datasets/dataset_registry.json`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/datasets/dataset_registry.json) & [`services/dataset_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dataset_registry.py) | Added 10-field governance schema (`speaker_coverage`, `speaker_labels_available`, `attribution_requirements`, `redistribution_restrictions`, `suitability`, `storage_and_gpu_requirements`, etc.) |
| Model Licensing | [`services/model_license_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/model_license_registry.py) | Separated `code_license` vs `weights_license` and added `hindi_support`, `kannada_support`, `vram_estimate_mb` for all engines |
| Prompt 8B Tests | [`tests/test_prompt8b_multispeaker_tts_translation.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8b_multispeaker_tts_translation.py) | New 10-test verification suite covering diarization, 5-speaker routing, cloning consent, glossary, Kannada NMT token, registries |
| Legacy Alignment | [`tests/test_speaker_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_speaker_pipeline.py) | Aligned `test_hard_duration_boundary_clamp` with Prompt 8A's 1.15x clamp + zero-truncation overflow contract |

---

## 3. Speaker Diarization Evaluation & Improvements

### 3.1 Model Comparison (PyAnnote vs. Local Acoustic Clustering)
| Engine / Model | License (Code / Weights) | Local Runtime Status | Strengths & Limitations |
| :--- | :--- | :--- | :--- |
| **`pyannote/speaker-diarization-community-1` / `3.1`** | `MIT` / `CC-BY-4.0` (gated HF access) | Optional (not pre-installed in venv; no unauthenticated HF token bundled) | SOTA multi-speaker turn & overlap neural diarization (`~850 MB` VRAM); supported seamlessly in [`SpeakerDiarizationService._init_pyannote_pipeline`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L100-L110) once `pyannote.audio` + `HF_TOKEN` are supplied. |
| **Upgraded Local Acoustic Clustering (`SpeakerDiarizationService`)** | `BSD-3-Clause` / DSP (No pretrained weights) | **Active default (`CPU`, `0 MB` VRAM)** | Zero external weight dependency, volume-invariant 40+ dim vocal-tract embeddings, silhouette clustering with single-speaker dispersion safeguard, word-timestamp interruption splitting, and calibrated uncertainty flagging. |

### 3.2 Root Causes Fixed in Diarization
1. **Amplitude sensitivity (volume jumps splitting one speaker):** Normalized every analysis chunk to unit RMS (`chunk / (rms + 1e-6)`) and removed `MFCC[0]` energy (`mfcc = mfcc_full[1:20, :]`), paired with raw L2 cosine dispersion check (`p90_dist < 0.015`) before z-score whitening so quiet vs. loud turns from the same person never fragment into multiple speakers.
2. **Short/medium turn under-sampling:** Updated `_append_subwindows()` in [`services/diarization_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L196-L212) to sub-window turns `> 0.90s` (`win=0.75s, step=0.35s` up to `2.5s`), ensuring multi-speaker panels with `1.5s–2.0s` turns yield enough windows per speaker for accurate agglomerative clustering (`3/3` speakers recovered).
3. **Never infer speaker identity or gender from pitch alone:** Embeddings combine MFCC[1:20] mean/std, delta-MFCCs, spectral centroid, spectral rolloff, spectral contrast, and only a light `0.5x` log-F0 term; speaker continuity across camera cuts relies on cosine matching of 64-dim unit-RMS vocal-tract embeddings in [`SpeakerClassifierService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/speaker_classifier.py).
4. **Calibrated confidence & uncertainty signaling:** Added `is_uncertain`, `uncertainty_reason` (`low_speaker_margin`, `short_utterance_turn`, `high_background_noise`), and `overlap_detected` on [`SpeakerSegment`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L29-L64), plus word-level interruption splitting in `assign_speakers_to_asr_segments()`.

---

## 4. Speaker-to-Voice Mapping Architecture

- **12-Voice Target Catalog ([`services/tts/voice_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/voice_registry.py)):**
  - **Hindi (`hi`):** `hi_male_01` (Aarav), `hi_male_02` (Vihaan), `hi_male_03` (Rohan), `hi_female_01` (Ananya), `hi_female_02` (Diya), `hi_female_03` (Meera).
  - **Kannada (`kn`):** `kn_male_01` (Chetan), `kn_male_02` (Praveen), `kn_male_03` (Karthik), `kn_female_01` (Kavya), `kn_female_02` (Nandini), `kn_female_03` (Anjali).
- **Zero-Collision Job Assignment ([`SpeakerVoiceRegistry`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/speaker_voice_registry.py#L168-L258)):**
  - Tracks `used_voice_ids` per `job_id`, prefers unused voices within the inferred acoustic gender register, falls back across the full 6-voice language pool before ever reusing an ID, and persists each speaker's `target_voice_id`, `source_speaker_embedding`, and `voice_profile` across the entire video.
  - Supports live reassignment via `update_speaker_voice_override(job_id, speaker_id, new_voice_id)` while preserving persistent embeddings and updating `routing_basis = "user_override"`.
  - Wired into [`DubbingPipeline`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L988-L1024) Stage 6 so Stage 7 TTS always uses the locked job speaker voice.

---

## 5. Hindi & Kannada Neural TTS Audit & Honest Telemetry

| TTS Engine | Hindi (`hi`) Support | Kannada (`kn`) Support | Local Runtime / Weights Status | Inference Device & VRAM | Commercial Suitability & Honest Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Microsoft Edge Neural (`EdgeTTSProvider` -> `IndicTTSService`)** | **Yes** (`hi-IN-MadhurNeural`, `hi-IN-SwaraNeural` + 6 prosody presets) | **Yes** (`kn-IN-GaganNeural`, `kn-IN-SapnaNeural` + 6 prosody presets) | **Active default** (live cloud synthesis verified) | Cloud + CPU DSP (`0 MB` VRAM) | High naturalness for 1–2 voices per gender; prosody conditioning (`-4%`/`+4%` rate, `-14Hz` to `+12Hz` pitch) cleanly separates 3+ speakers without raw `pitch_shift` artifacts, though Azure Speech SLA is needed for commercial SaaS terms. |
| **AI4Bharat `IndicF5`** (`IndicF5TTSProvider`) | **Yes** (Devanagari + zero-shot ref) | **Yes** (Kannada + zero-shot ref) | Supported wrapper (`f5_tts` / gated HF repo `ai4bharat/IndicF5` not downloaded locally) | CUDA (`~1800 MB` VRAM) | Best candidate for true zero-shot multi-speaker `hi` + `kn` (`speaker_conditioned_tts`) once `HF_TOKEN` & gated terms are approved; currently reports honest `is_fallback=True`, `real_provider="gtts"` when weights unavailable. |
| **AI4Bharat `Indic-TTS` FastPitch / HiFi-GAN** | **Yes** | **Yes** | Registered in `ModelLicenseRegistry` (local checkpoints not bundled) | CUDA / CPU (`~650 MB` VRAM) | MIT code, CC-BY-4.0 weights; viable offline open-weights alternative once checkpoints + runtime are installed. |
| **Coqui `XTTS-v2` (`XTTSService`)** | **Yes** (`hi` only) | **NO** (`kn` not supported) | Wrapper fixed (`is_available()` returns `False` without Coqui `TTS` package) | CUDA (`~2200 MB` VRAM) | **Do NOT use for Kannada** — strictly blocked for `kn` in [`XTTSService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/xtts_service.py#L62-L80) (`fallback_reason="xtts_v2_unsupported_language_kn"`). CPML license is non-commercial. |
| **gTTS Fallback** | **Yes** (single monotonic voice) | **Yes** (single monotonic voice) | Installed fallback (`0 MB` VRAM) | Cloud + CPU DSP | Last-resort offline/network resilience only when Edge Neural fails (`is_fallback=True`). |

All synthesis responses now return truthful telemetry: `real_provider`, `actual_inference_device`, `is_fallback`, `fallback_reason`, and `voice_generation_mode`.

---

## 6. Consent-Based Voice Cloning & Speaker Similarity Governance

Implemented in [`VoiceProfileService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/voice_profile_service.py):
- **Explicit 3-Mode Distinction:**
  1. `preset_voice_assignment` — Default neural voice profile selection (`IndicTTSService` / `EdgeTTSProvider`), clearly reported with `is_true_voice_cloning = False`.
  2. `speaker_conditioned_tts` — Zero-shot acoustic conditioning (`IndicF5TTSProvider`) requiring valid reference audio (`>= 1.0s` active speech, `SNR >= 8.0 dB`).
  3. `actual_voice_cloning` — Identity cloning (`XTTSService`, Hindi-only non-commercial research with consent).
- **Mandatory Guardrails Verified:**
  - `consent_status != "authorized"` raises `VoiceConsentRequiredError` immediately.
  - `is_public_figure=True` with `requested_mode="actual_voice_cloning"` raises `VoiceConsentRequiredError` immediately.
  - Insufficient reference audio (`active_speech_duration_sec < 1.0s` or `estimated_snr_db < 8.0 dB`) logs `reference_quality_ok = False` and automatically downgrades `requested_mode` to `preset_voice_assignment`.
- **Measured Speaker Similarity (`evaluate_voice_similarity()`):**
  - Same-speaker clean reference pair (`118.1 Hz` male): `acoustic_cosine_similarity = 1.0000`, `f0_difference_hz = 0.0 Hz`, `is_true_voice_cloning = True` (when mode is `actual_voice_cloning`).
  - Cross-speaker pair (`118.1 Hz` male vs. `224.2 Hz` female): `acoustic_cosine_similarity = 0.1322`, `f0_difference_hz = 106.1 Hz`, `is_true_voice_cloning = False`.

---

## 7. Translation Fixes & Linguistic Evaluation

### 7.1 Architectural Fixes Implemented
1. **Pure English Source -> Post-Translation Glossary Enforcement:** Replaced mid-sentence Indic script injection with [`CustomDictionaryService.find_matching_entries()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/custom_dictionary_service.py) (pre-translation discovery only) followed by `enforce_glossary_on_translation()` on decoded Hindi/Kannada text.
2. **Generalized Conversational Preprocessing & Indic Morphosyntactic Post-Editing ([`TranslatorService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L264-L407)):**
   - Preprocesses conversational English markers (`"Say, people end up paying more."` -> `"Suppose people eventually pay more."`), avoiding brittle single-sentence hardcodes.
   - Replaces Python regex `\b` (which breaks on Devanagari and Kannada combining vowel matras `Mn`/`Mc` such as `है`, `मैं`, `ಹೊಂದಿದ್ದೇನೆ`, `ಇದೆ`) with explicit Unicode whitespace/punctuation lookarounds, fixing Hindi/Kannada dative possessor and modal obligation agreement (`"कि मैं प्रभावित करने के लिए है"` -> `"जो मुझे प्रभावित करना है"`, `"ನಾನು ಒಂದು ಪ್ರಶ್ನೆ ಹೊಂದಿದ್ದೇನೆ"` -> `"ನನಗೆ ಒಂದು ಪ್ರಶ್ನೆ ಇದೆ"`).
3. **Kannada Target Token in Commercial Translation ([`CommercialTranslationProvider`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/translation/commercial_provider.py#L96-L108)):**
   - Prepends required `>>kan<< ` routing prefix for `Helsinki-NLP/opus-mt-en-dra` on Kannada requests (`>>kan<< Hey everyone...`), preventing accidental Dravidian-language drift.

### 7.2 Live NLLB-200 Multi-Accent Translation Output Audit (`cuda`, `float16`)
Tested live across American, British, and Indian English samples (`6` translations in `17.151s` including model load on RTX 3050):
- **American English:** `"Hey everyone, I just got to the studio and I have a question about DubSync AI on NVIDIA GPU."`
  - **Hindi:** `"नमस्ते सभी, मैं सिर्फ स्टूडियो में आया और मेरा एक सवाल है DubSync एआई पर एनवीडिया जीपीयू."` *(Applied glossary: `NVIDIA` -> `एनवीडिया`, `GPU` -> `जीपीयू`)*
  - **Kannada:** `"ಹಲೋ ಎಲ್ಲರೂ, ನಾನು ಸ್ಟುಡಿಯೋಗೆ ಬಂದಿದ್ದೇನೆ ಮತ್ತು ಎನ್ವಿಡಿಯಾ ಜಿಪಿಯುನಲ್ಲಿ ಡಬ್ಸಿಂಕ್ AI ಬಗ್ಗೆ ನನಗೆ ಒಂದು ಪ್ರಶ್ನೆ ಇದೆ."` *(Applied glossary: `NVIDIA` -> `ಎನ್ವಿಡಿಯಾ`, `GPU` -> `ಜಿಪಿಯು`; natural dative agreement `"ನನಗೆ ಒಂದು ಪ್ರಶ್ನೆ ಇದೆ"`)*
- **British English:** `"Rather brilliant kit, mate, though people end up paying extra for that neural network module."`
  - **Preprocessed English:** `"Rather brilliant kit, mate, though people eventually pay extra for that neural network module."`
  - **Hindi:** `"काफी शानदार किट, दोस्त, हालांकि लोगों को अंततः उस न्यूरल नेटवर्क मॉड्यूल के लिए अतिरिक्त भुगतान."` *(Applied glossary: `neural network` -> `न्यूरल नेटवर्क`)*
  - **Kannada:** `"ಬದಲಿಗೆ ಅದ್ಭುತ ಕಿಟ್, ಮಿತ್ರ, ಆದರೂ ಜನರು ಅಂತಿಮವಾಗಿ ಆ ನರಮಂಡಲದ ನೆಟ್ವರ್ಕ್ ಮಾಡ್ಯೂಲ್ ಹೆಚ್ಚುವರಿ ಪಾವತಿಸಲು."`
- **Indian English:** `"Kindly confirm whether our team will meet at nine sharp to review the DubSync AI dubbing workflow."`
  - **Hindi:** `"कृपया पुष्टि करें कि क्या हमारी टीम डब सिंक एआई डबिंग कार्यप्रवाह की समीक्षा करने के लिए नौ बजे मिलेंगे।"`
  - **Kannada:** `"ದಯವಿಟ್ಟು ನಮ್ಮ ತಂಡವು ಡಬ್ಸಿಂಕ್ AI ಡಬ್ಬಿಂಗ್ ಕೆಲಸದ ಹರಿವನ್ನು ಪರಿಶೀಲಿಸಲು 9 ಕ್ಕೆ ಭೇಟಿಯಾಗುತ್ತದೆಯೇ ಎಂದು ಖಚಿತಪಡಿಸಿ."`

*(Honest observation: When NLLB transliterates a glossary source term directly into Indic script — e.g., `"DubSync AI"` -> `"डब सिंक एआई"` or `"neural network"` -> `"ನರಮಂಡಲದ"` — Latin glossary matching intentionally skips it to avoid corrupting Indic morphology, whereas Latin leftovers like `NVIDIA`, `GPU`, and `neural network` in Hindi were cleanly substituted.)*

---

## 8. Dataset Registry & Governance Documentation

All 10 required governance fields are structured in [`datasets/dataset_registry.json`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/datasets/dataset_registry.json) and parsed by [`DatasetRegistry`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dataset_registry.py). Per Prompt 8B rules, **no large datasets were auto-downloaded or used for training**.

| Dataset (`dataset_id`) | Languages | Speaker Coverage & Labels | License & Commercial Status | Attribution & Redistribution | Suitability | Storage / GPU Req |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`kathbath`** (AI4Bharat IndicSUPERB) | `hi`, `kn` | ~1,218 speakers, ~128h Hi / ~140h Kn (`labels=True`) | `CC-BY-4.0` (Permitted w/ attribution) | Cite Javed et al. (AAAI 2023); retain CC-BY-4.0 notice | ASR eval, speaker verification & fine-tuning | Subset `60 MB` (Full `~30 GB`); RTX 3050 6GB or CPU |
| **`indictts_hi_kn_samples`** (IITM Indic-TTS) | `hi`, `kn` | Studio male & female speakers (`labels=True`) | Research / Permissive Attribution (verify IITM terms) | Cite Baby et al. (Interspeech 2016) & IITM Donlab | TTS eval & acoustic naturalness benchmarking | Eval `60 MB` (Full `~8 GB`); training needs >=16–24 GB GPU |
| **`ai4bharat_rasa_indicvoices_r`** (Rasa / IndicVoices-R) | `hi`, `kn` | IndicVoices-R: 1,704h / 22 langs (`labels=True`) | `CC-BY-4.0` (Permitted; cloning consent-gated) | Cite AI4Bharat (2024); no contributor impersonation | Expressive multi-speaker TTS training & eval | Full `~50–200 GB`; fine-tuning needs L4/A100 24GB+ |
| **`openslr_indic_kn_hi`** (SLR79 Kn / SLR103 Hi) | `hi`, `kn` | Dozens of male/female Kn + ~90h Hi (`labels=True`) | `CC-BY-SA-4.0` (SLR79) / `Apache-2.0` (SLR103) | Cite Sodimana / Kjartansson et al.; ShareAlike on SLR79 | Multi-speaker pronunciation, ASR & speaker eval | SLR79 `~5.6 GB`, SLR103 `~12 GB`; RTX 3050 / CPU |
| **`flores200_en_hi_kn`** (FLORES-200) | `en`, `hi`, `kn` | Text-only parallel corpus (`labels=False`) | `CC-BY-SA-4.0` (Permitted w/ SA) | Cite Goyal et al. (2022); ShareAlike on modified | NMT BLEU / chrF / COMET evaluation | `15 MB` text; RTX 3050 (`~1.2 GB` VRAM) |
| **`samanantar_en_hi_kn_samples`** | `en`, `hi`, `kn` | Text-only (8.56M En-Hi, 4.09M En-Kn, `labels=False`) | `CC-BY-4.0` | Cite Ramesh et al. (TACL 2022) | Terminology, entity & translation eval | Sample `25 MB` (Full `~4 GB`); RTX 3050 |
| **`librispeech_mini_test`** (OpenSLR 12) | `en` | 2,484 speakers full / 40 test-clean (`labels=True`) | `CC-BY-4.0` (Permitted) | Cite Panayotov et al. (ICASSP 2015) | English ASR WER/CER & speaker eval | `50 MB` mini (`~346 MB` test-clean); `0.5 GB` VRAM |
| **`indic_speech_en_in_eval`** | `en` | Multi-speaker Indian English (`labels=True`) | `CC-BY-4.0` | Cite AI4Bharat / IITM | Indian English accent ASR eval | `35 MB`; RTX 3050 (`~0.5 GB` VRAM) |
| **`ami_mini_diarization`** (AMI Meeting) | `en` | 4 speakers/meeting (`labels=True`) | `CC-BY-4.0` | Cite Carletta et al. (MLMI 2005) | Multi-speaker DER, overlap & rapid turns | `40 MB` slice (Full `~18 GB`); CPU / `~0.8 GB` VRAM |
| **`dubsync_heldout_multicondition`** | `en`, `hi`, `kn` | Multi-speaker video clips (`labels=True`) | `MIT License` | DubSync AI internal QA | End-to-end multi-speaker video QA (Ready locally) | `45 MB`; RTX 3050 6GB |

---

## 9. Model Code vs. Weights Licensing Matrix ([`ModelLicenseRegistry`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/model_license_registry.py))

| Model Key | Component | Code License | Weights License | Commercial Status | Hi / Kn Support | Est. VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `faster_whisper_base` | `asr` | `MIT License` | `MIT License` | `PERMITTED` | English En-US/UK/IN input | `480.0 MB` |
| `acoustic_diarization` | `diarization` | `BSD-3-Clause` | Algorithmic DSP (No weights) | `PERMITTED` | Language-agnostic | `0.0 MB` |
| `pyannote_diarization` (`community-1`) | `diarization` | `MIT License` | `CC-BY-4.0` (`community-1` / Gated HF) | `REVIEW_REQUIRED` | Language-agnostic | `850.0 MB` |
| `nllb_200_distilled` | `translation` | `MIT License` | `CC-BY-NC-4.0` | `NON_COMMERCIAL` (Academic mode) | `Hi=True`, `Kn=True` | `1177.2 MB` |
| `commercial_translation_opus` | `translation` | `MIT / Apache-2.0` | `CC-BY-4.0` | `PERMITTED` | `Hi=True`, `Kn=True` (`>>kan<< `) | `320.0 MB` |
| `indic_trans_2` (`dist-200M`) | `translation` | `MIT License` | `MIT License` | `PERMITTED` | `Hi=True`, `Kn=True` | `700.0 MB` |
| `indic_tts_fastpitch` | `tts` | `MIT License` | `CC-BY-4.0` (verify IITM terms) | `PERMITTED` | `Hi=True`, `Kn=True` | `650.0 MB` |
| `indic_f5` | `tts` | `MIT License` | Gated HF Repo (`ai4bharat/IndicF5`) | `REVIEW_REQUIRED` | `Hi=True`, `Kn=True` | `1800.0 MB` |
| `edge_tts_neural` | `tts` | `LGPL-3.0` | Cloud SaaS (Azure SLA required for prod) | `REVIEW_REQUIRED` | `Hi=True`, `Kn=True` | `0.0 MB` |
| `xtts_v2_cloning` | `voice_cloning` | `MPL-2.0` | `CPML` (Non-Commercial) | `NON_COMMERCIAL` | `Hi=True`, **`Kn=False`** | `2200.0 MB` |

---

## 10. RTX 3050 6GB GPU & VRAM Optimization Metrics

Measured directly on `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6143.5 MB` total) during [`scratch/run_prompt8b_benchmarks.py`](file:///C:/Users/User/.gemini/antigravity/brain/5ec9b17b-c341-450e-8628-844e11cbb4e2/scratch/run_prompt8b_benchmarks.py):
- **Initial Idle State:** `0.0 MB` allocated / `0.0 MB` reserved (`6143.5 MB` free).
- **Stage 6 Translation Active (`NLLB-200-distilled-600M`, `cuda`, `float16`):** `1185.3 MB` allocated, `1212.0 MB` reserved, peak allocation **`1198.4 MB`** (`19.5%` of 6GB capacity).
- **After `TranslatorService.offload_to_cpu()` + `device_manager.clear_memory()`:** Allocated VRAM dropped to **`8.1 MB`** and reserved VRAM dropped from **`1212.0 MB` -> `20.0 MB`** (`6123.5 MB` / `99.7%` free for Stage 10 Wav2Lip).
- **Diarization & TTS Footprint:** Both local acoustic clustering (`SpeakerDiarizationService`) and `EdgeTTSProvider` synthesis + DSP run with **`0.0 MB` GPU VRAM overhead**, avoiding co-residency contention with Faster-Whisper, NLLB-200, and Wav2Lip on the 6GB card.

---

## 11. Multi-Speaker Quality Benchmark Results (`prompt8b_benchmarks.json`)

### 11.1 Diarization & Real Multi-Speaker Video Matrix
| Scenario | Ground Truth Speakers | Detected Speakers | Frame Accuracy / DER Proxy | Uncertain Turns | Voice Collisions (`hi` / `kn`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 Speaker (`3x` volume jump: `0.14 -> 0.52 -> 0.16`) | `1` | `1` (`SPEAKER_00`) | `1.0000` (`DER = 0.0000`) | `0` | N/A |
| 2 Speakers Alternating (Male + Female) | `2` | `2` | `1.0000` (`DER = 0.0000`) | `0` | N/A |
| 3 Speakers Panel (`S0 -> S1 -> S2 -> S0`) | `3` | `3` | `1.0000` (`DER = 0.0000`) | `0` | N/A |
| Interruption / Word-Level Overlap (`assign_speakers_to_asr_segments`) | `2` | `2` (`2` split turns) | Clean word boundary split | N/A | N/A |
| Background Noise (`~12 dB` SNR, 2 Speakers) | `2` | `2` | `1.0000` (`DER = 0.0000`) | `0` | N/A |
| 4-Speaker Allocation Check (M/F/M/F) | `4` | `4` | N/A | `0` | **`0` (`4` unique IDs in `hi` & `kn`)** |
| Real Video: [`section4b_dual_face_real4.mp4`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/test_videos/section4b_dual_face_real4.mp4) (`52.46s`) | Dual-face video | `3` speakers across `17` turns (`3.812s`) | Honest `is_uncertain` surfacing | `5` flagged | **`0`** (`hi_female_01..03`, `kn_female_01..03`) |
| Real Video: [`section4b_dual_face_real2.mp4`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/test_videos/section4b_dual_face_real2.mp4) (`87.53s`) | Dual-face video | `2` speakers across `37` turns (`6.474s`) | Consistent cross-turn tracking | `3` flagged | **`0`** (`hi_female_01..02`, `kn_female_01..02`) |

### 11.2 Live 12-Voice Acoustic Separation Audit (`EdgeTTSProvider`, 16kHz Mono PCM WAV)
| Voice ID | Language / Gender | Neural Base Model | Median F0 (Hz) | Spectral Centroid (Hz) | RMS (dBFS) | Peak Amp | Clipped Samples | Duration (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `hi_male_01` | Hindi / Male | `hi-IN-MadhurNeural` | `109.64 Hz` | `1453.91 Hz` | `-20.0` | `0.5226` | `0` | `7.680s` |
| `hi_male_02` | Hindi / Male | `hi-IN-MadhurNeural` | `101.92 Hz` | `1463.09 Hz` | `-20.0` | `0.5001` | `0` | `8.000s` |
| `hi_male_03` | Hindi / Male | `hi-IN-MadhurNeural` | `118.53 Hz` | `1491.25 Hz` | `-20.0` | `0.5048` | `0` | `7.392s` |
| `hi_female_01` | Hindi / Female | `hi-IN-SwaraNeural` | `244.07 Hz` | `1745.92 Hz` | `-20.0` | `0.6422` | `0` | `7.424s` |
| `hi_female_02` | Hindi / Female | `hi-IN-SwaraNeural` | `264.76 Hz` | `1723.26 Hz` | `-20.0` | `0.6358` | `0` | `7.680s` |
| `hi_female_03` | Hindi / Female | `hi-IN-SwaraNeural` | `229.18 Hz` | `1692.43 Hz` | `-20.0` | `0.6069` | `0` | `7.136s` |
| `kn_male_01` | Kannada / Male | `kn-IN-GaganNeural` | `111.05 Hz` | `1228.43 Hz` | `-20.0` | `0.6423` | `0` | `6.688s` |
| `kn_male_02` | Kannada / Male | `kn-IN-GaganNeural` | `100.67 Hz` | `1179.33 Hz` | `-20.0` | `0.6430` | `0` | `6.944s` |
| `kn_male_03` | Kannada / Male | `kn-IN-GaganNeural` | `115.59 Hz` | `1292.31 Hz` | `-20.0` | `0.6349` | `0` | `6.464s` |
| `kn_female_01` | Kannada / Female | `kn-IN-SapnaNeural` | `191.43 Hz` | `1300.10 Hz` | `-20.0` | `0.6276` | `0` | `6.944s` |
| `kn_female_02` | Kannada / Female | `kn-IN-SapnaNeural` | `206.44 Hz` | `1355.59 Hz` | `-20.0` | `0.6383` | `0` | `7.232s` |
| `kn_female_03` | Kannada / Female | `kn-IN-SapnaNeural` | `179.04 Hz` | `1257.57 Hz` | `-20.0` | `0.6315` | `0` | `6.656s` |

- **Within-Gender F0 Separation Spread:** Hindi Male `16.61 Hz`, Hindi Female `35.58 Hz`, Kannada Male `14.92 Hz`, Kannada Female `27.40 Hz`. Zero clipping (`0` clipped samples) across all 12 synthesized profiles.

---

## 12. Remaining Limitations & Honest Risk Assessment

1. **Same-Gender Base Timbral Count in Cloud Edge Neural TTS:** Microsoft Edge Neural provides 2 distinct neural base speakers per language (`MadhurNeural` / `SwaraNeural` for Hindi, `GaganNeural` / `SapnaNeural` for Kannada). Slots `_02` and `_03` achieve distinct prosodic registers (`rate` and `pitch` conditioning via Edge SSML rather than crude waveform shifting), whereas truly distinct 4+ vocal timbres per language require enabling `ai4bharat/IndicF5` (`HF_TOKEN` + gated terms acceptance) or local `Indic-TTS` checkpoints.
2. **Acoustic Clustering Over-Splitting Without PyAnnote Neural Embeddings:** Because `pyannote.audio` (`community-1` / `3.1`) is not installed/authenticated locally, acoustic-only MFCC/spectral clustering occasionally splits expressive same-gender speech (e.g., `3` clusters with `5` uncertain turns on `section4b_dual_face_real4.mp4`). Prompt 8B flags these turns with `is_uncertain=True` and prevents voice collisions, while Prompt 8C will incorporate multimodal audio-visual speaker coherence (`VisualSpeakerTrackingService`) and Lip-Sync Alignment.
3. **Literal Transliteration vs. Latin Glossary Acronyms:** Post-translation `enforce_glossary_on_translation()` reliably converts preserved English glossary terms (`NVIDIA`, `GPU`, `neural network`), whereas phrases already transliterated phonetically by NLLB into Devanagari/Kannada (`डब सिंक एआई`) remain as Indic transliterations.

---

## 13. Complete Test Suite Verification Summary

All test suites were executed **after the final code edits** with **zero skipped or relaxed failures**:

| Command / Suite Scope | Execution Mode | Passed | Failed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `tests/test_prompt8b_multispeaker_tts_translation.py` | Sandboxed (`BypassSandbox: false`) | **10** | 0 | All Prompt 8B diarization, multi-speaker routing, cloning consent, glossary, Kannada token, and registry checks |
| `tests/test_prompt8a_reliability.py` | Sandboxed (`BypassSandbox: false`) | **5** | 0 | Confirms 100% preservation of Prompt 8A FFmpeg, anti-leakage, zero-truncation, and VRAM reliability |
| `tests/test_speaker_pipeline.py` | Sandboxed (`BypassSandbox: false`) | **16** | 0 | Device manager, diarization, classification, voice registry, duration controller, lip-sync timing |
| `tests/test_dataset_services.py` | Sandboxed (`BypassSandbox: false`) | **9** | 0 | Dataset registry metadata, quality gates, 64-dim embeddings |
| `tests/test_custom_dictionary.py` | Sandboxed (`BypassSandbox: false`) | **8** | 0 | Custom dictionary CRUD + post-translation enforcement |
| `tests/test_section11_pipeline_gpu.py` | Sandboxed (`BypassSandbox: false`) | **10** | 0 | GPU/VRAM lifecycle, commercial mode compliance, multi-speaker continuity |
| `tests/test_section6_translation_validation.py` | Sandboxed (`BypassSandbox: false`) | **18** | 0 | En->Hi / En->Kn translation routing, entities, punctuation, negation, questions |
| `tests/test_section7_tts_voice_validation.py` + `tests/test_section15_voice_routing.py` | Live Cloud TTS (`BypassSandbox: true`) | **25** | 0 | Live `edge-tts` synthesis (`18` Section 7 + `7` Section 15 voice routing tests) |
| **TOTAL VERIFIED** | Combined Offline (`76` in `99.98s`) + Live (`25` in `42.38s`) | **101** | **0** | **100% Pass Rate (`0` failures)** |

---

**Next Step:** Prompt 8B is complete and verified. **Awaiting explicit user approval before beginning Prompt 8C (Lip-Sync, Audio-Visual Speaker Synchronization & Final Video Production Quality).**
