# DubSync AI – Natural Voice Engine: Analysis and Implementation Plan

**Status:** Analysis only. **No source file was modified.** Awaiting approval.
**Date:** 2026-12-04
**Method:** Read the live source, `logs/dubsync.log`, `.env`, installed packages, and prior reports. A few external facts come from a web search and are flagged as such.

> **Limit of this analysis.** I have not listened to the generated audio. Every root cause below is a code-verified or log-verified contributor to artificial-sounding speech. None is a perceptual proof. Phase 0 of the plan adds an objective and listening baseline so improvements can be measured instead of assumed.

---

## 1. Current TTS implementation and model identification

| Item | Verified finding | Evidence |
|---|---|---|
| Default provider | `indic_tts` → `IndicTTSService` | `services/tts/factory.py:78` (`TTS_PROVIDER` default `indic_tts`); `config.py:109` |
| Real synthesis engine | **Microsoft Edge online neural TTS** via the `edge-tts` package (`edge-tts 7.3.1`). It is cloud-only and not an AI4Bharat model. | `services/indic_tts_service.py:349-396`; log voice counts below |
| Voices actually used | `hi-IN-SwaraNeural` ×670, `hi-IN-MadhurNeural` ×367, `kn-IN-SapnaNeural` ×249, `kn-IN-GaganNeural` ×150 (log lines; see caveat in §3.7) | `logs/dubsync.log` |
| Fallback | `gTTS` (Google Translate TTS) plus a librosa pitch shift of ±0.75 st | `indic_tts_service.py:402-456` |
| "Indic-TTS / FastPitch / HiFi-GAN" claim | **Not implemented.** The class docstring mentions it, but no such model is loaded. `models/tts/indic_tts` is never populated. | `indic_tts_service.py:1-14, 96` |
| IndicF5 (zero-shot cloning) | Provider code exists but is **not active**. The model is not downloaded, `HF_TOKEN` is unset, and `ai4bharat/IndicF5` is gated. The `f5_tts` and `vocos` packages are installed from `temp/IndicF5_repo`. | `indicf5_provider.py`; HF cache lists only NLLB, Helsinki, faster-whisper; `HF_TOKEN` unset |
| XTTS-v2 | Provider exists, but the `TTS` (Coqui) package is **not installed**. XTTS-v2 has no Kannada, and the code routes Kannada to `IndicTTSService`. | `xtts_service.py:67-85`; import probe `TTS: False` |
| Compute | CPU DSP plus cloud. **No GPU is used for TTS.** | telemetry `gpu_accelerated=False` |
| Sample rate | Intermediate TTS WAVs are **16 kHz mono PCM16**. The final muxed audio is AAC at 48 kHz, but it is upsampled from 16 kHz content. | `ffprobe`/`sf.info` on latest outputs and `temp/` |

**Staleness note.** `SECTION1_CURRENT_TTS_AUDIT.md` and `SECTION1_5_TTS_PROVIDER_FORENSICS.md` (Oct 2026) say gTTS handled 100% of utterances. That predates the Edge path. The current code and the log both show Edge as the primary engine.

## 2. Existing voice-generation workflow (verified)

```
ASR segments → diarization (speaker_id) → acoustic gender/emotion profile
   → NLLB translation (hi/kn)
   → [Stage 6→7: translator offloaded, VRAM freed]  (dubbing_pipeline.py:1113)
   → TTSService.synthesize_segments()  (ThreadPool, TTS_CONCURRENCY=4, ordered)
        → provider.synthesize(text, lang, voice_config{voice_id, gender, speaker_id,
                                                      target_duration, emotion})
        → IndicTTSService: Edge request (rate ±%, pitch ±Hz)  [fallback: gTTS]
        → librosa.load → 16 kHz mono → trim silence
        → question-intonation tail pitch-shift, ±0.6 dB "emotion" gain
        → DurationController.fit_audio_to_duration()  (phase vocoder, 0.85–1.15x)
        → RMS normalise (target 0.10, peak ≤ 0.92)
   → VAD / TimingAligner / AudioAssembly (16 kHz) → Wav2Lip → mux
```

Voice routing uses `VoiceRegistry` (3 slots per language and gender) plus `SpeakerVoiceRegistry` and `VoiceCloneRegistry`, which keep a speaker's voice stable across chunks.

## 3. Root causes of the artificial sound

Ranked by expected audible impact, with the evidence level for each.

| # | Cause | Evidence | Level |
|---|---|---|---|
| 3.1 | **Heavy time-stretching with a phase vocoder.** Because of 16 kHz assembly, translated Hindi and Kannada run longer than the English slot. **62.1% of 1,436 logged utterances hit the +15% stretch ceiling**, 12.3% hit the −15% floor, and 90.5% were stretched by ≥5%. `librosa.phase_vocoder` is known to add phasiness and metallic smearing. | log analysis; `duration_controller.py:34-35, 137-141` | Verified count, over all `[IndicTTS] Synthesized` lines in `logs/dubsync.log`. That log also includes test runs, so the exact percentages are indicative. Audible effect is the standard property of the method, unmeasured here. |
| 3.2 | **Band-limited audio.** Every TTS output is resampled to 16 kHz, which caps content at 8 kHz Nyquist. Source Edge audio is 24 kHz. This dulls sibilants and "air" and gives a telephone-like timbre. The 48 kHz final track is only an upsample. | `indic_tts_service.py:432`; TTS WAV `16000 Hz` | Verified |
| 3.3 | **No expressive control.** The Edge path passes only `rate` and `pitch`. The `emotion` argument becomes a ±0.6 dB gain change. There are no styles, no pause or emphasis control, and no per-sentence prosody planning. | `indic_tts_service.py:189-195, 364-370`; `edge_provider._async_synthesize(rate, pitch)` | Verified |
| 3.4 | **Splice-based intonation hack.** For questions, the last 25% is pitch-shifted +0.4 st with `librosa.effects.pitch_shift`, then crossfaded. This adds artifacts at the join and is not real prosody. | `indic_tts_service.py:171-186` | Verified |
| 3.5 | **Multi-speaker differentiation is superficial.** All 3 slots per gender map to **one** Edge voice (`ID_TO_VOICE`), differing only by ±12–14 Hz pitch and ±4% rate. A video therefore has at most 2 genuinely distinct voices per language, one male and one female. Two same-gender speakers sound like the same person with a pitch offset. | `edge_provider.py:57-73`; `indic_tts_service.py:59-77, 366-370` | Verified |
| 3.6 | **Speaker identity is never preserved.** `voice_generation_mode` is always `preset_voice_assignment` and `voice_identity_source` is `acoustic_profile`. Reference audio is captured (`speaker_voice_profiles/`, `SPEAK_ref.wav`) but nothing consumes it, since IndicF5 and XTTS are inactive. | telemetry fields; `voice_profile_service.py` | Verified |
| 3.7 | **Voice can switch mid-video on fallback.** If Edge fails, that segment is rendered by gTTS, a different and more robotic voice, with a pitch hack. The log shows 158 Edge-failure fallbacks, 135 of them "Cannot connect to host speech.platform.bing.com" (likely offline or sandboxed runs). Real-world rate is unknown. **Caveat:** the success log line prints `provider voice: <edge voice>` even when gTTS produced the audio (`edge_voice` is set before synthesis, line 359 vs 569). The log therefore overstates Edge usage, and only the telemetry field `real_provider` is reliable. | log; `indic_tts_service.py:359, 569` | Verified |
| 3.8 | **Operational and legal fragility.** Edge-TTS is an unofficial client of Microsoft's Edge read-aloud service. It needs internet, has no SLA, and its terms for commercial use are unclear. It also accounts for about 40% of wall time on 25-minute videos (Prompt 5 report). | Prompt 5 report; code | Verified (speed). The legal point needs your own review. |
| 3.9 | **Translation length mismatch feeds 3.1.** NLLB output is not length-controlled for the available time slot, so TTS must be squeezed. Better timing starts before synthesis, not after. | stretch statistics | Inference |

**Supports multiple speakers?** Partly: two voices per language and gender, stable per speaker, with weak differentiation (3.5).
**Supports natural Hindi and Kannada?** Yes at the pronunciation level (Edge `hi-IN` and `kn-IN` neural voices). Prosody is flat and the bandwidth and stretch artifacts remain.
**Supports emotion, pitch, pauses, style control?** Pitch and rate only. Emotion is effectively unsupported. Pauses are handled downstream by the aligner, not by the voice.

## 4. Recommended architecture

### 4.1 Principle: a drop-in provider, not a pipeline change
Add `voice_engine/` as a **new provider** registered in `TTSProviderFactory` (one import and one registry line). It implements the existing `BaseTTSProvider.synthesize(text, target_lang, output_path, voice_config)` contract, so `TTSService`, the pipeline, alignment, and Wav2Lip are untouched. It is selected by `TTS_PROVIDER=voice_engine`. The default stays `indic_tts`, and one env variable rolls back.

```
voice_engine/
  voice_config.py        # settings (env + defaults), model paths, device policy
  voice_registry.py      # named-speaker catalogue per language/gender (extends, not replaces, services/tts/voice_registry.py)
  voice_generator.py     # BaseTTSProvider adapter: routing, fallback chain, telemetry
  inference/
    parler_engine.py     # Tier A: description-conditioned neural TTS
    indicf5_engine.py    # Tier B: reference-conditioned (cloning), consent-gated
    edge_engine.py       # Tier C: wraps existing Edge/gTTS path unchanged (fallback)
  preprocessing/
    text_normalizer.py   # numbers, abbreviations, English words in Devanagari/Kannada script, punctuation→pause hints
    reference_selector.py# pick clean 3–10 s reference clip per speaker (reuse voice_profile_service quality metrics)
    prosody_planner.py   # emotion/rate/pitch/pause plan per segment → engine-specific controls
  evaluation/
    metrics.py           # objective A/B harness (see §7)
  speaker_profiles/      # persisted per-job references (reuse speaker_voice_profiles/)
  training/              # NOT created now; only if a later phase needs fine-tuning
  datasets/              # NOT created now; documented in §5
```
I will adapt this to the existing tree. For example, I will reuse `services/voice_cloning/*` and `services/tts/voice_registry.py` rather than duplicating them.

### 4.2 Engine tiers (graceful fallback chain)

| Tier | Engine | Why | Main risks |
|---|---|---|---|
| **A (primary, local GPU)** | **AI4Bharat Indic Parler-TTS** | Per web search: Apache 2.0 licence, Hindi and Kannada supported, voice is steered by a text description (gender, pitch, speaking rate, emotion, recording quality), and it ships named speakers. This addresses 3.3 and 3.5 directly and runs offline. | Autoregressive, so speed on an RTX 3050 6 GB is **unknown** and must be benchmarked. It targets a newer `transformers` than the `5.17.0` installed (unverified compatibility), so it may need an isolated environment. Expect several GB of download. |
| **B (optional, preserves speaker identity)** | **IndicF5** (zero-shot, reference-conditioned) | Code, `f5_tts`, and `vocos` are already present. Reference clip plus its transcript gives timbre-preserving dubbing. F5 natively supports a target duration, which could remove most phase-vocoder stretching (3.1). | **Gated model**, so it needs your HF token and accepted terms. **Licence is ambiguous:** the provider code says "Research & Evaluation (Commercial with Permission)", while a web summary says MIT. Check the model card before any commercial use. The reference is English speech used to speak Hindi or Kannada (cross-lingual), and quality there is unverified. Cloning needs consent, which `VoiceConsentRequiredError` already enforces. |
| **C (fallback)** | Existing Edge-TTS then gTTS, unchanged | Keeps current behaviour and online fallback. | As in 3.7 and 3.8. I would make fallback keep voice consistency per speaker where possible. |

**Not recommended:** XTTS-v2 as a primary engine (no Kannada; the Coqui licence restricts commercial use; the package is not installed) and gTTS as a primary engine.

### 4.3 Audio-chain fixes that do not depend on the model
These are the cheapest wins and are flag-gated:
1. **Keep synthesis at its native 24 kHz** through assembly and mux, and downsample only copies used for ASR and VAD (3.2).
2. **Stop relying on the phase vocoder.** Prefer (a) native duration or rate control in the engine, (b) length-aware translation shortening before TTS, and (c) a higher-quality time-scale method for small residuals only. Target: well under 5% typical stretch, versus 90.5% ≥5% today (3.1, 3.9).
3. **Replace the pitch-shift-tail trick** with engine-native question intonation (3.4).
4. **Remove the 3-slots-to-1-voice mapping** so same-gender speakers get distinct named voices (3.5).

## 5. Required datasets and model dependencies

**Training from scratch is not recommended.** It would need hundreds of hours of clean Hindi and Kannada speech and is unrealistic on a 6 GB laptop GPU. The plan is **zero training**: use pretrained models, plus reference conditioning from the speaker's own clip.

| Need | Source | Note |
|---|---|---|
| Pretrained TTS weights | `ai4bharat/indic-parler-tts` (Tier A); `ai4bharat/IndicF5` (Tier B, gated) | Download sizes and VRAM are not measured yet, so they will be recorded in Phase 0. Free disk is 14.5 GB, so I will check before downloading. |
| Speaker reference audio | The uploaded video itself (3–10 s clean single-speaker clip per speaker) | No external dataset. Quality gating already exists (`active_speech ≥1.0 s`, `SNR ≥ 8 dB`). |
| Evaluation material | Existing `test_videos/` and `evaluation_dataset/`, plus a small held-out Hindi and Kannada sentence set | For A/B tests. |
| Optional later fine-tuning data | IndicTTS (IIT Madras), Rasa, IndicVoices-R (the sources IndicF5 reports training on, per the web search) | Only if Phase 3 shows a clear need. Each dataset's licence must be checked first. |
| New Python packages | `parler-tts` (Tier A); evaluation helpers (a speaker-embedding model, a MOS-style predictor, Whisper round-trip WER) | **Compatibility with `transformers 5.17.0` and `torch 2.6.0+cu124` is unverified.** The safe path is a separate venv and a worker subprocess, so NLLB, Faster-Whisper, and Wav2Lip dependencies cannot regress. |
| Already installed | `torch 2.6.0+cu124`, `f5_tts` (editable, `temp/IndicF5_repo`), `vocos`, `librosa 1.0.0`, `soundfile`, `edge-tts` | – |
| Not installed | Coqui `TTS`, `resemblyzer`, `speechbrain`, `pyworld`, `pyrubberband`, `noisereduce` | Only add what a phase needs. |

**VRAM budget.** The pipeline already offloads the translator before TTS (`dubbing_pipeline.py:1113`) and peaked at about 2.5 GB in the Prompt 5 runs, so roughly 3.5 GB or more of the 6 GB GPU should be free during Stage 7. Whether Parler or IndicF5 fits and runs fast enough is **unmeasured** and is the first gate.

## 6. Files that would be modified (minimal), versus new

**New (no existing behaviour changes):** `voice_engine/**` and `tests/test_voice_engine_*.py`.

**Small edits to existing files, each gated by a flag or backward compatible:**

| File | Change | Risk |
|---|---|---|
| `services/tts/factory.py` | Import and register `"voice_engine"` | Very low |
| `config.py`, `.env.example` | Add `VOICE_ENGINE_*` settings (defaults leave current behaviour) | Very low |
| `services/tts_service.py` / pipeline call site (`dubbing_pipeline.py` ~1049–1131) | Possibly pass `reference_audio`, `reference_text`, and `emotion` inside the existing `voice_config` dict. I will confirm whether this is already forwarded before editing. | Low |
| `services/tts/duration_controller.py` | Add an opt-in higher-quality path; the default is unchanged | Low–medium |
| `services/audio_assembly_service.py` | Opt-in native-sample-rate path (Phase 1) | Medium (touches timing); only behind a flag |
| `services/tts/providers/edge_provider.py` | Distinct voice per slot where Edge offers more than one voice per language and gender; otherwise leave | Low |

**Not touched:** upload/auth/database, Faster-Whisper, NLLB, diarization, VAD, TimingAligner, Wav2Lip, global timeline, and the web UI.

## 7. Safe implementation plan (with gates and rollback)

Backups go to the scratch dir before any edit, as in earlier prompts. Every phase is flag-gated and reversible by setting `TTS_PROVIDER=indic_tts`.

| Phase | Work | Gate to continue |
|---|---|---|
| **0. Baseline and measurement** (no code change to the pipeline) | Build `voice_engine/evaluation`: render a fixed Hindi and Kannada sentence set and 2 real clips with the **current** engine. Record objective metrics (stretch ratio, F0 mean and std, spectral bandwidth, Whisper round-trip WER, speaker-embedding similarity, MOS-style predictor) and produce paired audio for **you to listen to**. Measure candidate model size, VRAM, and real-time factor. | Baseline saved; model fits and runs acceptably. |
| **1. Audio-chain quick wins** | Native-rate path, better stretch handling, and removal of the pitch-shift hack. Gated. Re-run the Phase 0 metrics. | Metrics improve and no timing regression (A/V drift stays within the existing ~25 ms bound; Prompt 5 tests stay green). |
| **2. `voice_engine` skeleton + Tier A** | Provider adapter, registry, text normaliser, prosody planner, Parler engine, fallback chain, telemetry. Isolated environment or worker if the dependency check demands it. | Unit tests pass; side-by-side listening test beats baseline; speed within budget for a 25-minute video. |
| **3. Tier B (optional)** | Reference selection, consent gate, IndicF5 engine, native duration control. Only if you have the HF token and the licence is acceptable. | Cross-lingual quality is acceptable on real clips. |
| **4. Evaluation and rollout** | Full regression suite (the existing 72-test core set plus new tests), long-video run (≥10 min) for stability and VRAM, then a decision on making `voice_engine` the default. | All tests green; no VRAM regression; your listening approval. |

**Honest expectations.** I will not claim "human-level" or a fixed accuracy. Success is defined by the Phase 0 metrics plus your listening judgement. Parler's speed on this GPU and cross-lingual cloning quality are real unknowns that Phase 0 and Phase 3 resolve.

## 8. Decisions needed before I start

1. **Primary engine:** Indic Parler-TTS (named expressive voices, Apache 2.0) first, with IndicF5 cloning optional later? Or the reverse?
2. **Voice cloning:** Do you want the dub to keep each speaker's own timbre (needs IndicF5, HF token, and a licence check), or consistent named voices?
3. **Offline versus online:** Must the system run fully offline, or is Edge as a fallback acceptable?
4. **Use context:** Academic (KSCST) only, or possible commercial use? This changes the licence choices, including Wav2Lip, which is already research-licensed.
5. **Environment:** May I create a separate virtual environment and worker process for the new model, to protect your working dependencies?
6. **Downloads:** Is it fine to download model weights (several GB; free disk is 14.5 GB)?

*No changes will be made until you approve.*
