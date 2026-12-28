# SECTION 1: TTS PIPELINE FORENSIC AUDIT REPORT

**Project:** DubSync AI  
**Audit Date:** October 4, 2026  
**Scope:** Forensic evaluation of the existing Text-to-Speech (TTS), Voice Cloning, Diarization, Speaker Voice Registry, Audio Assembly, and Timing subsystems.

---

## 1. Executive Summary

A comprehensive architectural and forensic audit was conducted on the speech synthesis, diarization, speaker voice assignment, and audio assembly modules in DubSync AI. The investigation analyzed the active code paths in:
- `services/tts_service.py`
- `services/indic_tts_service.py` & `services/tts/indic_tts_service.py`
- `services/tts/providers/indicf5_provider.py`
- `services/tts/providers/gtts_provider.py`
- `services/tts/voice_registry.py`
- `services/tts/speaker_voice_registry.py`
- `services/voice_cloning/voice_clone_registry.py`
- `services/voice_cloning/voice_profile_service.py`
- `services/speaker_classifier.py`
- `services/diarization_service.py`
- `services/audio_assembly_service.py`
- `services/timing_aligner.py`
- `services/dubbing_pipeline.py`

---

## 2. Detailed Audit Findings

### 2.1 Active TTS Model & Fallback Architecture
- **Primary Model Target:** `IndicF5TTSProvider` (`ai4bharat/IndicF5`) and `IndicTTSService` (`AI4Bharat Indic-TTS / FastPitch-HiFiGAN Hybrid`).
- **Gated Repo Reality:** `ai4bharat/IndicF5` is a gated Hugging Face repository requiring authenticated authorization tokens. When gated access is not present, `IndicF5TTSProvider` triggers explicit fallback to `GTTSProvider`.
- **Active Synthesis Fallback:** `GTTSProvider` (Google Translate TTS) coupled with `librosa` DSP processing (silence trimming, 16kHz mono 16-bit PCM resampling, and bounded duration stretching).
- **Secondary Multi-Speaker Engine:** `IndicTTSService` provides pitch-shifted acoustic synthesis (`hi_female_01`, `hi_female_02`, `hi_male_01`, `hi_male_02`, `kn_female_01`, `kn_female_02`, `kn_male_01`, `kn_male_02`).

### 2.2 Multi-Voice & Speaker Routing
- **Multiple Voice Generation:** Distinct target voices exist in `VoiceRegistry` for Hindi (`hi`) and Kannada (`kn`), with customized pitch offsets (e.g., `hi_female_01` at +0.0 semitones vs `hi_female_02` at +1.5 semitones; `hi_male_01` at +0.0 vs `hi_male_02` at -2.0 semitones).
- **Voice Assignment Scope:** Utterance-level voice assignment is routed per detected `speaker_id` through `VoiceRegistry.assign_voice()` and `VoiceCloneRegistry`.
- **Acoustic Routing vs Visual Gender:** Speaker gender is classified strictly from acoustic F0 (fundamental frequency) and spectral centroid formants in `services/speaker_classifier.py` (`MALE_F0_THRESHOLD = 155.0 Hz`, `FEMALE_F0_THRESHOLD = 175.0 Hz`). Visual face appearance is **never** used to determine vocal gender.

### 2.3 Speaker Diarization & Identity Persistence
- **Diarization Engine:** GPU-first `pyannote.audio` neural pipeline with standalone local acoustic clustering fallback (MFCCs + Delta-MFCCs + Spectral Centroid + Agglomerative Cosine Clustering).
- **Utterance Speaker Tagging:** Every ASR segment is mapped to its highest temporal-overlap diarization turn, ensuring deterministic speaker assignment (`SPEAKER_00`, `SPEAKER_01`, etc.).
- **Global Segment Continuity:** Speaker identities and voice profiles are registered in `VoiceCloneRegistry` keyed by `(job_id, speaker_id)` and persisted across 10-minute video partitions via `GlobalTimelineService`.

### 2.4 Granularity & Rhythm
- **Generation Granularity:** Synthesis is performed at the **utterance level** (segment-by-segment matching ASR speech boundaries). Full-audio monolithic generation is avoided.
- **Pause Preservation:** Natural pauses and speech cadence are preserved on a master audio canvas matching the original video duration. Segments are placed at `adjusted_start` rather than sequentially concatenated.
- **Duration Adjustment:** Handled by `TimingAlignerService` using cadence-preserving pause absorption followed by bounded tempo scaling.

### 2.5 Emotion & Background Audio State
- **Emotion Extraction:** Previously unintegrated. No acoustic emotion classifier was present to tag utterances with emotional states (`neutral`, `happy`, `sad`, `angry`, `fear`, `surprise`, `calm`).
- **Background Sound Preservation:** Previously, dubbed speech was placed onto a silent canvas (`np.zeros(canvas_samples)`). The original background audio bed (ambient SFX, room tone, music) was discarded.
- **Audio Ducking:** Previously absent because background audio was not preserved.

---

## 3. Forensic Matrix Summary

| Inspection Parameter | Current Baseline Status | Section 1 Upgrade Action |
| :--- | :--- | :--- |
| **TTS Engine Used** | `GTTSProvider` + Librosa DSP / `IndicTTSService` | Upgrade with modular multi-voice & emotion styling |
| **Fallback Mechanism** | `gtts_fallback` with 16kHz mono normalization | Keep stable robust fallback |
| **Multi-Speaker Voices** | Distinct pitch/timbre profiles per gender & speaker | Connect to unified `SpeakerVoiceRegistry` |
| **Voice Assignment Source** | Purely acoustic (F0 + spectral centroid) | Preserve strictly acoustic routing (no visual bias) |
| **Voice Identity Survival** | Persisted via `VoiceCloneRegistry` & `GlobalTimeline` | Ensure persistent registry across video chunks |
| **Synthesis Granularity** | Utterance-level (per ASR segment) | Retain utterance-level with enhanced metadata |
| **Pause Preservation** | Zero-drift master canvas placement | Retain & optimize boundary crossfading |
| **Emotion Analysis** | Not implemented | Implement modular acoustic `EmotionService` |
| **Background Audio Bed** | Replaced with silence | Implement ambient bed preservation & vocal notch |
| **Audio Ducking** | Not implemented | Implement dynamic speech-aware ducking (-6 to -12 dB) |

---

## 4. Conclusion & Next Implementation Steps
The DubSync AI pipeline has solid foundations for ASR, diarization, pause-aware alignment, and video partitioning. Upgrading Section 1 requires:
1. Creating `services/voice_cloning/speaker_voice_registry.py` for persistent acoustic speaker tracking.
2. Creating `services/emotion_service.py` for modular acoustic emotion tagging.
3. Upgrading `services/audio_assembly_service.py` to extract, duck, and mix original background audio.
4. Validating on real two-person video (`test_videos/two_person_test.mp4`) for Hindi and Kannada.
