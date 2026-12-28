# PHASE 1: DubSync AI Voice Engine — Deep Technical Audit & Architecture Specification

**Project:** DubSync AI — Lip-Sync Oriented Automatic Video Dubbing System with Pause Alignment  
**Phase:** Phase 1 (READ-ONLY Audit & Architecture Design — zero application source files modified, zero new weights downloaded, zero pipeline integration performed)  
**Target Languages:** Hindi (`hi`, Devanagari) and Kannada (`kn`, Kannada script)  
**Hardware Baseline:** Windows 11, Intel Core i5-class (8P / 12L cores), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (6,144 MiB VRAM, CC 8.6, Driver 591.74), Python 3.12.9, C: free disk **9.38 GiB**  
**Isolated Voice Environment:** `C:\Users\User\dubsync_voice\venv` (9.40 GiB incl. `ai4bharat/indic-parler-tts` weights + Phase 0 WAVs)  
**Evidence Base:**
- Actual DubSync AI source files inspected (read-only)
- [PHASE0_TTS_MEASUREMENT_AND_COMPARISON_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PHASE0_TTS_MEASUREMENT_AND_COMPARISON_REPORT.md)
- Phase 0 result JSONs under `voice_engine/phase0/results/` (222 Indic Parler-TTS clips + 160 existing baseline clips)
- `logs/dubsync.log` runtime telemetry

> **Honesty & Scope Statement:** This document specifies an engineering architecture aimed at improving naturalness, expressiveness, speaker consistency, and timing alignment toward commercial OTT-dubbing standards. **It does not claim 100% human realism or guaranteed OTT quality.** Automated acoustic/ASR metrics are used strictly as regression and diagnostic proxies; human listening evaluation by native Hindi and Kannada raters (Section 11) is the sole valid gate for naturalness.

---

## 1. Existing System Audit

### 1.1 Active End-to-End Voice & Audio Chain (Verified from Source)

| Pipeline Stage | Actual Implementation | Sample Rate | Device / Location | Key Observed Constraint |
|---|---|---|---|---|
| **ASR** | `faster-whisper` | 16 kHz mono | Local GPU (CUDA) | No downstream number/date verbalization contract |
| **Diarization** | `services/diarization_service.py` (`SpeakerDiarizationService`) | 16 kHz mono | **CPU fallback** (`vocal_band_acoustic_clustering`) | `pyannote.audio` not installed and `HF_TOKEN` not set in app `.env` (token exists only at `~/.cache/huggingface/token`). Acoustic MFCC[1:20]+Delta+Spectral+log-F0 clustering, `max_speakers=6` |
| **Speaker Classification** | `services/speaker_classifier.py` (`SpeakerClassifierService`) | 16 kHz mono | CPU DSP (`librosa`) | `MALE_F0_THRESHOLD=155.0`, `FEMALE_F0_THRESHOLD=175.0`, `MIN_CONFIDENCE_THRESHOLD=0.60`. Samples up to 12 longest segments (≤ 45 s active speech) on long videos |
| **Emotion Detection** | `services/emotion_service.py` (`EmotionService`) | 16 kHz mono | CPU heuristics (`librosa`) | 7 classes (`neutral/happy/sad/angry/fear/surprise/calm`). Uses raw unnormalized `rms`, raw **`pitch_std` in Hz** (not semitones), hardcoded `speech_rate_sps=3.5`, no turn smoothing |
| **Translation** | `services/translator_service.py` (`TranslatorService`) | Text | Local GPU (`fp16`, offloaded before TTS) | `facebook/nllb-200-distilled-600M`, `num_beams=2`, `max_length=256`. **No target-duration / syllable / character-budget control** |
| **Voice Registry** | `services/tts/voice_registry.py` (`VoiceRegistry`) | Metadata | In-memory | 3 male + 3 female slots per language (12 total). All 3 slots per gender route to the **same Edge neural voice** in `edge_provider.py` |
| **TTS Synthesis** | `services/indic_tts_service.py` (`IndicTTSService`) + `services/tts/providers/edge_provider.py` | **16 kHz mono** | **Cloud** (`edge-tts` → `gTTS` fallback) | Docstring references FastPitch/HiFi-GAN, but zero local neural TTS weights are loaded. `emotion` is a `±0.6 dB` volume multiplier (`*1.07` / `*0.93`) |
| **Duration Control** | `services/tts/duration_controller.py` (`DurationController`) | **16 kHz mono** | CPU (`librosa`) | `MIN_RATE=0.85`, `MAX_RATE=1.15`; compresses internal pauses (`max=0.12s → 0.04s`, `top_db=30.0`); phase vocoder with broken redundant fallback to linear `np.interp` |
| **Pause Alignment** | `services/timing_aligner.py` (`TimingAlignerService`) | **16 kHz mono** | CPU (`webrtcvad` + `librosa` / `ffmpeg atempo`) | `max_pause_absorption=0.70`, `min_preserved_pause=0.15s`, `0.85×–1.15×` tempo clamp |
| **Audio Assembly** | `services/audio_assembly_service.py` (`AudioAssemblyService`) | **16 kHz mono** | CPU (`numpy` / `librosa` / `fft`) | Hardcodes `16 kHz` mono 16-bit PCM; brick-wall `0.0` FFT notch `85–4,200 Hz` for background suppression; flat `target_segment_rms=0.12`; can invoke `librosa.effects.time_stretch` again (up to `1.22×`) |
| **Lip-Sync & Final Mux** | `services/lipsync_service.py` (`Wav2Lip` + `FFmpegRawVideoWriter`) | **16 kHz mel** → **`48 kHz` AAC mux** | Local GPU (CUDA) + FFmpeg | `compute_wav2lip_mel(audio_path, sample_rate=16000)` (line 1592) already resamples internally; `FFmpegRawVideoWriter` (line 107) upsamples the 16 kHz WAV back to `-ar 48000` AAC `160k` |

### 1.2 Verified Software & Asset Discrepancies
1. **Default TTS provider naming mismatch:** `TTS_PROVIDER=indic_tts` routes to `IndicTTSService` (`services/indic_tts_service.py:39`), whose docstring claims *AI4Bharat Indic-TTS / FastPitch / HiFi-GAN*, whereas actual synthesis runs cloud `edge-tts` (`hi-IN-MadhurNeural`, `hi-IN-SwaraNeural`, `kn-IN-GaganNeural`, `kn-IN-SapnaNeural`) with `gTTS` fallback (`services/tts/providers/edge_provider.py:42-70`).
2. **Stale fallback logging bug:** `services/indic_tts_service.py:359,569` logs `provider voice: <edge_voice>` even when `gTTS` fallback executed (`real_provider` is the authoritative indicator). In `logs/dubsync.log`, **158** Edge→gTTS fallbacks occurred (135 host-connection errors).
3. **Zero text normalization module:** Codebase search across `services/*.py`, `services/tts/*.py`, and `utils/*.py` confirms **no number/date/currency/acronym/transliteration verbalizer**. Only user glossary substitution (`custom_dictionary_service.py`) and conversational English preprocessing (`translator_service.py:_preprocess_conversational_text`) exist.
4. **Triple time-stretch hazard:** Audio can be phase-vocoded in `DurationController`, flagged for tempo change again in `TimingAlignerService`, and stretched again inside `AudioAssemblyService` (lines 500–507 & 555–565).
5. **Editable `IndicF5` present but unused:** `f5_tts 0.1.0` is installed in the app `.venv` from `temp/IndicF5_repo` (`target_sample_rate=24000`, `nfe_step=32`, `chunk_text(max_chars=135)`), while `ai4bharat/IndicF5` weights (1.31 GiB, MIT license, `gated: auto`, HTTP 200 verified) are **not downloaded yet**.

---

## 2. Root-Cause Analysis (Answering All 9 Audit Questions)

### Q1. Why does Parler-TTS still produce unnatural or unsuitable output in particular cases?
Measured across **222/222** `bf16` offline clips (`44.1 kHz`, 0 clipped, 0 OOM):
1. **Per-speaker dead-air padding varies dramatically:**
   - **HI `Divya` (F, model-card default):** `lead_sil = 1.32 s`, `trail_sil = 0.50 s` (**1.82 s average dead air** in `profiles`; `1.05 s + 0.50 s = 1.55 s` in `rates`; worst clip `natural_seg09_medium.wav` had `lead=1.78 s, trail=0.76 s` on a `4.76 s` output). This also destroyed HI rate-prompt monotonicity (`2/12` monotonic, `fast/slow=0.975`), whereas **KN `Anu`** (`0.00 s` dead air) achieved **`12/12` strictly monotonic (`6.81 → 6.37 → 5.54 s`, `fast/slow=0.814`)**.
   - **KN `Vidya` (F):** `lead_sil = 0.91 s`, `trail_sil = 0.28 s` (`mean dur = 5.76 s` vs `3.85–3.92 s` for `Anu`, `Suresh`, `Chetan`).
   - By contrast, **HI `Aman` (`0.25/0.27 s`), HI `Rani` (`0.24/0.25 s`), KN `Anu` (`0.00/0.03 s`), and KN `Suresh` (`0.00/0.00 s`)** exhibit tight, broadcast-clean boundaries.
2. **Stochastic duration/silence drift on some speakers across seeds:** `parler_seeds_metrics.json` shows `Divya` seed durations `[4.76, 3.193, 3.657, 3.599]` (`sd = 0.67 s`, `lead = [1.78, 0.27, 0.41, 0.38]`) and `Vidya` `[5.375, 5.132, 5.991, 5.178]` (`sd = 0.40 s`), whereas `Aman` is `sd = 0.10 s` and `Rani` is `sd = 0.16 s`.
3. **Unverbalized numerals & loanwords:** `natural_seg20_long.wav` (`"तो, मैं 2013 से 2017 तक कॉलेज गया था..."`) yielded Whisper `small` CER **`0.500`** with completely garbled years (`"ताहिट्टीट सी तेस्वंप सी..."`).
4. **Short-utterance acoustic instability:** Short Devanagari phrases like `"नए नुस्खे बाहर."` (`CER = 0.500`) and `"ठंडी कॉफी पर अच्छा निर्णय।"` (`CER = 0.385`) suffered higher error rates than medium/long utterances (`CER med = 0.134`).
5. **Autoregressive prompt sensitivity:** Parler-TTS conditions identity, pitch, rate, and acoustic environment through a single free-text English prompt (`google/flan-t5-large`), leaving slight stochastic variation in timbre and recording proximity across long dialogues.

### Q2. Why does Kannada pause alignment remain problematic (`70.8%` overflow)?
**Empirical proof from Phase 0 `natural` clips (`parler_natural_metrics.json` + `existing_metrics.json` + `parler_natural_alignment.json`):**

| Language / Bucket | Avg Chars | Avg Slot (s) | **Required `slot_cps`** | Parler `active_cps` | Edge `active_cps` | Parler `nat/slot` | Parler Overflow | Edge Overflow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HI `long`** | 86.9 | 6.85 | **12.3** | 13.1 | 11.6 | 1.17× | 0/8 (`0.0%`) | 1/8 (`12.5%`) |
| **HI `medium`** | 50.2 | 3.55 | **14.4** | 13.9 | 12.4 | 1.53× | 0/8 (`0.0%`) | 2/8 (`25.0%`) |
| **HI `short`** | 22.6 | 1.25 | **18.4** | 14.6 | 11.9 | 2.62× | 1/8 (`12.5%`) | 5/8 (`62.5%`) |
| **KN `long`** | **122.6** | **6.00** | **21.0** | **13.5** | **13.1** | **1.67×** | **5/8 (`62.5%`, mean 3.04 s)** | **6/8 (`75.0%`, mean 1.74 s)** |
| **KN `medium`** | 56.6 | 3.37 | **18.1** | **12.4** | **13.5** | **1.46×** | **5/8 (`62.5%`, mean 1.17 s)** | **4/8 (`50.0%`)** |
| **KN `short`** | 30.9 | 1.57 | **19.4** | **11.9** | **11.6** | **1.62×** | **7/8 (`87.5%`, mean 0.71 s)** | **6/8 (`75.0%`)** |

**Root Cause:** Kannada overflow is **NOT** caused by Parler-TTS speaking slowly. Both Parler-TTS (`11.9–13.5 chars/s`) and Edge-TTS (`11.6–13.5 chars/s`) speak Kannada at essentially the **same natural rate**. The overflow occurs because **NLLB-200 produces agglutinative Kannada strings averaging 1.41× more characters on long turns (`122.6` vs `86.9`) for shorter slots (`6.00 s` vs `6.85 s`), forcing an unnaturally fast `18.1–21.0 chars/s` budget.** Notice `gTTS` overflowed **100%** on Kannada for the exact same reason. (Note: `parler_natural_alignment.json` also confirms `fit_errors=0` for Parler vs 2 linear-fallback bugs for Edge.)

### Q3. Do generated voices maintain consistent identities across long videos?
- **Existing Edge-TTS (`edge_provider.py`):** Same-gender speaker slots (`_01`, `_02`, `_03`) use the **same voice model** with only `±10–14 Hz` pitch and `±4%` rate shifts. Resemblyzer cosine distance confirms near-identical voices (`HI within_female = 0.089`, `01 vs 02 = 0.053`; `KN within_female = 0.167`). Worse, **158** logged Edge→gTTS fallbacks switched speaker timbre mid-video whenever Edge timed out.
- **Indic Parler-TTS:** Named speakers are **genuinely distinct** (`HI diff_speaker_same_gender = 0.235`, `KN = 0.230`, vs `same_speaker_diff_style = 0.079` HI / `0.056` KN). However, **HI `Divya` (`161.3 Hz`, range `144–198 Hz`)** and **KN `Suresh` (`162.8 Hz`, range `131–184 Hz`)** straddle `SpeakerClassifierService`'s `155–175 Hz` gender boundary, and **fixed seed + canonical prompt locking** is mandatory to prevent turn-to-turn timbre drift.

### Q4. Do emotion and speaking style remain consistent across dialogue segments?
- **No.** `services/emotion_service.py:130-169` classifies each turn independently using raw unnormalized `rms` (`> 0.12`, `< 0.035`) and **raw `pitch_std` in Hz** (line 122–123):
  - High-F0 female speakers naturally produce higher `pitch_std` in Hz for the **same semitone expressiveness**, biasing the heuristic toward `happy`/`surprise` on females and `calm`/`sad` on males.
  - `speech_rate_sps` is hardcoded to `3.5` (line 178) — never measured.
  - Zero temporal smoothing across adjacent turns of the same speaker causes noisy emotion flipping on short phrases.
- Downstream, `IndicTTSService` ignores emotion semantics and applies only a **`±0.6 dB` volume multiplier** (`*1.07` / `*0.93`).
- In Parler-TTS, **style steering works measurably** in Phase 0: `calm < neutral < warm < energetic` monotonically lowers duration and raises pitch std (HI: `4.27 s / 3.73 st` → `3.80 s / 5.15 st`; KN: `4.70 s / 3.45 st` → `3.93 s / 4.10 st`).

### Q5. Are text normalization and pronunciation correction sufficient?
- **No.** There is **no Indic Text Normalizer (ITN)** for digits, years (`2013–2017`), decimals, currencies (`₹500`, `$10`), percentages, dates, times, acronyms (`AI`, `API`, `URL`), or English loanwords inside Devanagari/Kannada text.
- User glossary (`custom_dictionary_service.py`) handles static word overrides only.
- Evaluation scorer caveat: `faster-whisper small` transliterates Kannada audio to Devanagari and hallucinates on longer clips (`CER ~1.00–1.33` across **all** engines) — unsuitable as a Kannada pronunciation gate.

### Q6. Are silence padding, breathing, pitch, loudness, and speaking rate handled correctly?
- **Silence padding:** Not trimmed **before** timing/rate planning. In Parler HI, `1.05–1.82 s` of dead air triggers unnecessary speeding up and false duration failures.
- **Breathing & room tone:** `_compress_internal_pauses()` (`duration_controller.py:39-75`) replaces internal pauses `> 0.12 s` with **hard digital zeros (`0.04 s`)**, producing audible dead-air dropouts and unnatural clipped breaths.
- **Loudness:** `AudioAssemblyService` (line 486, 526–532) forces **every segment** to `target_segment_rms = 0.12` (gain clamped `[0.55, 2.2]`), **flattening intentional emotional dynamics** (soft/sad vs emphatic/angry). No true-peak LUFS normalization (`-16 LUFS` / `-14 LUFS` with `-1.5 dBTP` ceiling) is used.
- **Pitch:** `edge_provider.py` shifts pitch via `±10–14 Hz` / `±0.75 st` on a single voice, and `IndicTTSService` splices `+0.4 st` `pitch_shift` onto the final 25% of questions — an audible discontinuity.
- **Background vocal suppression:** `AudioAssemblyService:336-339` applies a **brick-wall `0.0` FFT notch across `85–4,200 Hz`**, creating hollow/ringing spectral artifacts around music and ambient beds (no neural stem separation such as Demucs/MDX-Net yet).

### Q7. Do audio resampling and time stretching reduce speech quality?
- **Yes — significantly.**
  - **Downsampling loss:** Everything is forced to **`16,000 Hz`** (Nyquist `8 kHz`), stripping `8–22.05 kHz` air/sibilants from Parler-TTS (`rolloff95 = 16,819 Hz` HI, `e>8k = 0.613%` HI / `0.437%` KN) and `8–12 kHz` from IndicF5 (`24 kHz`), then `FFmpegRawVideoWriter` (`lipsync_service.py:107`) **upsamples back to `48,000 Hz`**.
  - **Phase-vocoder degradation:** In Phase 0, running `DurationController` on Edge-TTS HI **collapsed dynamic range `49.1 → 18.5 dB` (`-30.6 dB`)** and increased Whisper `small` **CER median `0.121 → 0.316` (2.6× worse)**; KN `DR` collapsed **`35.1 → 16.4 dB`**. In `logs/dubsync.log`, `62.1%` of 1,436 lines hit the `+15%` stretch ceiling and `90.5%` were stretched `≥ 5%`.

### Q8. Does the existing duration controller create distorted speech?
- **Yes.** Verified at `services/tts/duration_controller.py:149-165`:
  1. `librosa.effects.time_stretch(y_work, rate=clamped_rate)` failed on ~2.2 s Kannada clips (`34,816` & `35,200` samples) with `t_out values must be in the range [0, D.shape[-1])`.
  2. Its fallback calls `librosa.stft` + `librosa.phase_vocoder` (the exact same failing path in `librosa 1.0`), causing it to fall through to **pitch-distorting linear `np.interp` time-scale resampling** (chipmunk/slow-motion pitch shift!).
  3. Downstream `AudioAssemblyService` can invoke `librosa.effects.time_stretch` a **2nd** (`line 502`) and **3rd** (`line 559`, up to `1.22×`) time.

### Q9. Can speaker diarization and voice assignment preserve identity throughout a 10–25 min video?
- **Partially today; fragile on long/noisy videos.**
  - Persistent registries (`speaker_voice_registry`, `voice_clone_registry`) prevent **registry-level** reassignment once a `SPEAKER_XX` ID is locked.
  - **Upstream risk:** Because `pyannote.audio` is missing and `HF_TOKEN` is unset in app `.env`, `SpeakerDiarizationService` uses CPU MFCC/spectral clustering (`max_speakers=6`, `p90_dist < 0.025`, `min_sep = 0.006`). Across 10–25 min videos with background music changes, yelling, or whispers, MFCC clustering cannot reliably separate same-gender speakers and can split one speaker into two `SPEAKER_XX` IDs or collapse two speakers into one.

---

## 3. Model Comparison Matrix (Hindi & Kannada, RTX 3050 6 GB)

| Model / Engine | Languages (HI / KN) | Native SR | Params / Weight Size | Est. Peak VRAM (Inference) | Expressiveness & Control | Voice Cloning / Multi-Speaker | License (Model Weights) | Local Offline? | Fit on RTX 3050 6 GB |
|---|---|---|---|---|---|---|---|---|---|
| **`ai4bharat/indic-parler-tts`** *(Already downloaded)* | **Yes / Yes** (21+ langs) | **44.1 kHz** | 937.8 M (`3.50 GiB` safetensors) | **2.28–2.79 GiB** (`bf16`, measured) | Text prompt (emotion, pitch, rate, ambience); KN officially emotion-tuned | **69 named speakers** across 18 langs (4 HI, 4 KN recommended); zero-shot cloning: **No** | **Apache-2.0** (HF `gated: auto`) | **Yes** | **Verified YES** (`RTF ≈ 2.9–3.1×`) |
| **`ai4bharat/IndicF5`** *(HF access granted, not yet downloaded)* | **Yes / Yes** (11 Indian langs) | **24 kHz** | ~336 M (`1.31 GiB` est.) | ~2.0–3.2 GiB (`fp16` est., **unmeasured on this GPU**) | Prosody inherited from **reference audio**; supports `speed` & `fix_duration` | **Zero-shot reference cloning** from any authorized clean 5–12 s clip | **MIT** (HF `gated: auto`; verify dataset provenance separately) | **Yes** | **Likely YES** (must benchmark Phase 2 before adoption) |
| **`kenpath/svara-tts-v1`** *(Orpheus-based)* | **Yes / Yes** (19 Indian langs + EN) | 24 kHz | ~3.0–3.3 B | ~7.0 GiB FP16 (**exceeds 6 GB!**); GGUF/4-bit possible with quality/speed risk | Inline emotion tags (`<happy>`, `<sad>`, `<whispering>`, `<angry>`, `<laugh>`) | Zero-shot cloning; LoRA-friendly | **Apache-2.0** | Yes (quantized) | **Marginal / Risky** in 6 GB without quantization; evaluate only as R&D |
| **`CosyVoice 2`** (FunAudioLLM) | Multilingual; **HI/KN native quality unverified** | 24 kHz | ~0.5 B LLM + flow-matching | ~3–5 GiB (est.) | High prosody/streaming (~150 ms) | Zero-shot cross-lingual | Apache-2.0 (verify repo release) | Yes | Secondary R&D (weak Indic benchmark coverage vs AI4Bharat) |
| **`Orpheus-3B`** / community HI fine-tunes | EN + community HI; **no verified KN** | 24 kHz | 3 B | ~6–7 GiB FP16 (4-bit needed) | High emotion tags | Prompt/clone | Apache-2.0 (varies by fine-tune) | Yes | **Not recommended** (no reliable KN) |
| **`Chatterbox`** (Resemble AI) | Multilingual; **limited native KN dialect** | 24 kHz | ~0.5 B | ~3–4 GiB (est.) | Emotion exaggeration slider | Zero-shot | MIT | Yes | **Not recommended** for primary KN |
| **`Meta MMS-TTS`** (`hin`/`kan`) | Yes / Yes | 16 kHz | ~36 M each | < 0.5 GiB | Low (flat/robotic VITS) | 1 speaker per lang | **CC-BY-NC 4.0** (non-commercial) | Yes | Fits, **rejected on quality + license** |
| **Microsoft `edge-tts`** *(Current)* | Yes / Yes | 24 kHz (app saves 16 kHz) | Cloud | 0 GiB | Low (flat SSML rate/pitch only) | **2 voices/lang** (1M + 1F) | Cloud ToS (unofficial scrape client — **commercial risk**) | **No** | Fallback / Fast Preview only |
| **`gTTS`** *(Current fallback)* | Yes / Yes | 24 kHz (app saves 16 kHz) | Cloud | 0 GiB | Very low (robotic) | **1 voice/lang** | Cloud ToS (unofficial) | **No** | Emergency fallback only |
| **Sarvam AI `Bulbul`** *(Commercial API)* | **Yes / Yes** (+ Hinglish/Kanglish) | High | Cloud API | 0 GiB | Very high, sub-250 ms | Multiple commercial Indic voices | Commercial API (paid, TOS) | **No** | Optional **cloud premium tier**, NOT offline |

**Key Decision:** **AI4Bharat `Indic Parler-TTS` + `IndicF5`** is the strongest, license-clean (`Apache-2.0` + `MIT`), native HI+KN, 6 GB-feasible offline pairing. `Svara-TTS` (quantized GGUF) is worth watching as a future Phase 4+ challenger if 6 GB VRAM inference proves fast enough.

---

## 4. Recommended Hybrid Architecture

### 4.1 Evaluating Separation of Concerns (A–F)

| Layer | Can Be Independently Decoupled? | Recommended Mechanism | Coupling Caveat (Do Not Assume Free Independence) |
|---|---|---|---|
| **A. Speaker Identity & Vocal Traits** | **Partially** | **Primary:** `IndicF5` zero-shot conditioning from curated, consented 5–10 s reference wav bank **OR** `Indic Parler-TTS` locked named speaker + fixed seed | In **both** Parler-TTS and IndicF5, speaker timbre is **weakly entangled** with speaking style and prompt/reference recording acoustics. Test cross-emotion speaker similarity (Resemblyzer/ECAPA cosine) before mixing |
| **B. Pronunciation & Phonetics** | **Yes (Pre-TTS)** | Dedicated **`IndicTextNormalizer`** (numbers, years, currency, dates, acronyms, English loanword transliteration) + `custom_dictionary_service` glossary hook | Transliterating English technical terms into Devanagari/Kannada improves Parler & IndicF5 stability but can alter syllable count — measure timing **after** normalization |
| **C. Emotional Expression & Prosody** | **Partially** | **Path 1 (Indic Parler-TTS):** Controlled English style prompt templates (`neutral`, `warm`, `calm`, `energetic`, `serious`, `sad`, `excited`) with speaker-anchored pitch/rate tokens.<br>**Path 2 (IndicF5):** **Matched emotion reference clip** from the *same* authorized speaker | Changing Parler prompt wording can drift speaker F0/dead-air (`Divya` case); in IndicF5, using a happy reference clip from a *different* speaker changes identity — **same-speaker emotion bank required** |
| **D. Speaking-Rate & Duration Control** | **Yes (Multi-Stage)** | (1) Pre-TTS length-aware NLLB conciseness target; (2) Native Parler rate prompt (`fast`/`moderate`/`slow`) or IndicF5 `speed` / `fix_duration`; (3) Trailing/leading **silence trim BEFORE fit**; (4) **Single** high-quality WSOLA/`pyrubberband`/FFmpeg `atempo` pass (`0.88×–1.18×`) | **Never** stack 3 time-stretch passes. Test `IndicF5` `fix_duration` empirically in Phase 2 — extreme compression (`> 1.3×`) degrades vowel intelligibility regardless of engine |
| **E. Audio Enhancement & Mastering** | **Yes (Post-TTS)** | Operate internal pipeline at **native 24 kHz (IndicF5) or 44.1 kHz (Parler)** → export **48 kHz AAC** final mux; gentle high-pass (`70 Hz`), subtle de-esser, **emotion-preserving LUFS normalization** (`-16 LUFS` target, `-1.5 dBTP` ceiling, keeping sad/calm `-2 to -3 dB` softer than angry/excited), room-tone fill instead of digital zeros | Avoid heavy neural denoising on already-clean TTS output (can introduce metallic chirps). Wav2Lip continues reading a **temporary 16 kHz resampled copy** for mel extraction only |
| **F. Pause-Aware Synchronization** | **Yes (Timeline)** | Master canvas at **24/44.1 kHz** (not 16 kHz), pause absorption (`min_preserved_pause=0.12 s`), single-pass overlap protection, breath/room-tone crossfades (`15–25 ms` cosine), optional neural vocal separation (future Demucs/MDX-Net swap behind interface) | Global timeline remains anchored to original video timestamps; never shift later speakers backward or truncate active words |

### 4.2 High-Level Hybrid Architecture Diagram

```mermaid
flowchart TD
    IN["Translated Segments + Original Timestamps + Source Audio (16 kHz ref)"]
    DIAR["Neural Diarization (Optional: pyannote / ECAPA) + Turn-Smoothed Emotion (Semitones/LUFS)"]
    NORM["B. IndicTextNormalizer (HI/KN numbers, dates, acronyms, glossary)"]
    BUDGET["D1. Slot Budget Planner (chars/sec check; optional NLLB concise re-translate if >15.5 cps)"]
    ROUTE["Voice Engine Router (Persistent Isolated Worker Process: C:\\Users\\User\\dubsync_voice\\venv)"]
    
    PARLER["Engine 1: AI4Bharat Indic Parler-TTS (44.1 kHz, bf16, Named Speakers + Prompted Emotion/Rate)"]
    F5["Engine 2: AI4Bharat IndicF5 (24 kHz, fp16, Authorized Reference Bank + fix_duration)"]
    FB["Fallback Tier: Edge-TTS / gTTS (Same-Gender Consistent Fallback — Never Mixed Mid-Speaker)"]

    TRIM["C/D2. Silence Trimmer (Trim lead/trail dead air + keep 30ms breath guard)"]
    FIT["D3. Single-Pass Time-Fit (FFmpeg atempo / rubberband, 0.88x–1.18x, ZERO np.interp)"]
    MASTER["E. Mastering (24/44.1 kHz → 48 kHz; Emotion-Aware LUFS -16, -1.5 dBTP, Room Tone)"]
    CANVAS["F. Master Pause-Aware Canvas (Preserve original pauses & zero-drift timestamps)"]
    W2L["Wav2Lip (Reads temp 16 kHz mel copy) + FFmpeg Mux (Pristine 48 kHz AAC 192k)"]

    IN --> DIAR --> NORM --> BUDGET --> ROUTE
    ROUTE -->|"Primary Expressive / Styled"| PARLER
    ROUTE -->|"Cloned Identity / 20+ Voices / Precise fix_duration"| F5
    ROUTE -.->|"Offline/OOM/Timeout Emergency Only"| FB
    PARLER --> TRIM
    F5 --> TRIM
    FB --> TRIM
    TRIM --> FIT --> MASTER --> CANVAS --> W2L
```

### 4.3 Recommended Deployment Modes (User / System Selectable)
1. **Default High-Naturalness Mode (`hybrid_local`):** Persistent isolated worker serves **Indic Parler-TTS** for curated native speakers with controlled emotion prompts (or **IndicF5** for authorized 20+ reference voices once Phase 2 validates IndicF5 VRAM & MOS). Zero cloud dependency.
2. **Long-Video / Fast-Draft Mode (`edge_consistent`):** Cloud `edge-tts` with strict per-speaker provider locking (if Edge fails on 1 segment, retry before falling back — and log true `real_provider`). Useful when RTF `3×` is too slow for a 25-minute video on RTX 3050 (`~75 min` offline synthesis time).

---

## 5. 20+ Distinct Voice Profile System

> **Strict Identity Rule:** Multiple emotion presets (`calm`, `warm`, `energetic`) of the **same** speaker are **NOT** counted as distinct human identities. Every entry in the 20+ registry represents a **unique human vocal identity** verified by speaker-embedding cosine distance (`>= 0.16` pairwise same-gender distance in Resemblyzer/ECAPA).

### 5.1 Registry Schema (`voice_engine/voice_registry.json`)
Every speaker profile stores **all 11 required metadata fields**:
```json
{
  "speaker_id": "hi_f_ananya_01",
  "display_name": "Ananya (Warm Narrator)",
  "gender_presentation": "female",
  "supported_languages": ["hi"],
  "vocal_characteristics": {
    "timbre": "warm, clear, mid-bright",
    "age_band": "25-35",
    "style_archetype": "documentary_narrator"
  },
  "pitch_range_hz": { "mean": 218.0, "min": 168.0, "max": 253.0 },
  "default_speaking_rate": { "target_cps": 13.5, "parler_rate_token": "moderate", "f5_speed": 1.0 },
  "accent_and_pronunciation": { "region": "Standard Khari Boli", "script_mode": "devanagari_normalized" },
  "emotion_capabilities": ["neutral", "calm", "warm", "energetic", "serious", "sad"],
  "reference_recording": {
    "path": "voice_engine/speaker_profiles/hi/hi_f_ananya_01/neutral.wav",
    "transcript": "...",
    "duration_s": 7.4,
    "sample_rate": 24000,
    "emotion_variants": { "happy": "...", "sad": "...", "serious": "..." }
  },
  "model_and_config": {
    "engine": "indic_parler_tts",
    "native_speaker_name": "Rani",
    "locked_seed": 42,
    "base_prompt_template": "Rani speaks with a clear, {style} voice at a {rate} pace, recorded close to the microphone with no background noise.",
    "lead_trim_threshold_db": -38.0
  },
  "consent_and_licensing": {
    "source_type": "ai4bharat_pretrained_speaker",
    "license": "Apache-2.0",
    "commercial_permitted": true,
    "consent_verified": true,
    "consent_record_id": "model-card-indic-parler-v1",
    "attribution": "AI4Bharat Indic Parler-TTS"
  }
}
```

### 5.2 Honest Path to 20+ Distinct Human Voices (10+ HI, 10+ KN)

| Tier | Hindi Distinct Identities | Kannada Distinct Identities | Total | Evidence / Status |
|---|---|---|---|---|
| **Tier 1 — Native Verified Parler-TTS Speakers** *(Phase 0 verified)* | **4:** `Aman` (M, 126.7 Hz, best HI stability), `Rohit` (M, 152.9 Hz), `Rani` (F, 218.3 Hz, tight boundaries), `Divya` (F, 161.3 Hz — *requires mandatory silence trim + F0 override*) | **4:** `Anu` (F, 239.2 Hz, 0.00 s dead air), `Vidya` (F, 211.4 Hz — *requires silence trim*), `Suresh` (M, 162.8 Hz, high expressiveness), `Chetan` (M, 139.4 Hz) | **8** | **Verified in Phase 0** (`diff_speaker_same_gender` cosine dist `0.235` HI / `0.230` KN) |
| **Tier 2 — Cross-Lingual Parler-TTS Named Speakers** *(from the 69-speaker pretrained roster — MUST be audited in Phase 2)* | **+4–6 candidates:** e.g. Indian-English / Konkani / Marathi / Bhojpuri / Gujarati / Punjabi named speakers (`Thoma`, `Mary`, `Deepak`, `Sunita`, `Yash`, `Neha`, `Kabir`, `Tisha`, `Meera`, `Jatin`, `Aakash`, `Sneha`) tested for **zero accent distortion** on Hindi Devanagari | **+4–6 candidates:** e.g. Dravidian-adjacent / Indian-English speakers (`Harish`, `Anjali`, plus Tamil/Telugu named speakers from model card) tested for **authentic Kannada retroflex/geminate pronunciation** | **+8–12** | **Hypothesis only — requires Phase 2 native-ear + ASR screening.** Reject any speaker with foreign accent or wrong vowel quality |
| **Tier 3 — Authorized `IndicF5` Reference Speaker Bank** *(Consented voice actors or CC-BY/permissive corpora)* | **+4–6 consented speakers** (5–10 s clean 24 kHz WAV + exact Devanagari transcript + emotion takes) | **+4–6 consented speakers** (5–10 s clean 24 kHz WAV + exact Kannada transcript + emotion takes) | **+8–12** | **Preferred commercial-safe route to 24+ true human voices** (e.g., 12 HI + 12 KN = **6M + 6F per language**) |
| **Target Total** | **12 distinct human identities** (6M + 6F) | **12 distinct human identities** (6M + 6F) | **24** | Enforced via cosine similarity matrix (`>= 0.16` same-gender) |

**Per-Video Consistency Guarantee:** Once `SPEAKER_XX` is assigned a `voice_id`, `SpeakerVoiceRegistry` locks **(a)** `engine`, **(b)** `speaker_id`, **(c)** `locked_seed` (Parler) or `reference_recording` (IndicF5), and **(d)** fallback mapping for the entire video — across all 10-minute/25-minute partitions.

---

## 6. Dataset and Licensing Strategy

| Asset | License Status | Academic / KSCST Use | Commercial Deployment | Action / Gate |
|---|---|---|---|---|
| **`ai4bharat/indic-parler-tts`** | **Apache-2.0** (weights, HF `gated: auto`) | **Permitted** | **Permitted** (with attribution) | Check model card notice; primary engine |
| **`ai4bharat/IndicF5`** | **MIT** (weights & code, HF `gated: auto`) | **Permitted** | **Permitted for weights/code** — **audit downstream corpus rules** | Verify terms of **Rasa, IndicTTS, LIMMITS, IndicVoices-R** individually before commercial cloning/redistribution |
| **`IndicTTS` / `Rasa` / `LIMMITS` / `IndicVoices-R` source audio** | Mixed research/CC terms (some **CC-BY-4.0**, some **non-commercial/academic** or attribution-heavy) | Permitted with citation | **Legal review mandatory per dataset** | **Do NOT** extract random voice-reference clips from datasets without verifying exact dataset license card |
| **Self-recorded consented talent (students / voice actors)** | Signed written consent | **Permitted** | **Permitted** if commercial release clause signed | Capture 24/48 kHz mono clean mic (`<-50 dBFS` noise floor), `neutral` + `warm` + `sad` + `angry` takes (10–20 s each) |
| **Third-party YouTube / movie / OTT voices** | Copyrighted / publicity rights | **Prohibited** | **Prohibited** | Hard policy ban — never clone unconsented speakers |
| **`edge-tts` / `gTTS`** | Unofficial access to proprietary cloud services | Tolerated for prototyping | **Not commercially safe** | Keep strictly behind opt-in fallback flag; disclose in production roadmap |
| **`pyannote/speaker-diarization-community-1`** | MIT code / CC-BY-4.0 weights | Permitted | Permitted with attribution | Optional upgrade path (or Apache-2.0 `speechbrain/spkrec-ecapa-voxceleb`) |

---

## 7. Hindi and Kannada Pronunciation Strategy

1. **New Pre-TTS Module — `voice_engine/preprocessing/text_normalizer.py`:**
   - **Rule-based + dictionary-backed Indic ITN** (no extra heavy GPU model needed!):
     - **Numbers & Years:** `2013` → `दो हज़ार तेरह` (HI) / `ಎರಡು ಸಾವಿರದ ಹದಿಮೂರು` (KN); ordinals, decimals (`3.14`), phone numbers (digit-by-digit).
     - **Currency & Units:** `₹500`, `$10`, `50%`, `10 km`, `25 min`, `6 GB` → native spoken forms in Devanagari/Kannada.
     - **Dates & Times:** `15/08/2026`, `9:30 AM` → spoken HI/KN forms.
     - **Acronyms & Initialisms:** `AI`, `API`, `PDF`, `GPU`, `URL` → phonetic Devanagari/Kannada letter-by-letter transliteration (`ए आई`, `ए पी आई` / `ಎ ಐ`, `ಎ ಪಿ ಐ`).
     - **Punctuation Hygiene:** Standardize Devanagari danda (`।`), normalize ellipses (`...` → natural comma pause), strip stray markdown/emoji/zero-width joiners that glitch TTS tokenizers.
     - **User Glossary Hook:** Preserve existing `custom_dictionary_service.py` execution **after** normalization so user overrides always win.
2. **Code-Mixed English Loanwords (Hinglish / Kanglish):**
   - For common technical/everyday nouns left in Latin script by NLLB-200 (`college`, `coffee`, `server`, `project`), apply a deterministic transliteration lookup table (or lightweight script-preserving fallback) so Indic TTS does not skip or mangle Latin tokens.
3. **Fixing Kannada Evaluation Blind Spot:**
   - Phase 0 confirmed `faster-whisper small` outputs Devanagari script for Kannada audio (`CER ~1.00–1.33`).
   - Phase 2 evaluation must swap to an **Indic-script-capable ASR scorer** (e.g., AI4Bharat `IndicConformer` / `Whisper-large-v3-turbo` or cloud check during offline QA only) **plus** native Kannada human listening checks for retroflex consonants (`ಳ, ಣ, ಷ, ಟ, ಡ`), geminate stops (`ತ್ತ, ಕ್ಕ, ಪ್ಪ`), and vowel length (`ಆ/ಅ, ಈ/ಇ, ಓ/ಒ`).

---

## 8. Emotion and Prosody Strategy

1. **Fix Acoustic Emotion Analyzer (`EmotionService` upgrade — Phase 3):**
   - Replace raw Hz `pitch_std` with **speaker-relative semitone z-scores** (`(f0_st - speaker_baseline_st) / speaker_iqr_st`) so female voices are no longer systematically biased toward `happy`/`surprise`.
   - Replace unnormalized raw `rms` with **relative dB loudness vs speaker median** (`LUFS_seg - LUFS_speaker_median`).
   - Actually compute `speech_rate_sps` from Faster-Whisper **word timestamps** (already available in the pipeline!).
   - Add **temporal hysteresis / median smoothing** across adjacent turns of the same speaker (`window=3 turns`, override only when confidence `>= 0.72`) so short interjections do not flip emotion erratically.
2. **Emotion-to-Engine Mapping (Removing the `±0.6 dB` Volume Hack):**

| Canonical Emotion | Indic Parler-TTS Style Prompt Token | IndicF5 Reference Clip Selection | Relative Mastering Offset |
|---|---|---|---|
| `neutral` | `"neutral, balanced, natural conversational"` | `neutral.wav` | `0.0 dB` |
| `calm` | `"calm, soft, relaxed and steady"` | `calm.wav` (fallback `neutral.wav`) | `-1.5 dB` |
| `warm` / `happy` | `"warm, cheerful, expressive and friendly"` | `warm.wav` / `happy.wav` | `+0.5 dB` |
| `energetic` / `surprise` | `"energetic, lively, animated with varied intonation"` | `energetic.wav` (fallback `happy.wav`) | `+1.0 dB` |
| `sad` | `"sad, subdued, gentle and slower"` | `sad.wav` (fallback `calm.wav`) | `-2.0 dB` |
| `angry` | `"firm, intense, sharp and assertive"` | `angry.wav` (fallback `neutral.wav`) | `+1.5 dB` |
| `fear` | `"tense, hurried, slightly shaky"` | `fear.wav` (fallback `neutral.wav`) | `-0.5 dB` |

---

## 9. Duration and Pause-Alignment Strategy (Fixing the `70.8%` Kannada Overflow)

Apply a **5-layer duration budget cascade** instead of hammering audio with `librosa` phase vocoder:

1. **Layer 1 — Translation Conciseness Budget (Solves the true root cause):**
   - Compute `required_cps = len(normalized_text) / (slot_duration + min(0.6 * pause_after, 1.5))`.
   - When `required_cps > 15.0` (HI) or `> 14.5` (KN), trigger a **concise re-translation / paraphrase pass** (or beam-search length penalty `length_penalty=0.75` on `NLLB-200` — zero extra model download!) before calling TTS.
   - *Projected impact:* Brings KN `long` from `21.0 cps` toward `~13.5–15.0 cps`, cutting structural overflow before synthesis even starts.
2. **Layer 2 — Native Engine Rate Control (Zero DSP artifacts):**
   - **Indic Parler-TTS:** Select `"moderate"` (`≤ 13.5 cps`), `"slightly fast"` (`13.5–15.5 cps`), `"fast"` (`> 15.5 cps`) — already proven **`12/12` strictly monotonic (`-18.6%`)** on KN `Anu`.
   - **IndicF5:** Pass `speed` (`0.90–1.18`) or `fix_duration` (benchmark ceiling empirically in Phase 2).
3. **Layer 3 — Mandatory Pre-Fit Silence Trim:**
   - Trim Parler/IndicF5 leading and trailing dead air (`-40 dBFS` energy + `webrtcvad` guard, preserving `30 ms` onset / `45 ms` decay pad so plosives/breaths aren't clipped). Eliminates `Divya`'s `1.55–1.82 s` and `Vidya`'s `1.19 s` phantom overflow immediately.
4. **Layer 4 — Pause Absorption & Natural Breath Preservation:**
   - Absorb excess duration into `pause_after` (up to `70%`, leaving `>= 0.12 s` breathing gap between turns) **before** touching speech tempo.
   - Replace digital zeros (`0.0`) inside pauses with matched low-level **room tone (`-55 dBFS`)** and `15–25 ms` raised-cosine crossfades.
5. **Layer 5 — SINGLE-Pass High-Quality Time-Stretch (Eliminating triple-stretch & `np.interp`):**
   - Remove stretching from `DurationController` AND `AudioAssemblyService` so time-stretching happens **exactly once**, using **FFmpeg `atempo`** (WSOLA time-domain, **no phase-vocoder metallic smear**, supports `0.5–2.0×`) or **`rubberband`** if installed.
   - Clamp safe natural stretch to **`0.88×–1.18×`** (hard cap `1.22×` only when sentence would collide with next turn); **permanently delete the pitch-distorting `np.interp` fallback**.

---

## 10. Hardware & Deployment Plan (RTX 3050 6 GB Laptop GPU)

### 10.1 Actual Measured Resource Budget
| Resource | Available | Current App Peak (excl. TTS) | Indic Parler-TTS `bf16` | IndicF5 `fp16` (Est.) | Safety Margin |
|---|---:|---:|---:|---:|---|
| **VRAM** | `6,144 MiB` (`349 MiB` idle) | Wav2Lip / Whisper / NLLB run **serially** (offloaded between stages) | **`2,279–2,792 MiB` PyTorch peak** (`4,340 MiB` `nvidia-smi` total) | `~2,000–3,200 MiB` *(to measure)* | **~1.8 GiB headroom** if run serially with `torch.cuda.empty_cache()` |
| **System RAM** | `15.71 GB` | ~4–6 GB | `+0.34–1.69 GB` RSS measured | `~1.5–2.5 GB` | Comfortable |
| **Disk (`C:`)** | **`9.38 GiB` free** | Parler weights + Phase 0 WAVs already inside `9.40 GiB` venv | Already on disk (`3.50 GiB`) | `+1.31 GiB` weights → leaves **`~8.0 GiB`** | **Tight!** Enforce auto-cleanup of intermediate WAVs & cap Phase 2 audio cache |

> **Critical VRAM Rule:** Never co-load `NLLB-200`, `Indic Parler-TTS`, `IndicF5`, and `Wav2Lip` simultaneously. Use the **existing GPU lock & serial stage offload** from Prompt 2/4.

### 10.2 Persistent Isolated Worker Architecture
Why NOT load Parler-TTS in the Flask `.venv` or per-job?
1. **Dependency isolation:** `parler_tts 0.2.2` pins `transformers==4.46.1` and `sentencepiece==0.2.0` (`protobuf 4.25.9`), whereas the main app `.venv` uses **`transformers==5.17.0`**. Merging them would break `NLLB-200` / `app`.
2. **Eliminating `103–113 s` cold load per job:** Run a **persistent worker daemon** (`voice_engine/worker/tts_worker.py`) inside `C:\Users\User\dubsync_voice\venv`, communicating with Flask over **loopback HTTP (`127.0.0.1:<port>`) or stdin/stdout JSON-RPC** with:
   - Lazy model loading (loads only when a job starts; stays warm while active; auto-unloads VRAM after `idle_timeout=180 s` so Wav2Lip & other apps get full 6 GB!).
   - Explicit `load / synthesize_batch / unload / health` endpoints.
   - `model.eval()` + `torch.inference_mode()` + `bf16` (already verified `CC 8.6` native).
   - **Quantization:** *Not required* for Parler-TTS (`2.79 GiB` fits easily in `6 GiB`); test `int8` / `fp16` only if speed or IndicF5 co-residency demands it.

### 10.3 Latency & Long-Video Scaling (Honest Numbers)
- Measured Parler-TTS steady-state **`RTF ≈ 2.9–3.1×`** (short-loop thermal runs up to `5.3×`).
  - **24 s short video:** ~`70–75 s` TTS synthesis (acceptable offline!).
  - **5 min video (~180 s active speech):** ~`9 min` TTS synthesis.
  - **25 min video (~1,000 s active speech):** ~`48–52 min` TTS synthesis on RTX 3050 **if all speech runs on Parler-TTS**.
- **Mitigations:**
  1. Cache synthesized `(engine, speaker_id, emotion, normalized_text, rate_bucket)` WAVs to disk per job so retries never re-synthesize.
  2. Investigate **batched generation** (`batch_size=2` or `4` padded prompts) and **SDPA flash attention** in Phase 2 (benchmark speed + VRAM safely).
  3. Expose **Quality Mode** selector (`Studio Offline [Parler/IndicF5]` vs `Fast Mode [Edge-TTS consistent]`) for 15–25 min videos when users want turnaround < 10 min.
  4. **Offline operation:** Both `Indic Parler-TTS` and `IndicF5` run 100% offline with `HF_HUB_OFFLINE=1` after weights are downloaded.
  5. **Failure recovery:** Per-segment timeout (`60 s`), automatic CUDA OOM catch → `empty_cache()` → retry once → restart worker subprocess on hang → structured `SpeechSynthesisError` (never silent fake audio, never mixed speaker fallback without warning flag).

---

## 11. Measurable Quality Acceptance Criteria & Human Listening Protocol

### 11.1 Automated Regression & Acoustic Gates (12 Dimensions)

| # | Dimension | Automated Metric (Proxy) | Target Acceptance Threshold | Caveat |
|---|---|---|---|---|
| 1 | **Naturalness** | Human MOS *(primary)*; `DR p95-p10` *(proxy)* | **MOS ≥ 3.8 / 5.0**; `DR ≥ 30 dB` (no vocoder collapse like `18.5 dB`) | Automated metrics **cannot prove** naturalness |
| 2 | **Pronunciation Accuracy** | HI: Whisper/Indic ASR CER; KN: **Indic ASR CER** *(not Whisper `small`!)* + human error count | **HI CER med ≤ 0.08**; **KN native human word-error ≤ 5%**; **0 garbled digits/dates** | Must normalize numbers before scoring |
| 3 | **Speaker Similarity** | Resemblyzer / ECAPA cosine similarity to speaker anchor | **≥ 0.80** (distance `≤ 0.20`) same speaker across scenes | Proxy for timbre consistency |
| 4 | **Speaker Consistency** | Same-gender pairwise distance across distinct IDs vs same-ID across turns | `same_ID_dist ≤ 0.12`; **`diff_ID_same_gender_dist ≥ 0.16`**; **0 mid-video provider flips** | Guarantees distinct multi-speaker cast |
| 5 | **Emotional Expressiveness** | F0 std (semitones) ordering + human emotion match | `calm < neutral < warm < energetic` monotonic; **≥ 70% blind human emotion match** | Pitch variance alone ≠ genuine emotion |
| 6 | **Speech Intelligibility** | ASR WER/CER after time-fit + mastering | Degradation from raw TTS to final aligned track **≤ +0.02 CER** | Catches vocoder/clipping damage |
| 7 | **Audio Bandwidth & Clarity** | `rolloff95`, energy `> 4 kHz`, `> 8 kHz`, clipping count | `SR ≥ 24 kHz` (final mux `48 kHz`), `e>8k ≥ 0.3%`, **0 clipped samples** | Proves 16 kHz bottleneck is removed |
| 8 | **Silence & Breathing** | Trimmed `lead_sil`, `trail_sil`, internal pause floor | `lead ≤ 0.08 s`, `trail ≤ 0.12 s`; room tone `-55 dBFS` (no hard zero jumps) | Prevents Parler `Divya` dead-air bug |
| 9 | **Loudness Consistency** | Integrated LUFS & True Peak (`ffmpeg ebur128`) | **`-16.0 ± 1.5 LUFS`**, **True Peak ≤ `-1.5 dBTP`**, sad/calm `1.5–2.5 dB` softer than angry | Emotion-preserving dynamics |
| 10 | **Duration Accuracy** | `nat/slot` ratio, stretch factor distribution | `≥ 85%` HI & **`≥ 70%` KN** fit inside `[0.88×, 1.18×]` single-pass; **0 `np.interp` fallbacks** | Tracks overflow fix empirically |
| 11 | **Pause Alignment** | Preserved pause overlap & VAD match | **`100%` VAD speech detected**, **0 truncated words**, **0 unresolved overlaps** | Must match original video length (`±0.25 s`) |
| 12 | **Lip-Sync Compatibility** | Wav2Lip face-sync execution + AV duration delta | AV drift **`≤ 80 ms`**, Wav2Lip executes cleanly on temp 16 kHz mel copy | Final mux stays `48 kHz AAC` |

### 11.2 Structured Human Listening Evaluation Protocol (Mandatory Gate)
- **Panel:** Minimum **3 native Hindi** and **3 native Kannada** listeners (using headphones in quiet room).
- **Test Set:** 12 diverse clips per language (4 short, 4 medium, 4 long; single & multi-speaker; neutral, warm, sad, angry; numerals & English loanwords).
- **Blinded Test:** Randomized anonymous labels (`A`, `B`, `C`, `D`) comparing: (1) Current Edge-TTS, (2) Indic Parler-TTS, (3) IndicF5, (4) Final hybrid mastered output.
- **Scales (1–5):**
  1. **Naturalness (MOS):** 1 = robotic/artifacted → 5 = indistinguishable from natural broadcast narration.
  2. **Pronunciation & Accent:** 1 = unnatural/garbled → 5 = native idiomatic delivery.
  3. **Emotional Fit:** 1 = flat/wrong emotion → 5 = expressive and matches scene mood.
  4. **Speaker Distinction & Consistency (ABX):** Can listeners tell different characters apart (`% correct`) and recognize the same character across clips?
  5. **Lip-Sync & Pacing Comfort:** Does speed/pause flow feel natural on the dubbed video?
- **Promotion Rule:** New engine replaces default **only if** it beats Edge-TTS on **Naturalness MOS (`+0.5` or higher)** and **Speaker Distinction** with zero regression on intelligibility or AV sync.

---

## 12. Step-by-Step Implementation Roadmap (Post-Approval)

| Phase | Scope | Key Validation Gate | Rollback |
|---|---|---|---|
| **Phase 2A — Pre-TTS & Timing Fixes (Isolated)** | Build `voice_engine/preprocessing/text_normalizer.py` (HI/KN ITN), silence trimmer, single-pass `atempo` helper; **download `ai4bharat/IndicF5` (`1.31 GiB`)** into `dubsync_voice`; benchmark IndicF5 VRAM/RTF/MOS & `fix_duration` vs Parler-TTS | Disk ≥ 7 GiB free; IndicF5 VRAM ≤ 5.2 GiB; `0` garbled digits; KN overflow drops materially | Keep strictly inside `voice_engine/`; app untouched |
| **Phase 2B — 20+ Voice Bank & Cross-Lingual Audit** | Audit candidate Parler cross-lingual speakers + record/verify consented reference WAVs for 20–24 unique human identities; generate cosine-distance matrix & license manifest | ≥ 20 distinct identities (`diff_ID ≥ 0.16` same gender), 100% license-logged | Drop any failed speaker; fall back to verified Tier-1 set |
| **Phase 2C — Persistent Worker & Quality Benchmarks** | Build `voice_engine/worker/tts_worker.py` (JSON-RPC/HTTP loopback, lazy load, auto-unload idle timer, batch=2 test, SDPA test) + Phase 2 human listening sheet | Cold load once; steady-state RTF measured; clean unload leaves GPU free for Wav2Lip | Kill worker; zero app changes |
| **Phase 3 — App Integration (Minimal, Flag-Gated)** | Add `voice_engine_provider.py` behind `TTS_PROVIDER=voice_engine` (keep `indic_tts` Edge/gTTS untouched as fallback!); fix `DurationController` `np.interp` bug; remove triple time-stretch; upgrade audio canvas/assembly to `24/44.1 kHz` → `48 kHz` mux; add semitone/LUFS emotion smoothing + NLLB conciseness budget (`length_penalty`) | Existing Prompt 2/3/4/5/8 tests pass + **24 s HI & KN E2E** + **10 min long-video check** + native human MOS ≥ 3.8 | Flip `.env` `TTS_PROVIDER=indic_tts` (instant 1-line rollback) |
| **Phase 4 — Optional Enhancements** | Neural diarization (`pyannote` / `ECAPA`), Demucs/MDX-Net vocal separation, `Svara-TTS` GGUF evaluation, optional Sarvam commercial API tier | Independent A/B benchmarks & user approval | Feature-flagged |

---

## 13. Risk Assessment & Fallback Strategy

| Risk | Likelihood | Impact | Mitigation & Fallback |
|---|---|---|---|
| **IndicF5 VRAM > 6 GB or slow RTF** | Medium | High | Benchmark first in Phase 2A with `fp16` / chunking; if too tight, run **Indic Parler-TTS primary** (`2.79 GiB` verified) + IndicF5 only on short segments or cloud |
| **Slow 25-min offline synthesis (`~50 min` at `RTF=3.0`)** | High | Medium | Provide explicit user mode switch (`Studio Offline` vs `Fast Mode`), batch inference test, segment caching |
| **`C:` disk fills up (`9.38 GiB` free now)** | High | High | Keep only `1.31 GiB` IndicF5 download, prune Phase 0/2 duplicate WAVs after scoring, auto-clean temp segment WAVs post-mux |
| **Cross-lingual Parler speakers sound accented** | Medium | Medium | Native HI/KN ear audit before adding to registry; prefer consented native IndicF5 speakers over accented cross-lingual names |
| **Mid-video voice switching on fallback** | High (proven: `158` times!) | High | Lock fallback provider **per speaker**; retry failed segment before switching; emit explicit `fallback_used` warning flag and log true `real_provider` |
| **Worker crash / hang leaves GPU locked** | Low | High | Health-check ping + `60 s` per-segment timeout + auto-restart worker + release GPU lock cleanly in `finally:` block |
| **License blocker on commercial deployment** | Medium | High | Separate Academic (`KSCST`) vs Commercial registries; require `commercial_permitted: true` check when `DUBSYNC_MODE=commercial` |

---

## 14. Exact Files That Would Eventually Require Modification (Phase 3 Only)

**Zero of these files were modified in Phase 1.**

### New Isolated Module Files (No App Impact)
- `voice_engine/voice_config.py` — centralized paths, sample rate (`24000` / `44100`), worker URL/port, idle unload timeout, fallback policy.
- `voice_engine/voice_registry.py` + `voice_engine/voice_registry.json` — 20+ distinct human identity catalog with all 11 schema fields.
- `voice_engine/preprocessing/text_normalizer.py` — HI/KN numbers, dates, currency, acronyms, loanwords.
- `voice_engine/preprocessing/silence_trimmer.py` — dead-air trimming with breath-margin protection.
- `voice_engine/inference/parler_adapter.py` & `voice_engine/inference/indicf5_adapter.py` — engine adapters.
- `voice_engine/worker/tts_worker.py` — persistent isolated worker running inside `C:\Users\User\dubsync_voice\venv`.
- `voice_engine/postprocessing/mastering.py` — emotion-aware LUFS normalization, `-1.5 dBTP` limiter, room-tone fill, single-pass FFmpeg `atempo`.
- `voice_engine/evaluation/human_eval_kit.py` & `voice_engine/evaluation/indic_asr_eval.py` — objective + blinded MOS evaluation tooling.

### Existing Application Files (Minimal Surgical Edits in Phase 3 Only)
1. `services/tts/providers/voice_engine_provider.py` *(new)* — thin HTTP/JSON-RPC client calling `tts_worker.py` with retry/fallback.
2. `services/tts/factory.py` *(verify exact factory file in Phase 3)* — register `TTS_PROVIDER=voice_engine`.
3. `services/tts/duration_controller.py` — remove broken `np.interp` fallback (lines 149–165); switch to single-pass FFmpeg `atempo`; prevent double-stretch when `voice_engine` already fit the clip.
4. `services/audio_assembly_service.py` — parameterize sample rate (`24000`/`44100` instead of hardcoded `16000`), skip redundant `time_stretch` (lines 500–507, 555–565) when pre-fitted, add emotion-aware LUFS offset + room-tone fill.
5. `services/emotion_service.py` — switch `pitch_std` to speaker-relative semitones, relative dB loudness, real `speech_rate_sps`, and 3-turn median smoothing.
6. `services/translator_service.py` — add optional `length_penalty` / conciseness re-translation pass when `required_cps > 15.0 (HI) / 14.5 (KN)`.
7. `services/indic_tts_service.py` — fix fallback logging bug (`lines 359, 569`) so `real_provider` is logged honestly.
8. `services/dubbing_pipeline.py` — pass `normalized_text`, `slot_duration`, `pause_after`, and `emotion_confidence` into TTS stage; ensure translator/Wav2Lip VRAM offload remains strictly serialized.
9. `config.py` / `.env` — feature flags (`TTS_PROVIDER`, `VOICE_ENGINE_URL`, `VOICE_ENGINE_QUALITY_MODE`, `AUDIO_MASTER_SR`).

**Explicitly Untouched:** ASR (`asr_service.py`), Authentication & CSRF, Database schema, Upload 1 GB limit (`upload_service.py`), WebRTC VAD (`vad_service.py`), `Wav2Lip` neural model (`lipsync_service.py` — reads its own temp 16 kHz mel copy), Segmentation (`global_timeline_service.py`), Frontend templates/3D welcome page.

---

## Appendix: Phase 1 Verification

- Read-only compliance check executed after writing this report (zero existing app files altered).
- **Awaiting explicit user approval** before downloading `ai4bharat/IndicF5` (`1.31 GiB`) or beginning Phase 2A.
