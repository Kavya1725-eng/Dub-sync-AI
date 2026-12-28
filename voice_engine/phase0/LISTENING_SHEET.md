# Phase 0 Human Listening Evaluation Sheet (Baseline vs. Indic Parler-TTS)

Rate each clip `1–5` on:
- **Pron. (Pronunciation):** Natural native word stress & clarity (`1` = garbled, `5` = native/clear)
- **Nat. (Naturalness):** Human prosody vs robotic/metallic (`1` = robotic/phasey, `5` = human-like)
- **Style (Expression):** Pitch variation, warmth & phrasing appropriateness
- **Spk. (Speaker Distinction):** Do same-gender voices sound like *different people* rather than the same voice pitch-shifted?

---

## 1. Hindi (`hi`) — Existing Edge / gTTS vs. Indic Parler-TTS (`bf16`, `44.1 kHz`)

| Bucket | Target Slot | Existing `natural` (`16 kHz`, Edge `Swara`) | Existing `slot_fit` (`DurationController`) | `gtts_fallback` (`16 kHz`) | Parler-TTS `natural` (`44.1 kHz`, `Divya`) | Notes (Pron / Nat / Silence?) |
|---|---:|---|---|---|---|---|
| Short | `1.06s` | `voice_engine/phase0/audio/existing/hi/seg00_short_natural.wav` (`1.09s`, CER `0.000`) | `voice_engine/phase0/audio/existing/hi/seg00_short_slot_fit.wav` (`stretch=0.958x`) | `voice_engine/phase0/audio/existing/hi/gtts_seg00.wav` (`1.49s`, CER `0.000`) | `C:\Users\User\dubsync_voice\work\audio\parler\hi\natural_seg00_short.wav` (`2.72s`, CER `0.000`) | Notice leading/trailing silence on Parler `Divya` |
| Short (worst Edge `slot_fit`) | `1.02s` | `voice_engine/phase0/audio/existing/hi/seg06_short_natural.wav` (`1.92s`, CER `0.077`) | `voice_engine/phase0/audio/existing/hi/seg06_short_slot_fit.wav` (`stretch=1.15x`, **CER `0.846`**) | `voice_engine/phase0/audio/existing/hi/gtts_seg06.wav` (`2.52s`, CER `0.077`) | `C:\Users\User\dubsync_voice\work\audio\parler\hi\natural_seg06_short.wav` (`3.04s`, CER `0.154`) | Compare slurring on Edge `slot_fit` vs Parler |
| Medium | `3.68s` | `voice_engine/phase0/audio/existing/hi/seg08_medium_natural.wav` (`4.19s`, CER `0.040`) | `voice_engine/phase0/audio/existing/hi/seg08_medium_slot_fit.wav` | — | `C:\Users\User\dubsync_voice\work\audio\parler\hi\natural_seg08_medium.wav` (`5.94s`, CER `0.040`) | Compare air/bandwidth & expressiveness |
| Long | `6.54s` | `voice_engine/phase0/audio/existing/hi/seg16_long_natural.wav` (`10.27s`, CER `0.146`) | `voice_engine/phase0/audio/existing/hi/seg16_long_slot_fit.wav` | — | `C:\Users\User\dubsync_voice\work\audio\parler\hi\natural_seg16_long.wav` (`9.69s`, CER `0.200`) | |

## 2. Hindi (`hi`) — Speaker Distinction & Expressive Styles (Sentence `s0`)

| Type | Profile / Slot | WAV Path | Measured Mean F0 / Std | Distinct? / Expressive? |
|---|---|---|---|---|
| Existing Female | `hi_female_01` (`Swara` +0Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_female_01_s0.wav` | `267.1 Hz` | |
| Existing Female | `hi_female_02` (`Swara` +12Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_female_02_s0.wav` | `279.5 Hz` | |
| Existing Female | `hi_female_03` (`Swara` -10Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_female_03_s0.wav` | `254.9 Hz` | |
| Existing Male | `hi_male_01` (`Madhur` +0Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_male_01_s0.wav` | `128.4 Hz` | |
| Existing Male | `hi_male_02` (`Madhur` -14Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_male_02_s0.wav` | `116.6 Hz` | |
| Existing Male | `hi_male_03` (`Madhur` +10Hz) | `voice_engine/phase0/audio/existing/hi/spk_hi_male_03_s0.wav` | `138.0 Hz` | |
| **Parler Male 1** | **`Aman-neutral`** (best HI CER `0.080`) | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Aman-neutral_s0.wav` | `121.6 Hz` / `3.37 st` | |
| **Parler Male 2** | **`Rohit-neutral`** | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Rohit-neutral_s0.wav` | `151.4 Hz` / `3.86 st` | |
| **Parler Female 1** | **`Rani-neutral`** (CER `0.096`) | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Rani-neutral_s0.wav` | `220.1 Hz` / `3.10 st` | |
| **Parler Female 2** | **`Divya-neutral`** | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Divya-neutral_s0.wav` | `158.0 Hz` / `4.54 st` | |
| Style Contrast (`Divya`) | `Divya-calm` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Divya-calm_s0.wav` | `143.5 Hz` / `4.08 st` | |
| Style Contrast (`Divya`) | `Divya-warm` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Divya-warm_s0.wav` | `167.7 Hz` / `4.73 st` | |
| Style Contrast (`Divya`) | `Divya-energetic` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Divya-energetic_s0.wav` | `198.0 Hz` / `5.69 st` | |
| Style Contrast (`Rohit`) | `Rohit-calm` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Rohit-calm_s0.wav` | `118.1 Hz` / `3.89 st` | |
| Style Contrast (`Rohit`) | `Rohit-warm` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Rohit-warm_s0.wav` | `143.6 Hz` / `3.72 st` | |
| Style Contrast (`Rohit`) | `Rohit-energetic` | `C:\Users\User\dubsync_voice\work\audio\parler\hi\prof_Rohit-energetic_s0.wav` | `142.8 Hz` / `5.34 st` | |

*Mid-video fallback example (existing):* `voice_engine/phase0/audio/existing/hi/spk_hi_male_02_s1.wav` switched mid-batch from `edge_tts` → **`gtts`**.

---

## 3. Kannada (`kn`) — Existing Edge / gTTS vs. Indic Parler-TTS (`bf16`, `44.1 kHz`)

> **Important:** Whisper `small` transliterates Kannada into Devanagari and hallucinates on longer clips, so **native human listening is mandatory for Kannada pronunciation**.

| Bucket | Target Slot | Existing `natural` (`16 kHz`, Edge `Sapna`) | Existing `slot_fit` (`DurationController`) | `gtts_fallback` (`16 kHz`) | Parler-TTS `natural` (`44.1 kHz`, `Anu`) | Notes (Pron / Nat / Naturalness?) |
|---|---:|---|---|---|---|---|
| Short | `1.52s` | `voice_engine/phase0/audio/existing/kn/seg00_short_natural.wav` (`1.82s`) | `voice_engine/phase0/audio/existing/kn/seg00_short_slot_fit.wav` | `voice_engine/phase0/audio/existing/kn/gtts_seg00.wav` (`2.90s`) | `C:\Users\User\dubsync_voice\work\audio\parler\kn\natural_seg00_short.wav` (`2.24s`) | |
| Short | `1.66s` | `voice_engine/phase0/audio/existing/kn/seg06_short_natural.wav` | `voice_engine/phase0/audio/existing/kn/seg06_short_slot_fit.wav` | `voice_engine/phase0/audio/existing/kn/gtts_seg06.wav` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\natural_seg06_short.wav` (`2.28s`) | |
| Medium | `2.24s` | `voice_engine/phase0/audio/existing/kn/seg08_medium_natural.wav` (`4.45s`) | `voice_engine/phase0/audio/existing/kn/seg08_medium_slot_fit.wav` | — | `C:\Users\User\dubsync_voice\work\audio\parler\kn\natural_seg08_medium.wav` (`4.03s`) | |
| Long | `5.37s` | `voice_engine/phase0/audio/existing/kn/seg16_long_natural.wav` (`8.99s`) | `voice_engine/phase0/audio/existing/kn/seg16_long_slot_fit.wav` | — | `C:\Users\User\dubsync_voice\work\audio\parler\kn\natural_seg16_long.wav` (`11.83s`) | |

## 4. Kannada (`kn`) — Speaker Distinction & Expressive Styles (Sentence `s0`)

| Type | Profile / Slot | WAV Path | Measured Mean F0 / Std | Distinct? / Expressive? |
|---|---|---|---|---|
| Existing Female | `kn_female_01` (`Sapna` +0Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_female_01_s0.wav` | `195.3 Hz` | |
| Existing Female | `kn_female_02` (`Sapna` +12Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_female_02_s0.wav` | `211.2 Hz` | |
| Existing Female | `kn_female_03` (`Sapna` -10Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_female_03_s0.wav` | `185.7 Hz` | |
| Existing Male | `kn_male_01` (`Gagan` +0Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_male_01_s0.wav` | `117.0 Hz` | |
| Existing Male | `kn_male_02` (`Gagan` -14Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_male_02_s0.wav` | `106.5 Hz` | |
| Existing Male | `kn_male_03` (`Gagan` +10Hz) | `voice_engine/phase0/audio/existing/kn/spk_kn_male_03_s0.wav` | `128.3 Hz` | |
| **Parler Female 1** | **`Anu-neutral`** (seed F0 std `2.1 Hz`) | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Anu-neutral_s0.wav` | `237.1 Hz` / `3.36 st` | |
| **Parler Female 2** | **`Vidya-neutral`** | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Vidya-neutral_s0.wav` | `216.7 Hz` / `5.42 st` | |
| **Parler Male 1** | **`Suresh-neutral`** | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Suresh-neutral_s0.wav` | `177.2 Hz` / `4.21 st` | |
| **Parler Male 2** | **`Chetan-neutral`** | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Chetan-neutral_s0.wav` | `136.9 Hz` / `3.25 st` | |
| Style Contrast (`Anu`) | `Anu-calm` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Anu-calm_s0.wav` | `224.0 Hz` / `3.79 st` | |
| Style Contrast (`Anu`) | `Anu-warm` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Anu-warm_s0.wav` | `250.9 Hz` / `3.66 st` | |
| Style Contrast (`Anu`) | `Anu-energetic` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Anu-energetic_s0.wav` | `245.7 Hz` / `4.96 st` | |
| Style Contrast (`Suresh`) | `Suresh-calm` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Suresh-calm_s0.wav` | `150.7 Hz` / `4.46 st` | |
| Style Contrast (`Suresh`) | `Suresh-warm` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Suresh-warm_s0.wav` | `167.2 Hz` / `5.04 st` | |
| Style Contrast (`Suresh`) | `Suresh-energetic` | `C:\Users\User\dubsync_voice\work\audio\parler\kn\prof_Suresh-energetic_s0.wav` | `181.8 Hz` / `4.92 st` | |

*Rate-control check (`kn` `seg16` — `12/12` strictly monotonic `slow > moderate > fast`):*
- `slow`: `C:\Users\User\dubsync_voice\work\audio\parler\kn\rate_slow_seg16.wav` (`13.25s`)
- `moderate`: `C:\Users\User\dubsync_voice\work\audio\parler\kn\rate_moderate_seg16.wav` (`12.60s`)
- `fast`: `C:\Users\User\dubsync_voice\work\audio\parler\kn\rate_fast_seg16.wav` (`10.50s`)
