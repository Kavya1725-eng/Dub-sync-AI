# PHASE 2A — Blinded Human Listening Sheet (Pre- vs Post-Preprocessing & Engine Comparison)

**Instructions for Evaluators (min. 3 native Hindi + 3 native Kannada listeners):**
Use closed-back headphones in a quiet room. Rate each clip blindly on **1–5** before checking filenames:
- **MOS (Naturalness):** 1 = robotic/severely artifacted, 3 = intelligible but synthetic, 5 = natural broadcast speech
- **Pronunciation:** 1 = mispronounced/garbled, 5 = native idiomatic delivery
- **Onset/Consonant Integrity:** `OK` (nothing cut) or `CLIPPED` (first/last consonant cut)
- **Time-Fit Artifacts:** `NONE` / `SLIGHT` / `ROBOTIC` / `RUSHED`

Sample WAV root (outside OneDrive): `C:\Users\User\dubsync_voice\work\audio\phase2a_preproc\`

## A. Edge-TTS — Old `DurationController` vs New Single-Pass FFmpeg `atempo`
| Pair # | Lang | Bucket | Raw Natural WAV | New `atempo` WAV (`phase2a_preproc/atempo_fit/`) | MOS (Raw) | MOS (`atempo`) | Artifacts (`atempo`) | Notes |
|---:|---|---|---|---|---:|---:|---|---|
| 1 | HI | short | `voice_engine/phase0/audio/existing/hi/seg00_short_natural.wav` | `atempo_fit/edge_hi/00_seg00_short_natural.wav` | ___ | ___ | ___ | Check pitch preservation |
| 2 | HI | medium | `voice_engine/phase0/audio/existing/hi/seg09_medium_natural.wav` | `atempo_fit/edge_hi/09_seg09_medium_natural.wav` | ___ | ___ | ___ | Compare vs Phase 0 `slot_fit` |
| 3 | HI | long | `voice_engine/phase0/audio/existing/hi/seg20_long_natural.wav` | `atempo_fit/edge_hi/20_seg20_long_natural.wav` | ___ | ___ | ___ | Contains `2013`–`2017` |
| 4 | KN | short | `voice_engine/phase0/audio/existing/kn/seg00_short_natural.wav` | `atempo_fit/edge_kn/00_seg00_short_natural.wav` | ___ | ___ | ___ | Check pitch / naturalness |
| 5 | KN | long | `voice_engine/phase0/audio/existing/kn/seg17_long_natural.wav` | `atempo_fit/edge_kn/17_seg17_long_natural.wav` | ___ | ___ | ___ | Contains `NYU` |

## B. Indic Parler-TTS (`44.1 kHz`) — Raw vs `silence_trimmer.py` vs Single-Pass FFmpeg `atempo`
| Pair # | Lang | Bucket | Raw (`work/audio/parler/`) | Trimmed (`trimmed_parler_natural/`) | Trimmed + `atempo` (`atempo_fit/`) | Onset OK? | MOS (Raw) | MOS (Trim+`atempo`) | Notes |
|---:|---|---|---|---|---|---|---:|---:|---|
| 1 | HI | short | `parler/natural/hi/natural_seg04_short.wav` | `trimmed_parler_natural/hi/natural_seg04_short.wav` | `atempo_fit/parler_hi/04_natural_seg04_short.wav` | ___ | ___ | ___ | Heavy `Divya` lead silence removed |
| 2 | HI | medium | `parler/natural/hi/natural_seg09_medium.wav` | `trimmed_parler_natural/hi/natural_seg09_medium.wav` | `atempo_fit/parler_hi/09_natural_seg09_medium.wav` | ___ | ___ | ___ | `1.74 s` lead dead air removed |
| 3 | HI | long | `parler/natural/hi/natural_seg20_long.wav` | `trimmed_parler_natural/hi/natural_seg20_long.wav` | `atempo_fit/parler_hi/20_natural_seg20_long.wav` | ___ | ___ | ___ | Listen to `2013`–`2017` |
| 4 | KN | short | `parler/natural/kn/natural_seg00_short.wav` | `trimmed_parler_natural/kn/natural_seg00_short.wav` | `atempo_fit/parler_kn/00_natural_seg00_short.wav` | ___ | ___ | ___ | Tight onset check (`0.000 s` cut) |
| 5 | KN | long | `parler/natural/kn/natural_seg18_long.wav` | `trimmed_parler_natural/kn/natural_seg18_long.wav` | `atempo_fit/parler_kn/18_natural_seg18_long.wav` | ___ | ___ | ___ | Contains `AQI`, heavy overflow |

## C. `IndicF5` (`24 kHz`) — *Pending HF Gated Access*
| Pair # | Lang | Bucket | IndicF5 WAV (`work/audio/indicf5/`) | MOS | Pronunciation | Speaker Match vs Ref | Notes |
|---:|---|---|---|---:|---:|---:|---|
| 1–5 | HI | short/med/long | *BLOCKED (`403 GatedRepoError`)* | — | — | — | Run `bench_indicf5.py` after accepting terms |
| 6–10 | KN | short/med/long | *BLOCKED (`403 GatedRepoError`)* | — | — | — | Run `bench_indicf5.py` after accepting terms |
