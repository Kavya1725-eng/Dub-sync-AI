# PHASE 2C — Blinded Kannada (`kn`) Human Listening Sheet

**Important:** Automated Kannada CER is **`BLOCKED`** (no native Kannada ASR cached locally; `faster-whisper small` emits Devanagari for Kannada). **Native Kannada human listening is mandatory.**  
**Compare blindly (1–5 scale):** **MOS**, **Pron.** (Kannada pronunciation), **ID Match** (vs EN source ref), **Emotion**, **Completeness** (`OK`/`TRUNC`/`LEAK`/`RUNAWAY`), **Pause Quality**, **Overall Dubbing**.  
**Source EN refs:** `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav` · `SPEAKER_01_GUEST_clean.wav`  
**Roots:** `2A`: `work\audio\indicf5_voice_pres\raw\` · `2B`: `work\audio\phase2b_ref_leak\B_deva_phonetic\` · `2C`: `work\audio\phase2c_indicf5\stage4_full96\limited\`

| # | Spk / Seg | Kannada Text (Summary) | 2A WAV | 2B WAV | 2C WAV | What to Listen For | MOS (2C) | Pron. | ID Match | Emotion | Complete | Pause | Overall | Notes |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| 1 | `HOST s00` | ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು. | `2A\SPEAKER_00_HOST\kn\seg00_short.wav` | `2B\SPEAKER_00_HOST\kn\seg00_short_limited.wav` | `2C\SPEAKER_00_HOST\kn\seg00_short.wav` | Short onset & native pronunciation (`1.74 s` vs `4.04 s` 2A) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 2 | `GUEST s00` | ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು. | `2A\SPEAKER_01_GUEST\kn\seg00_short.wav` | `2B\SPEAKER_01_GUEST\kn\seg00_short_limited.wav` | `2C\SPEAKER_01_GUEST\kn\seg00_short.wav` | Speaker contrast vs `HOST s00` (`2.04 s` vs `4.83 s` 2A) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 3 | `GUEST s04` | ನಿಮಗೆ ತಿಳಿದಿರುವಂತೆ... | `2A\SPEAKER_01_GUEST\kn\seg04_short.wav` | — | `2C\SPEAKER_01_GUEST\kn\seg04_short.wav` | Overflow check (`4.45 s` for `1.74 s` slot, 64 chars) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 4 | `HOST s07` | ಹಾಗಾದರೆ ಇದರ ಅರ್ಥವೇನು? | `2A\SPEAKER_00_HOST\kn\seg07_short.wav` | — | `2C\SPEAKER_00_HOST\kn\seg07_short.wav` | Short question intonation (`1.22 s`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 5 | `HOST s08` | ನಿಮ್ಮ ಕಾರ್ಯಕ್ಷಮತೆಯ ಮೇಲೆ ಒತ್ತಡ... | `2A\SPEAKER_00_HOST\kn\seg08_medium.wav` | `2B\SPEAKER_00_HOST\kn\seg08_medium_limited.wav` | `2C\SPEAKER_00_HOST\kn\seg08_medium.wav` | 2A leaked (`7.10 s`) vs 2C clean (`3.06 s`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 6 | `HOST s09` | ...2013 ರಲ್ಲಿ ಕಾಲೇಜಿಗೆ ಹೋದರು | `2A\SPEAKER_00_HOST\kn\seg09_medium.wav` | — | `2C\SPEAKER_00_HOST\kn\seg09_medium.wav` | Year ITN & Kannada sandhi (`ಹದಿಮೂರು ರಲ್ಲಿ`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 7 | `HOST s16` | ...NYU ಯಲ್ಲಿ ಅಧ್ಯಯನ... | `2A\SPEAKER_00_HOST\kn\seg16_long.wav` | — | `2C\SPEAKER_00_HOST\kn\seg16_long.wav` | Acronym `NYU → ಎನ್ ವೈ ಯು` + long stability (`8.38 s`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 8 | `HOST s18` | ...AQI ಮತ್ತು ವಿಭಿನ್ನ... | `2A\SPEAKER_00_HOST\kn\seg18_long.wav` | — | `2C\SPEAKER_00_HOST\kn\seg18_long.wav` | Acronym `AQI → ಎ ಕ್ಯೂ ಐ` + question (`7.13 s`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 9 | `GUEST s22` | ...ನಾನು ಅದನ್ನು ಹೇಗೆ ಮಾಡುತ್ತೇನೆ? | `2A\SPEAKER_01_GUEST\kn\seg22_long.wav` | — | `2C\SPEAKER_01_GUEST\kn\seg22_long.wav` | Longest 2C clip (`11.84 s` vs `27.72 s` 2A!) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |

**No MOS scores are pre-filled. Native Kannada human listening is mandatory before approval.**
