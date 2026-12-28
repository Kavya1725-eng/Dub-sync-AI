# PHASE 2A — Kannada (`kn`) Human Listening Sheet

**Sample root (outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\indicf5_voice_pres\`  
**Source EN references (derived clean slices):** `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav` & `SPEAKER_01_GUEST_clean.wav`  
**Important:** Automated Kannada CER is **omitted** because `faster-whisper small` emits Devanagari for Kannada. **Native Kannada human listening is mandatory.**  
**Rating scale (1–5):** **MOS** (Naturalness), **Pron.** (Kannada pronunciation), **ID Match** (1 = different person, 5 = unmistakably same speaker as EN ref), **Prefix Leak?** (`YES`/`NO`), **Runaway / Time-Fit** (`OK`/`SLIGHT`/`RUSHED`/`SEVERE`).

| # | Seg / Type | Kannada Text (Summary) | `HOST` Raw WAV | `GUEST` Raw WAV | `HOST` `atempo` WAV | Special Check | MOS | Pron. | ID Match | Prefix Leak? | Notes |
|---:|---|---|---|---|---|---|---:|---:|---:|---|---|
| 1 | `seg00` short | ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು. | `raw\SPEAKER_00_HOST\kn\seg00_short.wav` | `raw\SPEAKER_01_GUEST\kn\seg00_short.wav` | `atempo\SPEAKER_00_HOST\kn\seg00_short.wav` | Short onset & native pronunciation | ___ | ___ | ___ | ___ | ___ |
| 2 | `seg07` short | ಹಾಗಾದರೆ ಇದರ ಅರ್ಥವೇನು? | `raw\SPEAKER_00_HOST\kn\seg07_short.wav` | `raw\SPEAKER_01_GUEST\kn\seg07_short.wav` | `atempo\SPEAKER_00_HOST\kn\seg07_short.wav` | Question intonation | ___ | ___ | ___ | ___ | ___ |
| 3 | `seg08` med | ನಿಮ್ಮ ಕಾರ್ಯಕ್ಷಮತೆಯ ಮೇಲೆ ಒತ್ತಡ... | `raw\SPEAKER_00_HOST\kn\seg08_medium.wav` | `raw\SPEAKER_01_GUEST\kn\seg08_medium.wav` | `atempo\SPEAKER_00_HOST\kn\seg08_medium.wav` | **Compare vs `pa_control\kn\seg08_medium.wav`!** (`4.33 s` vs `7.10–8.48 s`) | ___ | ___ | ___ | ___ | ___ |
| 4 | `seg09` med | ...2013 ರಲ್ಲಿ ಕಾಲೇಜಿಗೆ ಹೋದರು | `raw\SPEAKER_00_HOST\kn\seg09_medium.wav` | `raw\SPEAKER_01_GUEST\kn\seg09_medium.wav` | `atempo\SPEAKER_00_HOST\kn\seg09_medium.wav` | Year ITN + sandhi check (`ಹದಿಮೂರು ರಲ್ಲಿ`) | ___ | ___ | ___ | ___ | ___ |
| 5 | `seg16` long | ...NYU ಯಲ್ಲಿ ಅಧ್ಯಯನ ಮಾಡಿದ್ದೀರಿ... | `raw\SPEAKER_00_HOST\kn\seg16_long.wav` | `raw\SPEAKER_01_GUEST\kn\seg16_long.wav` | `atempo\SPEAKER_00_HOST\kn\seg16_long.wav` | Acronym (`NYU` → `ಎನ್ ವೈ ಯು`) + long slot | ___ | ___ | ___ | ___ | ___ |
| 6 | `seg18` long | ...AQI ಮತ್ತು ವಿಭಿನ್ನ ಜಗತ್ತಿನೊಂದಿಗೆ... | `raw\SPEAKER_00_HOST\kn\seg18_long.wav` | `raw\SPEAKER_01_GUEST\kn\seg18_long.wav` | `atempo\SPEAKER_00_HOST\kn\seg18_long.wav` | Acronym (`AQI` → `ಎ ಕ್ಯೂ ಐ`) + question | ___ | ___ | ___ | ___ | ___ |
| 7 | `seg22` long | ...ನಾನು ಅದನ್ನು ಹೇಗೆ ಮಾಡುತ್ತೇನೆ? | `raw\SPEAKER_00_HOST\kn\seg22_long.wav` | `raw\SPEAKER_01_GUEST\kn\seg22_long.wav` | `atempo\SPEAKER_00_HOST\kn\seg22_long.wav` | **Worst runaway (`27.72 s` `GUEST` / `18.2 s` overflow!)** | ___ | ___ | ___ | ___ | ___ |
| 8 | **`PA_CTRL`** | *(same `seg08`)* | **`pa_control\kn\seg08_medium.wav`** | — | — | **Indic-script ref control (NO English leak; `F0 std 7.24 st`)** | ___ | ___ | n/a | ___ | ___ |

**Blind ABX Check:** Compare `HOST/kn/seg00` & `HOST/kn/seg08` vs `GUEST/kn/seg00` & `GUEST/kn/seg08` against the English references and note whether native Kannada listeners detect English accent bleed or garbled prefixes.
