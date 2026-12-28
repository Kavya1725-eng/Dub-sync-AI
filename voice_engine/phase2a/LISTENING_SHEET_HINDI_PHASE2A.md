# PHASE 2A — Hindi (`hi`) Human Listening Sheet

**Sample root (outside OneDrive):** `C:\Users\User\dubsync_voice\work\audio\indicf5_voice_pres\`  
**Source EN references (derived clean slices):** `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav` & `SPEAKER_01_GUEST_clean.wav`  
**Rating scale (1–5):** **MOS** (Naturalness), **Pron.** (Hindi pronunciation), **ID Match** (1 = different person, 5 = unmistakably same speaker as EN ref), **Prefix Leak?** (`YES`/`NO` — listen for garbled English at start!), **Time-Fit** (`NONE`/`SLIGHT`/`RUSHED`/`CLIPPED`).

| # | Seg / Type | Hindi Text (Normalized) | `HOST` Raw WAV | `GUEST` Raw WAV | `HOST` `atempo` WAV | Special Check | MOS | Pron. | ID Match | Prefix Leak? | Notes |
|---:|---|---|---|---|---|---|---:|---:|---:|---|---|
| 1 | `seg00` short | एक बड़ी गलती | `raw\SPEAKER_00_HOST\hi\seg00_short.wav` | `raw\SPEAKER_01_GUEST\hi\seg00_short.wav` | `atempo\SPEAKER_00_HOST\hi\seg00_short.wav` | Clean `HOST` (`CER=0.20`) vs `GUEST` leak (`0.90`) | ___ | ___ | ___ | ___ | ___ |
| 2 | `seg02` short | ठंडी कॉफी पर अच्छा निर्णय। | `raw\SPEAKER_00_HOST\hi\seg02_short.wav` | `raw\SPEAKER_01_GUEST\hi\seg02_short.wav` | `atempo\SPEAKER_00_HOST\hi\seg02_short.wav` | Severe leak check | ___ | ___ | ___ | ___ | ___ |
| 3 | `seg08` med | यह दो दोस्तों के बीच है... | `raw\SPEAKER_00_HOST\hi\seg08_medium.wav` | `raw\SPEAKER_01_GUEST\hi\seg08_medium.wav` | `atempo\SPEAKER_00_HOST\hi\seg08_medium.wav` | **Compare vs `pa_control\hi\seg08_medium.wav`!** (`4.42 s`, `CER=0.136`) | ___ | ___ | ___ | ___ | ___ |
| 4 | `seg09` med | तो यह एक उचित संवाद होगा आप और मैं | `raw\SPEAKER_00_HOST\hi\seg09_medium.wav` | `raw\SPEAKER_01_GUEST\hi\seg09_medium.wav` | `atempo\SPEAKER_00_HOST\hi\seg09_medium.wav` | Best `HOST` HI (`CER=0.077`) | ___ | ___ | ___ | ___ | ___ |
| 5 | `seg13` med | मेरा नाम अनुभाव है... | `raw\SPEAKER_00_HOST\hi\seg13_medium.wav` | `raw\SPEAKER_01_GUEST\hi\seg13_medium.wav` | `atempo\SPEAKER_00_HOST\hi\seg13_medium.wav` | Long conversational + prefix leak | ___ | ___ | ___ | ___ | ___ |
| 6 | `seg18` long | मेरी बारी है। आपका आराम भोजन क्या है? | `raw\SPEAKER_00_HOST\hi\seg18_long.wav` | `raw\SPEAKER_01_GUEST\hi\seg18_long.wav` | `atempo\SPEAKER_00_HOST\hi\seg18_long.wav` | Question intonation + leak (`"doors and sand"`) | ___ | ___ | ___ | ___ | ___ |
| 7 | `seg20` long | तो, मैं दो हज़ार तेरह से दो हज़ार सत्रह... | `raw\SPEAKER_00_HOST\hi\seg20_long.wav` | `raw\SPEAKER_01_GUEST\hi\seg20_long.wav` | `atempo\SPEAKER_00_HOST\hi\seg20_long.wav` | Dates (`2013–2017`) + `HOST` runaway (`CER=2.81`) | ___ | ___ | ___ | ___ | ___ |
| 8 | **`PA_CTRL`** | *(same `seg08`)* | **`pa_control\hi\seg08_medium.wav`** | — | — | **Indic-script ref control (NO English leak; check 7 clipped samples)** | ___ | ___ | n/a | ___ | ___ |

**Blind ABX Check:** Listen to `HOST/hi/seg09` vs `GUEST/hi/seg09` side-by-side against the two English source refs. Record whether a native Hindi listener hears two distinct speakers matching `Sheena` vs `Dr. Sana`.
