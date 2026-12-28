# PHASE 2C — Blinded Hindi (`hi`) Human Listening Sheet

**Compare blindly (1–5 scale, headphones, quiet room):**
- **MOS** (Naturalness), **Pron.** (Hindi pronunciation), **ID Match** (vs EN source ref: 1=different person, 5=same person), **Emotion**, **Completeness** (`OK`/`TRUNC`/`LEAK`/`DROP`), **Pause Quality**, **Overall Dubbing**.
- **Source EN refs (originals untouched):** `C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav` · `SPEAKER_01_GUEST_clean.wav`
- **Roots:** `2A`: `work\audio\indicf5_voice_pres\raw\` · `2B`: `work\audio\phase2b_ref_leak\B_deva_phonetic\` · `2C`: `work\audio\phase2c_indicf5\stage4_full96\limited\` · `2C_short`: `work\audio\phase2c_indicf5\stage2_short_utt\`

| # | Spk / Seg | Target Text | 2A WAV | 2B WAV | 2C WAV | What to Listen For | MOS (2C) | Pron. | ID Match | Emotion | Complete | Pause | Overall | Notes |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| 1 | `HOST s00` | एक बड़ी गलती | `2A\SPEAKER_00_HOST\hi\seg00_short.wav` | `2B\SPEAKER_00_HOST\hi\seg00_short_limited.wav` | `2C\SPEAKER_00_HOST\hi\seg00_short.wav` | Short fix (`min_1.1s` vs `0.67 s` 2B; compare `min_1_0s` in `stage2_short_utt`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 2 | `GUEST s00` | एक बड़ी गलती | `2A\SPEAKER_01_GUEST\hi\seg00_short.wav` | `2B\SPEAKER_01_GUEST\hi\seg00_short_limited.wav` | `2C\SPEAKER_01_GUEST\hi\seg00_short.wav` | Fixed dropped `"एक"` (`CER: 0.90→0.30→0.10`!) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 3 | `HOST s03` | नए नुस्खे बाहर. | `2A\SPEAKER_00_HOST\hi\seg03_short.wav` | — | `2C\SPEAKER_00_HOST\hi\seg03_short.wav` | Compare vs `stage2_short_utt` `min_1_0s` (`0.308` vs `0.462`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 4 | `HOST s08` | यह दो दोस्तों के बीच... | `2A\SPEAKER_00_HOST\hi\seg08_medium.wav` | `2B\SPEAKER_00_HOST\hi\seg08_medium_limited.wav` | `2C\SPEAKER_00_HOST\hi\seg08_medium.wav` | 2A leaked `"Dr. Sana"` vs 2C clean `3.13 s` (`0.114`) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 5 | `GUEST s14` | जब आप इस मानसिकता... | `2A\SPEAKER_01_GUEST\hi\seg14_medium.wav` | — | `2C\SPEAKER_01_GUEST\hi\seg14_medium.wav` | Best 2C HI clip (`CER=0.037`!) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 6 | `GUEST s18` | मेरी बारी है। आपका... | `2A\SPEAKER_01_GUEST\hi\seg18_long.wav` | — | `2C\SPEAKER_01_GUEST\hi\seg18_long.wav` | Question intonation (`CER=0.067`!) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 7 | `GUEST s20` | तो, मैं 2013 से 2017... | `2A\SPEAKER_01_GUEST\hi\seg20_long.wav` | — | `2C\SPEAKER_01_GUEST\hi\seg20_long.wav` | Verify spoken years (Whisper wrote digits) | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| 8 | `HOST s22` | हाँ, मैंने किया है... | `2A\SPEAKER_00_HOST\hi\seg22_long.wav` | — | `2C\SPEAKER_00_HOST\hi\seg22_long.wav` | **Worst 2C outlier (`CER=0.750`) — check dropped clause!** | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |

**No MOS scores are pre-filled. Native Hindi human listening is mandatory before approval.**
