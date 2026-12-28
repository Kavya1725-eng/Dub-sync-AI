# DubSync AI — Phase 5: Human Listening Review Checklist

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Evaluation Status:** **`PENDING` — No human evaluator scores or MOS ratings have been recorded or fabricated.**

> [!IMPORTANT]
> Automated checks (decodability, A/V drift, peak clipping, `IndicF5` provider telemetry, segment count) cannot verify perceived pronunciation, voice-identity likeness, emotional delivery, or lip-sync realism. Human listening review below **must be completed by a fluent Hindi and Kannada listener** before switching `DUBSYNC_INDICF5_ENABLED=true` by default.

---

## 1. Media Files to Review

| Role | Path | Duration | Resolution / Audio |
|---|---|---:|---|
| **Original English Reference** | [source_local_short_10s.mp4](file:///C:/Users/User/dubsync_voice/work/shorts_final/source_local_short_10s.mp4) | `10.17 s` | `360×640 @ 29.9 fps`, `aac 44.1 kHz stereo` |
| **Phase 4 Hindi Dub (`IndicF5 C4`)** | [phase4_indicf5_hi_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_indicf5_hi_10s.mp4) | `10.07 s` | `202×360 @ 15.0 fps`, `aac 48 kHz mono` |
| **Phase 4 Kannada Dub (`IndicF5 C4`)** | [phase4_indicf5_kn_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase4_final/phase4_indicf5_kn_10s.mp4) | `10.07 s` | `202×360 @ 15.0 fps`, `aac 48 kHz mono` |
| **Phase 5 Hindi Dub (`IndicF5 C4`, `0` residual overlap)** | [phase5_indicf5_hi_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase5_final/phase5_indicf5_hi_10s.mp4) | `10.07 s` | `389,218 B`, `202×360 @ 15.0 fps`, `aac 48 kHz mono` |
| **Phase 5 Kannada Dub (`IndicF5 C4`, `0` residual overlap)** | [phase5_indicf5_kn_10s.mp4](file:///C:/Users/User/dubsync_voice/work/phase5_final/phase5_indicf5_kn_10s.mp4) | `10.07 s` | `389,477 B`, `202×360 @ 15.0 fps`, `aac 48 kHz mono` |
| *(Prior Phase 2F KN Blind Sheet)* | [phase2f_kannada_listening.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/phase2f_kannada_listening.html) | — | C0 vs C4 6-pair comparison (`PENDING`) |

*(Playback tip: listen once with headphones at normal volume, once on speakers, and watch once muted-to-unmuted for lip-sync alignment.)*

---

## 2. Source English Transcript (Ground Truth Reference)

| Unit | Timestamp | Speaker | Spoken English |
|---:|---|---|---|
| `1` | `0.00 – 4.72 s` | `SPEAKER_00` (`92.1 Hz`, male-classified) | *"And not just that, all right? If you're a South Indian, this is not how you talk. This is how you're supposed to talk."* |
| `2` | `4.84 – 8.00 s` | `SPEAKER_03` (`223.1 Hz`, female-classified) | *"If you have a nice accent or something, that means you're faking it."* |
| `3` | `8.14 – 9.88 s` | `SPEAKER_00` (`92.1 Hz`, male-classified) | *"If you cannot have a nice accent. Correct."* |

---

## 3. Hindi Listening Checklist (`phase4_indicf5_hi_10s.mp4` / Phase 5 HI)

- **Reviewer:** `_____________` · **Date:** `_____________` · **Playback Device:** `_____________`

| # | Criterion | 1–5 Score | Pass / Fail / Issue | Reviewer Notes (Timestamp if issue found) |
|---:|---|:---:|:---:|---|
| 1 | **Hindi pronunciation** (clear consonants/vowels, no slurring or English tail leakage) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 2 | **Naturalness & conversational prosody** (not robotic; check *"यह है कि आप कैसे बात करनी चाहिए"* literalism at `~3–4.7 s`) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 3 | **Speaker identity consistency** (`SPEAKER_00` in Unit 1 matches Unit 3; distinct from `SPEAKER_03` in Unit 2) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 4 | **Missing or repeated words** (verify *"all right?"*, *"South Indian"*, *"Correct." / "सही।"*) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 5 | **Sentence completeness** (no cut-off first/last phonemes, especially at `0.0 s` and `~10.0 s`) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 6 | **Pauses, pacing & timing** (check Unit 2 → Unit 3 transition around `8.1–8.6 s`; no rushed/unnatural speedup) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 7 | **Lip synchronization** (mouth movement aligns with speech bursts on visible speaker) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 8 | **Audio/video continuity & cleanliness** (no pops, clicks, clipping, background English bleed, or video stutter) | `PENDING` | `[ ] PASS  [ ] FAIL` | |

- **Overall Hindi Verdict:** `[ ] APPROVE  [ ] NEEDS REVISION  [x] PENDING`
- **Evaluator Comments:** `___________________________________________________________`

---

## 4. Kannada Listening Checklist (`phase4_indicf5_kn_10s.mp4` / Phase 5 KN)

- **Reviewer:** `_____________` · **Date:** `_____________` · **Playback Device:** `_____________`

| # | Criterion | 1–5 Score | Pass / Fail / Issue | Reviewer Notes (Timestamp if issue found) |
|---:|---|:---:|:---:|---|
| 1 | **Kannada pronunciation** (clear retroflex/geminate sounds, no slurring or English tail leakage) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 2 | **Naturalness & conversational prosody** (check Unit 3 phrasing *"ಸಾಧ್ಯವಾಗದಿದ್ದರೆ."* vs declarative English) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 3 | **Speaker identity consistency** (`SPEAKER_00` in Unit 1 matches Unit 3; distinct from `SPEAKER_03` in Unit 2) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 4 | **Missing or repeated words** (confirm `"Correct." → "ಸರಿ."` is clearly audible at end) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 5 | **Sentence completeness** (no cut-off initial/final syllables at `0.0 s` or `~10.0 s`) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 6 | **Pauses, pacing & timing** (check Unit 1 → Unit 2 lead-in shift & Unit 2 → Unit 3 transition around `8.1 s`) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 7 | **Lip synchronization** (mouth movement aligns with Kannada speech bursts) | `PENDING` | `[ ] PASS  [ ] FAIL` | |
| 8 | **Audio/video continuity & cleanliness** (no pops, clicks, clipping, background English bleed, or stutter) | `PENDING` | `[ ] PASS  [ ] FAIL` | |

- **Overall Kannada Verdict:** `[ ] APPROVE  [ ] NEEDS REVISION  [x] PENDING`
- **Evaluator Comments:** `___________________________________________________________`

---

## 5. Sign-Off Gate Before Enabling `DUBSYNC_INDICF5_ENABLED=true`
- [ ] Fluent Hindi listener completes Section 3 (`APPROVE`, no critical pronunciation/identity defects).
- [ ] Fluent Kannada listener completes Section 4 (`APPROVE`, no critical pronunciation/identity defects).
- [ ] User explicitly approves switching `DUBSYNC_INDICF5_ENABLED=false` → `true` in `config.py` / `.env`.
