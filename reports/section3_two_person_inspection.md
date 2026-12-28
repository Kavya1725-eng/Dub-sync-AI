# DubSync AI — Section 3A: Two-Person Test Video Inspection Report

**Document ID:** `reports/section3_two_person_inspection.md`  
**Evaluation Date:** October 3, 2026  
**Inspection Mode:** Non-destructive Technical Inspection & Media Verification  
**Test Video File:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI\test_videos\two_person_test.mp4`

---

## 1. Executive Summary & Verification Flags

The actual test video `two_person_test.mp4` has been inspected frame-by-frame and acoustic-segment-by-segment using DubSync AI's existing verification tools, OpenCV stream decoders, Faster-Whisper ASR, and visual track analyzers.

```ini
SECTION_3A_COMPLETE = TRUE
TWO_PERSON_TEST_SUITABLE = TRUE
```

> [!NOTE]
> **Key Finding on Video Framing:**  
> The video is a professional studio podcast interview ("Dream, Girl with Dr. Sheen Gurrib", featuring guest Dr. Sana Sajan). It contains **two distinct human speakers** who alternate speaking turns throughout the 87.51-second duration. The video is edited in standard **shot-reverse-shot close-up cuts** (alternating camera shots). While both subjects speak and appear with clear visible mouths across alternating shots, they **do not appear in the same camera frame simultaneously** (i.e., no split-screen or dual wide shot). 

---

## 2. Parameter Inspection Matrix

| Parameter | Value | Status / Evaluation |
| :--- | :--- | :--- |
| **VIDEO_FILE** | `C:\Users\User\OneDrive\Desktop\projects\DubSync AI\test_videos\two_person_test.mp4` | Verified on local filesystem (14.3 MB) |
| **VIDEO_DURATION** | `87.51s` (1 min 27.51 sec) | Full container length verified |
| **VIDEO_WIDTH** | `848` px | Native stream resolution |
| **VIDEO_HEIGHT** | `392` px | Native stream resolution |
| **FPS** | `29.95` FPS | Exact frame rate: 29.949767577919673 |
| **TOTAL_FRAMES** | `2621` frames | Decoded frame count |
| **VISIBLE_FACE_COUNT** | `2` | 2 distinct persons across timeline (Host & Guest) |
| **VISIBLE_SPEAKER_COUNT** | `2` | 2 distinct acoustic speakers in dialogue |
| **MOUTHS_VISIBLE** | `TRUE` | High-definition, unobstructed facial and mouth ROIs |
| **BOTH_FACES_VISIBLE_AT_SAME_TIME** | `FALSE` | Alternating single-person shot cuts (no dual wide shots) |
| **SPEAKERS_ALTERNATE** | `TRUE` | 6 conversational turn transitions detected |
| **BOTH_VISIBLE_WHILE_OTHER_SPEAKS** | `FALSE` | Inactive speaker is off-camera during counterpart's shot |
| **AUDIO_PRESENT** | `TRUE` | 87.53s stereo studio recording (16 kHz WAV extracted) |
| **ENGLISH_SPEECH_PRESENT** | `TRUE` | Faster-Whisper language confidence: 96.3% (`en`) |
| **TWO_PERSON_TEST_SUITABLE** | `TRUE` | **SUITABLE** for multi-speaker conversational pipeline validation |

---

## 3. Visual & Conversational Breakdown

### Speaker Profiles & Roles
1. **Speaker 1 / Person 1 (Host — Dr. Sheen Gurrib):**
   - **Appearance:** Black top, long dark hair, front-facing studio microphone.
   - **Speech Turns:** 0.00s – 21.37s, 36.39s – 54.59s, 69.62s – 73.12s.
   - **Mouth Clarity:** Clear, centered lower-third facial structure with active articulation.
2. **Speaker 2 / Person 2 (Guest — Dr. Sana Sajan):**
   - **Appearance:** Beige high-neck top, hair tied back, profile/semi-profile camera angle.
   - **Speech Turns:** 21.37s – 36.39s, 54.59s – 69.62s, 73.12s – 87.51s.
   - **Mouth Clarity:** Clear, distinct lip articulation and facial landmarks.

### Timeline of Conversational Alternation
- `[0.00s - 1.67s]`: Title Card ("Dream, Girl with Dr. Sheen Gurrib").
- `[1.67s - 21.37s]` *(Frames 50–640)*: **Host (Sheen)** introduces Dr. Sana Sajan.
- `[21.37s - 36.39s]` *(Frames 641–1090)*: **Guest (Sana)** thanks Sheen and comments on her energy.
- `[36.39s - 54.59s]` *(Frames 1091–1635)*: **Host (Sheen)** responds and asks about Sana's journey into medicine.
- `[54.59s - 69.62s]` *(Frames 1636–2085)*: **Guest (Sana)** discusses her medical background.
- `[69.62s - 73.12s]` *(Frames 2086–2190)*: **Host (Sheen)** brief interjection ("I like how you said at the moment").
- `[73.12s - 87.51s]` *(Frames 2191–2620)*: **Guest (Sana)** continues discussing coming from a family of doctors.

---

## 4. Multi-Speaker Test Suitability Analysis

| Testing Domain | Supported | Analysis |
| :--- | :---: | :--- |
| **Multi-Speaker Acoustic Diarization** | ✅ Yes | Video contains two distinct vocal profiles with alternating turns. |
| **Voice-to-Face Spatial Routing** | ✅ Yes | Pipeline must bind Speaker 1 to Face Track 1 and Speaker 2 to Face Track 2 across camera cuts. |
| **Speaker-Specific Voice Preservation** | ✅ Yes | Both speakers can be assigned distinct target-language (Hindi) TTS voices. |
| **Shot-Transition Lip-Sync Alignment** | ✅ Yes | Validates that Wav2Lip correctly triggers on active shots and does not bleed across cuts. |
| **Simultaneous Single-Frame Dual-Face Masking** | ⚠️ N/A | Because both faces do not appear in the same frame simultaneously, spatial masking of a non-speaking co-present face is not testable on this specific footage. |

---

## 5. Final Status Flags

```ini
SECTION_3A_COMPLETE = TRUE
TWO_PERSON_TEST_SUITABLE = TRUE
```
