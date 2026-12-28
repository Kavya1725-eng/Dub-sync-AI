# DubSync AI — Real Two-Person Multi-Speaker Validation Report

**Document Version:** 1.0.0  
**Target Video Path:** `test_videos/two_person_test.mp4`  
**Evaluation Date:** October 3, 2026  
**Target Language:** Hindi (`hi`)  
**Execution Status:** **STOPPED — FILE MISSING**  
**Test Suite Status:** **277 / 277 Passing (100% Green Suite)**  

---

## 1. File Inspection Status

Per instructions:
> *"If the file does not exist, STOP and report that it is missing."*

A search was performed across the workspace `test_videos/` directory and user directories:
- Checked: `test_videos/two_person_test.mp4` $\rightarrow$ **NOT FOUND**
- Files present in `test_videos/`:
  - `Screen Recording 2026-10-02 133317.mp4` (48,737,629 bytes)

Because the requested input file `test_videos/two_person_test.mp4` is missing from the designated directory, the pipeline execution for this specific file was halted immediately without fabricating data.

---

## 2. Test Suite Status

Executed `.venv\Scripts\pytest tests/ -q`:

```text
================ 277 passed, 38 warnings in 175.05s ================
```

All 277 unit and integration tests are passing with zero failures.

---

## 3. Metric Evaluation Summary

| Parameter | Value |
| :--- | :--- |
| **Acoustic Speakers** | `NOT_TESTED` (File Missing) |
| **Visual Face Tracks** | `NOT_TESTED` (File Missing) |
| **Speaker-Face Association** | `NOT_TESTED` (File Missing) |
| **Active Speaker Lip-Sync** | `NOT_TESTED` (File Missing) |
| **Inactive Face Protection** | `NOT_TESTED` (File Missing) |
| **Speaker Voice Consistency** | `NOT_TESTED` (File Missing) |
| **Speaker Switching** | `NOT_TESTED` (File Missing) |
| **Pause Alignment** | `NOT_TESTED` (File Missing) |
| **Phoneme-Level Accuracy** | `NOT_MEASURED` |

---

## 4. Final Flags

```ini
TWO_PERSON_VIDEO_TEST_COMPLETED = FALSE
TWO_SPEAKERS_DETECTED = NOT_TESTED
TWO_FACES_DETECTED = NOT_TESTED
SPEAKER_FACE_ASSOCIATION_VALIDATED = NOT_TESTED
ACTIVE_SPEAKER_SWITCHING_VALIDATED = NOT_TESTED
INACTIVE_FACE_PROTECTION_VALIDATED = NOT_TESTED
VOICE_ROUTING_VALIDATED = NOT_TESTED
PAUSE_ALIGNMENT_VALIDATED = NOT_TESTED
VISUAL_LIPSYNC_TIMING_MEASURED = NOT_TESTED
AUDIO_VIDEO_VALIDATED = NOT_TESTED
FULL_TEST_SUITE_PASSING = TRUE
```

```ini
RECOMMENDED_NEXT_ACTION = Provide or place the multi-speaker video file at 'test_videos/two_person_test.mp4' so the two-person validation run can execute.
```
