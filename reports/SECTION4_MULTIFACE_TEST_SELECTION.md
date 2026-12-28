# SECTION 4: MULTI-FACE TEST VIDEO SELECTION REPORT

**Evaluation Date:** 2026-10-04  
**Audit Purpose:** Identify Real Video Containing Simultaneous Co-Present Human Faces with Dialogue  
**Search Locations:** `test_videos/`, `uploads/`, `evaluation_dataset/`  

---

## 1. Executive Summary

A forensic scan of all 31 video containers stored within the DubSync AI repository was conducted to identify footage meeting the Section 4 criteria:
1. At least two human faces visible simultaneously in the same frame.
2. At least two distinct acoustic speakers with distinguishable turns.
3. English speech present for diarization and translation.
4. Unobstructed, frontal/near-frontal mouth ROIs suitable for automated visual tracking.

### Finding:
* **`test_videos/two_person_test.mp4`** (87.53s, 848x392 @ 29.95 FPS):
  * Contains **2 distinct acoustic speakers** (Host: Dr. Sheen Gurrib, Guest: Dr. Sana Sajan) with 31 shot transitions.
  * **Framing Structure:** Professional studio podcast edited in **shot-reverse-shot close-up cuts**.
  * **Simultaneous Co-Presence:** **0 frames** contain both subjects simultaneously on-screen.
* **`uploads/` Videos:**
  * Consist of single-speaker clips, fragmented testing chunks, or monologues. Zero multi-person wide shots or panel discussions.

---

## 2. Selection Audit Matrix

| Candidate Video | Resolution / FPS | Duration | Speaker Count | Simultaneous Faces in Same Frame | Selection Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| `two_person_test.mp4` | 848x392 @ 29.95 FPS | 87.53 s | 2 (Host / Guest) | **0 (Max: 1 face/frame)** | **UNSUITABLE for Simultaneous Co-Presence** |
| `06355ba6e62f49...mp4` | 1280x720 @ 30.00 FPS | 14.20 s | 1 (Single) | **0 (Max: 1 face/frame)** | **UNSUITABLE (Single speaker)** |
| `0933e249ea5944...mp4` | 1920x1080 @ 25.00 FPS | 28.50 s | 1 (Single) | **0 (Max: 1 face/frame)** | **UNSUITABLE (Single speaker)** |

---

## 3. Strict Truth-in-Metrics Policy

Per Section 4 specifications:
- **Zero Fabrication:** The system will **NOT** fabricate synthetic benchmark results or stitch two unrelated videos side-by-side to fake a dual-speaker wide shot.
- **Explicit Status:** Simultaneous single-frame multi-face validation on real video is formally classified as:
  ```
  SECTION 4 STATUS: BLOCKED (Pending Real Dual-Face Wide-Shot Footage)
  ```
- **Automated Harness Provided:** An automated unit test fixture (`tests/test_section4_multiface_validation.py`) has been authored to validate the algorithmic multi-face routing logic on multi-face frame structures.
