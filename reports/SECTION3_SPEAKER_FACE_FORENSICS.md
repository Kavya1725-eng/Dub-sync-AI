# SECTION 3: SPEAKER → FACE ASSOCIATION FORENSIC AUDIT REPORT

**Audit Date:** 2026-10-04  
**Subsystem:** Persistent Acoustic Identity & Visual Face Track Association  
**Target Media:** `test_videos/two_person_test.mp4`  

---

## 1. Executive Summary

This forensic audit analyzes the separation and binding mechanisms between **Acoustic Speaker Identity** (`speaker_id`) and **Visual Face Trajectories** (`face_track_id`) across DubSync AI's processing pipeline:

```
Acoustic Domain                                     Visual Domain
+-----------------------+                           +-----------------------+
|  Audio Waveform (WAV) |                           | Video Stream (MP4)    |
+-----------+-----------+                           +-----------+-----------+
            |                                                   |
            v                                                   v
+-----------------------+                           +-----------------------+
| Diarization & Clust.  |                           | Face Detection (Haar) |
| (MFCC / PyAnnote)     |                           | & Spatial IoU Tracker |
+-----------+-----------+                           +-----------+-----------+
            |                                                   |
            v                                                   v
+-----------------------+                           +-----------------------+
|  Persistent Speaker   |                           | Visual Face Tracks    |
|  SPEAKER_00, 01       |                           | FACE_TRACK_01, 02...  |
+-----------+-----------+                           +-----------+-----------+
            \                                                   /
             \                 Multi-Signal                    /
              \---------> Temporal / Confidence <-------------/
                          Association Layer
                                  |
                                  v
                      +-----------------------+
                      | Active Face ROI Gated |
                      | Neural Lip-Sync Synth |
                      +-----------------------+
```

---

## 2. Forensic Audit Matrix

| Audit Question | Audit Finding & Implementation Mechanism | Status |
|---|---|:---:|
| **1. Speaker ID Generation** | `SpeakerDiarizationService` generates `SPEAKER_00`, `SPEAKER_01` via PyAnnote neural diarization or 64-dim MFCC / spectral centroid agglomerative clustering with silhouette optimization. | **VERIFIED** |
| **2. Face-Track ID Generation** | `VisualSpeakerTrackingService` generates sequential IDs (`FACE_TRACK_01`, `FACE_TRACK_02`) via spatial IoU tracking ($IoU \ge 0.30$) across video frames. | **VERIFIED** |
| **3. Speaker $\rightarrow$ Face Mapping** | Temporal overlap between acoustic diarization intervals and face detection frames. Multi-track mapping assigns $N$ visual tracks to a single persistent speaker. | **VERIFIED** |
| **4. Global Scope Across Video** | Speaker IDs and visual tracks are tracked across the full video duration (87.53s in validation clip). | **VERIFIED** |
| **5. Camera-Cut Survival** | When camera cuts occur (e.g., Host $\leftrightarrow$ Guest shot-reverse-shot), new visual tracks are bound to the existing speaker ID based on active diarization timing. | **VERIFIED** |
| **6. Segment Boundary Survival** | `SpeakerVoiceRegistry` caches global speaker records, embeddings, and assigned TTS voice profiles across partitions (10m + 10m + 5m). | **VERIFIED** |
| **7. Temporary Disappearance** | Frame gaps within `MAX_FRAME_GAP` (15 frames) are bridged via linear bounding box interpolation; re-entries start new linked tracks. | **VERIFIED** |
| **8. Speaker ID Reuse Prevention**| Distinct acoustic clusters maintain distinct IDs; cross-segment cosine matching ($sim \ge 0.80$) prevents duplicate IDs. | **VERIFIED** |
| **9. Face ID Reuse Prevention** | Sequential monotonically increasing track indices prevent identifier collisions. | **VERIFIED** |
| **10. Misassignment Protection** | Wrong-face threshold gating skips lip-sync when association confidence $< 0.50$ or when the active speaker is off-screen. | **VERIFIED** |
| **11. Appearance vs Acoustic** | Zero demographic or visual gender inference. Speaker identity and voice routing are determined 100% from acoustic audio features. | **VERIFIED** |

---

## 3. Key Architectural Principles

1. **Strict Separation of ID Spaces:**
   - `speaker_id` $\neq$ `face_track_id`.
   - `SPEAKER_00` may be associated with multiple visual tracks: `[FACE_TRACK_01, FACE_TRACK_03, FACE_TRACK_07]`.
2. **Multi-Signal Association Confidence:**
   $$C = w_{\text{diar}} S_{\text{diar}} + w_{\text{cont}} S_{\text{cont}} + w_{\text{vis}} S_{\text{vis}} + w_{\text{mouth}} S_{\text{mouth}}$$
3. **Fail-Safe Wrong-Face Protection:**
   If $C < 0.50$, neural lip-sync is skipped (`LIPSYNC_SKIPPED_LOW_CONFIDENCE`), preserving original frame pixels.
