# SECTION 4B: QUICK REAL3 DUAL-FACE VIDEO CHECK REPORT

**Validation Date:** 2026-10-04  
**Evaluated Media File:** `test_videos/section4b_dual_face_real3.mp4`  
**File Size:** 5.95 MB (6,235,029 bytes)  
**Host Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.4)  
**Final Status:** `SECTION4B_VIDEO_CHECK = BLOCKED`  

---

## 1. Measured Media Characteristics

```
================================================================================
SECTION 4B REAL3 QUICK MEDIA FORENSICS:
================================================================================
1. Total Frames                               : 960 frames
2. Duration                                   : 31.63 s
3. Resolution                                 : 848 x 392
4. Frame Rate (FPS)                           : 30.35 FPS
5. Maximum Simultaneous HUMAN Faces in 1 Frame: 1
6. Number of Frames with >= 2 REAL HUMAN Faces: 0 frames (0.0%)
7. Raw Detector Detections (>= 2 boxes)       : 22 frames (2.29%)
8. Forensic Identification of Face 2          : Speaker's moving hand / open palm gesture
9. SECTION4B_VIDEO_CHECK                      : BLOCKED
================================================================================
```

---

## 2. Forensic Human Verification & Crop Analysis

A complete frame-by-frame scan with OpenCV YuNet face detector was conducted across all 960 frames:

1. **Video Content & Composition:**
   * The video depicts a **single individual** (male speaker in a black polo shirt with dark beard) sitting in front of curtains speaking into a microphone.
   * There are no other people present or visible anywhere in the video.

2. **Analysis of Secondary Bounding Boxes (Face 2):**
   * The automated detector initially registered a second candidate bounding box in 22 frames (e.g., frames 186, 189, 190, 207, 209, 556, 557, 563).
   * **Visual Crop Audit:** High-resolution inspection of the crops ([`crops/f0186_face2.jpg`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/section4b_evidence_real3/crops/f0186_face2.jpg), [`crops/f0556_face2.jpg`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/section4b_evidence_real3/crops/f0556_face2.jpg)) clearly shows that `Face 2` is the speaker's **hand/fingers/open palm** gesturing in the foreground while talking.
   * No second human face is co-present.

3. **Representative Evidence Frames:**
   * Archival evidence saved in [`reports/section4b_evidence_real3/`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/section4b_evidence_real3/):
     - `real3_multiface_frame_0186.jpg`: Annotated frame showing Face 1 (Speaker's face) and Face 2 (Speaker's raised hand).
     - `real3_multiface_frame_0556.jpg`: Annotated frame showing Face 1 (Speaker's face) and Face 2 (Speaker's open palm).
     - `timeline/frame_0000.jpg` to `frame_0900.jpg`: Full chronological timeline verifying solo single-person framing.

---

## 3. Final Decision

```ini
SECTION4B_VIDEO_CHECK = BLOCKED
```

### Reason:
Under the strict rule (*"Do not count objects, posters, clocks, ornaments, pictures, mannequins, or other non-human regions as human faces"*), `section4b_dual_face_real3.mp4` contains exactly **1 human being**. 

To pass the Section 4B video check, a video containing **at least 2 distinct human beings physically visible in the same frame simultaneously** is required.
