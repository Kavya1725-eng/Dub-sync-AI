# SECTION 10A — ROOT CAUSE ANALYSIS: LIP-SYNC FACE GENERATION / REPLACEMENT

**Date:** 2026-10-05  
**Project:** DubSync AI — OTT-Grade Multilingual Video Dubbing Pipeline  
**Module Audited:** `services/lipsync_service.py`, `services/lipsync/`, `services/visual_speaker_tracking_service.py`, `services/dubbing_pipeline.py`  
**Classification:** Root Cause Diagnosed & Architecture Correction Formulated  

---

## 1. Current Lip-Sync Provider

- **Active Provider:** `LipSyncService` / `Wav2LipProvider` (Neural architecture: `Wav2Lip-SD-GAN.pt` / `Wav2Lip-SD-GAN.pth`).
- **Device Target:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.4, FP16 Autocast).
- **Execution Mode:** Academic / Research Mode (Dual-mode license isolation per Section 9).

---

## 2. Input Frame Path

1. **Source Video:** Ingested container video (`.mp4` / `.mov` / `.mkv`) processed through `prepare_processing_video` (scaled / standardized container).
2. **Frame Streaming:** `cv2.VideoCapture` streams frames in batch chunks (`eff_batch_size=16` on GPU, `4` on CPU).
3. **Temporal Mapping:** Frame index $i$ maps to global timeline timestamp $t = t_{\text{offset}} + \frac{i}{\text{fps}}$.

---

## 3. Face Detection Method

- **Multi-Face Cascades & Trajectories:** `VisualSpeakerTrackingService` uses `cv2.CascadeClassifier` (`haarcascade_frontalface_default.xml`) combined with `FaceDetectorYN` (YuNet ONNX 5-point landmark detector) to detect all visible human faces per frame.
- **Single-Speaker Fallback:** `OpenCVFaceDetector` detects single face bounding boxes `(x1, y1, x2, y2)`.

---

## 4. Face Tracking Method

- **Tracker:** `VisualSpeakerTrackingService` builds persistent trajectories (`FACE_TRACK_01`, `FACE_TRACK_02`, ...) using Intersection over Union (IoU) spatial matching with temporal windowing (`MAX_FRAME_GAP = 15`) and gap interpolation across frames.

---

## 5. Active-Speaker Selection

- **Turn Association:** `VisualSpeakerTrackingService.get_active_speaker_association_at_timestamp()` matches acoustic diarization timestamps from `diarization_segments` against active visual face trajectories.
- **Fail-Safe Gate:** If speech is ambiguous, overlapping, or speaker is off-screen, neural modification is skipped (`LIPSYNC_SKIPPED_AMBIGUOUS` or `LIPSYNC_SKIPPED_NO_FACE`), returning the untouched original frame.

---

## 6. Mouth ROI Selection in Previous Implementation

- **Flaw in Previous Version:** The previous implementation did **NOT** isolate a true mouth ROI. Instead, it took the **entire face bounding box** `(x1, y1, x2, y2)` and resized the entire face crop to $96 \times 96$ pixels for neural inference.

---

## 7. Neural Model Input

- **Generator Input:** Concatenation of masked face and reference face:
  $$\text{Input Tensor} = [\text{Face}_{96\times 96} \text{ with bottom half zeroed}, \text{Face}_{96\times 96}] \in \mathbb{R}^{6 \times 96 \times 96}$$
  alongside 80-channel Mel-spectrogram audio chunk $\mathbb{R}^{1 \times 80 \times 16}$.

---

## 8. Neural Model Output

- **Model Output:** PyTorch forward pass generates a $3 \times 96 \times 96$ RGB tensor.
- **Critical Nature of Output:** The neural model synthesizes an **entire reconstructed lower face** at $96 \times 96$ resolution based on the Oxford LRS2 dataset training distribution. This includes synthetic skin texture, synthetic chin shape, synthetic jawline contours, and low-resolution facial features.

---

## 9. How the Output Was Composited Back (Previous Flawed Implementation)

In `services/lipsync_service.py` (lines 1378–1418):
1. The $96 \times 96$ generated face was upscaled to the entire face bounding box size $(bw, bh)$ via Lanczos4.
2. A simplistic vertical linear ramp mask was built:
   - `start_row = int(bh * 0.42)`
   - `full_row = int(bh * 0.54)`
   - `mask[start_row:full_row, :] = ramp`
   - `mask[full_row:, :] = 1.0`
3. This mask was applied across the **entire horizontal width** of the face bounding box.
4. `blended_frame[y1:y2, x1:x2] = (mask * gen_face_resized + (1 - mask) * orig_crop)`

---

## 10. Does Current Implementation Replace Complete Face or Only Mouth?

- **Previous Implementation:** **REPLACED THE COMPLETE LOWER HALF OF THE FACE** (58% of vertical height and 100% of horizontal width).
- **Consequence:** 
  1. Replaced the actor's real jawline, chin, lower cheeks, facial hair, skin pores, and complexion with synthetic pixels from the 96x96 neural model.
  2. In single-speaker heuristic mode, replaced a massive $50\% \times 50\%$ block of the video frame.
  3. Made the actor look like a completely different, synthetic person pasted over the original head.

---

## 11. Exact Source Code Responsible for Unwanted Face Replacement

Located in [`services/lipsync_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1382-L1418):
```python
# FLAW: Entire lower face (from 42% down to 100%) across 100% width was overwritten
mask = np.zeros((bh, bw), dtype=np.float32)
start_row = int(bh * 0.42)
full_row = int(bh * 0.54)
if full_row > start_row:
    ramp = np.linspace(0.0, 1.0, full_row - start_row, dtype=np.float32)
    mask[start_row:full_row, :] = ramp[:, np.newaxis]
    mask[full_row:, :] = 1.0
else:
    mask[start_row:, :] = 1.0
```

---

## 12. Recommended Correction (Section 10A Architecture)

1. **Original Frame Preservation:** `final_frame = original_frame.copy()` as the immutable base canvas.
2. **Precise Mouth & Lip Contour Mask:**
   - Detect 5-point facial landmarks via YuNet / facial anatomical geometry (nose tip, mouth corners, chin).
   - Constrain the modification mask strictly to an **elliptical / polygonal mouth region**:
     - Horizontal bounds: Mouth corners with a small adaptive 15–20% margin (cheeks remain 100% original).
     - Vertical bounds: Sub-nasal philtrum (below nose tip) down to mental crease (above chin). Chin and jawline remain 100% original.
   - Apply smooth 2D Gaussian feathering ($k \approx 11\text{–}15\text{px}$) so only the lip vermilion and immediate oral margin blend seamlessly.
3. **Restricted Neural Compositing:**
   - Upsample the neural mouth output with Lanczos-4.
   - Extract **only** the mouth region pixels.
   - Composite **only** within the feathered mouth mask:
     $$\text{final\_frame}[y, x] = \text{mask}[y, x] \cdot \text{gen\_mouth}[y, x] + (1 - \text{mask}[y, x]) \cdot \text{orig\_frame}[y, x]$$
   - 100% of eyes, eyebrows, nose, forehead, cheeks, jawline, chin, hair, body, clothing, and background are preserved untouched from the original frame.
4. **Active-Speaker Enforced Routing:** Only the verified speaking person's mouth is modified; inactive co-present actors have 0 pixel changes across their entire face and body.
