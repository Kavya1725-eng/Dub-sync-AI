"""
DubSync AI - Section 4B Deep Scan & Frame Inspection
Script: scripts/inspect_section4b_deep_scan.py
"""

import os
import sys
import json
from pathlib import Path
import cv2
import numpy as np

# Ensure UTF-8 output encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

video_path = "test_videos/section4b_dual_face_real.mp4"
model_path = "models/checkpoints/face_detection_yunet_2023mar.onnx"

cap = cv2.VideoCapture(video_path)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
duration = total_frames / max(1.0, fps)

print(f"Video: {video_path}")
print(f"Dimensions: {w}x{h}, FPS: {fps:.2f}, Frames: {total_frames}, Duration: {duration:.2f}s")

detector = cv2.FaceDetectorYN.create(
    model=model_path,
    config='',
    input_size=(w, h),
    score_threshold=0.35,
    nms_threshold=0.3,
    top_k=5000
)

evidence_dir = Path("reports/section4b_evidence")
evidence_dir.mkdir(parents=True, exist_ok=True)

face_counts = []
multi_face_frames = []
sample_frames = []

for idx in range(total_frames):
    ret, frame = cap.read()
    if not ret or frame is None:
        break
    
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    
    count = 0
    bboxes = []
    if faces is not None:
        for face in faces:
            bx, by, bw, bh = face[:4]
            conf = face[-1]
            if conf >= 0.40 and bw >= 20 and bh >= 20:
                count += 1
                bboxes.append((int(bx), int(by), int(bx + bw), int(by + bh), float(conf)))
    
    face_counts.append(count)
    if count >= 2:
        multi_face_frames.append((idx, idx / fps, bboxes))
        if len(multi_face_frames) <= 10:
            # Draw on frame and save
            annotated = frame.copy()
            for i, (x1, y1, x2, y2, conf) in enumerate(bboxes):
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, f"Face {i+1} ({conf:.2f})", (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(evidence_dir / f"multiface_detected_frame_{idx:04d}.jpg"), annotated)

    # Save periodic sample frames (every 250 frames) for visual reference
    if idx % 250 == 0:
        cv2.imwrite(str(evidence_dir / f"video_timeline_frame_{idx:04d}.jpg"), frame)

cap.release()

print(f"Deep scan complete.")
print(f"Frames with 0 faces: {face_counts.count(0)}")
print(f"Frames with 1 face : {face_counts.count(1)}")
print(f"Frames with 2 faces: {face_counts.count(2)}")
print(f"Frames with 3+ faces: {sum(1 for c in face_counts if c >= 3)}")
print(f"Max simultaneous faces: {max(face_counts) if face_counts else 0}")
print(f"Total multi-face frames (>=2): {len(multi_face_frames)}")
if multi_face_frames:
    print(f"First multi-face frames: {[f[0] for f in multi_face_frames[:5]]}")
    print(f"Timestamps: {[round(f[1], 2) for f in multi_face_frames[:5]]}")
