"""
DubSync AI - Section 4B Quick Real4 Dual-Face Verification
Script: scripts/verify_section4b_dual_face_real4.py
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


def scan_real4_video():
    print("=" * 80)
    print("DUBSYNC AI — SECTION 4B: REAL4 DUAL-FACE MEDIA FORENSIC INSPECTION")
    print("=" * 80)

    video_path = Path("test_videos/section4b_dual_face_real4.mp4")
    if not video_path.exists():
        print(f"ERROR: Video not found at {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = round(total_frames / max(1.0, fps), 2)
    file_size_mb = round(os.path.getsize(str(video_path)) / (1024 * 1024), 2)

    print(f"Video File        : {video_path.resolve()}")
    print(f"File Size         : {file_size_mb} MB ({os.path.getsize(str(video_path))} bytes)")
    print(f"Container Res     : {w}x{h}")
    print(f"Frame Rate (FPS)  : {fps:.2f} FPS")
    print(f"Total Frames      : {total_frames}")
    print(f"Duration          : {duration_s:.2f} s")

    evidence_dir = Path("reports/section4b_evidence_real4")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = evidence_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    timeline_dir = evidence_dir / "timeline"
    timeline_dir.mkdir(parents=True, exist_ok=True)

    # Initialize YuNet face detector
    model_path = "models/checkpoints/face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config='',
        input_size=(w, h),
        score_threshold=0.55,
        nms_threshold=0.3,
        top_k=5000
    )

    all_detections = []
    frames_with_ge_2 = []
    face_counts = []

    print("\n[Scanning All Video Frames for Human Faces with YuNet...]")
    for idx in range(total_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp = round(idx / max(1.0, fps), 3)
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)

        valid_boxes = []
        if faces is not None:
            for face in faces:
                bx, by, bw, bh = face[:4]
                conf = face[-1]
                if conf >= 0.55 and bw >= 30 and bh >= 30:
                    valid_boxes.append({
                        "bbox": (int(bx), int(by), int(bx + bw), int(by + bh)),
                        "confidence": float(conf)
                    })

        fc = len(valid_boxes)
        face_counts.append(fc)
        all_detections.append(valid_boxes)

        # Save timeline sample every 60 frames
        if idx % 60 == 0:
            cv2.imwrite(str(timeline_dir / f"frame_{idx:04d}.jpg"), frame)

        if fc >= 2:
            frames_with_ge_2.append((idx, timestamp, valid_boxes))
            if len(frames_with_ge_2) <= 15:
                # Save annotated full frame
                annotated = frame.copy()
                for i, b_info in enumerate(valid_boxes):
                    x1, y1, x2, y2 = b_info["bbox"]
                    conf = b_info["confidence"]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, f"Face {i+1} ({conf:.2f})", (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imwrite(str(evidence_dir / f"real4_multiface_frame_{idx:04d}.jpg"), annotated)

                # Save crops of each face
                for i, b_info in enumerate(valid_boxes):
                    x1, y1, x2, y2 = b_info["bbox"]
                    x1_c = max(0, x1)
                    y1_c = max(0, y1)
                    x2_c = min(w, x2)
                    y2_c = min(h, y2)
                    crop = frame[y1_c:y2_c, x1_c:x2_c]
                    cv2.imwrite(str(crops_dir / f"f{idx:04d}_face{i+1}.jpg"), crop)

    cap.release()

    max_simultaneous = max(face_counts) if face_counts else 0
    count_ge_2 = len(frames_with_ge_2)
    pct_ge_2 = round((count_ge_2 / max(1, len(face_counts))) * 100, 2)

    print(f"\nTotal Frames Analyzed : {len(face_counts)}")
    print(f"Max Detected Faces    : {max_simultaneous}")
    print(f"Frames with >= 2 Dets : {count_ge_2} ({pct_ge_2}%)")
    if frames_with_ge_2:
        print(f"First multi-face frames: {[x[0] for x in frames_with_ge_2[:5]]}")
        print(f"Timestamps             : {[round(x[1], 2) for x in frames_with_ge_2[:5]]}")

    return {
        "video_path": str(video_path),
        "file_size_bytes": os.path.getsize(str(video_path)),
        "file_size_mb": file_size_mb,
        "resolution": f"{w}x{h}",
        "fps": fps,
        "total_frames": len(face_counts),
        "duration_seconds": duration_s,
        "max_detected_faces": max_simultaneous,
        "frames_with_ge_2": count_ge_2,
        "percentage_ge_2": pct_ge_2,
        "multi_face_frames": [x[0] for x in frames_with_ge_2]
    }


if __name__ == "__main__":
    scan_real4_video()
