"""
DubSync AI - Section 4B Quick Real Dual-Face Check Only
Script: scripts/verify_section4b_dual_face_real2.py

Scans test_videos/section4b_dual_face_real2.mp4:
1. Total frames
2. Duration
3. Resolution
4. FPS
5. Maximum simultaneous human faces in any single frame
6. Number of frames containing >= 2 faces
7. Percentage of frames containing >= 2 faces
8. Saves representative frames where >= 2 faces are actually visible.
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


def check_real2_video(video_path_str: str = "test_videos/section4b_dual_face_real2.mp4"):
    print("=" * 70)
    print("DUBSYNC AI — SECTION 4B: QUICK REAL DUAL-FACE VIDEO CHECK")
    print("=" * 70)

    video_path = Path(video_path_str)
    if not video_path.exists():
        print(f"ERROR: Video not found at {video_path.resolve()}")
        print(f"Current working directory: {os.getcwd()}")
        print("SECTION4B_VIDEO_CHECK = BLOCKED (File Not Found)")
        return False

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = round(total_frames / max(1.0, fps), 2)
    file_size_mb = round(os.path.getsize(str(video_path)) / (1024 * 1024), 2)

    print(f"Video File        : {video_path.resolve()}")
    print(f"File Size         : {file_size_mb} MB")
    print(f"Resolution        : {w}x{h}")
    print(f"Frame Rate (FPS)  : {fps:.2f} FPS")
    print(f"Total Frames      : {total_frames}")
    print(f"Duration          : {duration_s:.2f} s")

    # Initialize YuNet face detector
    model_path = "models/checkpoints/face_detection_yunet_2023mar.onnx"
    if not os.path.exists(model_path):
        import urllib.request
        os.makedirs("models/checkpoints", exist_ok=True)
        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        urllib.request.urlretrieve(url, model_path)

    detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config='',
        input_size=(w, h),
        score_threshold=0.60,
        nms_threshold=0.3,
        top_k=5000
    )

    evidence_dir = Path("reports/section4b_evidence_real2")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    face_counts = []
    multi_face_frames = []

    print("\n[Scanning Video Frames with YuNet Face Detector (score_threshold=0.60)...]")
    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp = round(f_idx / max(1.0, fps), 3)
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)

        valid_bboxes = []
        if faces is not None:
            for face in faces:
                bx, by, bw, bh = face[:4]
                conf = face[-1]
                # Filter out tiny or extreme edge artifacts
                if conf >= 0.60 and bw >= 30 and bh >= 30:
                    valid_bboxes.append((int(bx), int(by), int(bx + bw), int(by + bh), float(conf)))

        fc = len(valid_bboxes)
        face_counts.append(fc)

        if fc >= 2:
            multi_face_frames.append({
                "frame_idx": f_idx,
                "timestamp": timestamp,
                "face_count": fc,
                "bboxes": valid_bboxes
            })
            # Save first 5 multi-face evidence frames
            if len(multi_face_frames) <= 5:
                annotated = frame.copy()
                for i, (x1, y1, x2, y2, conf) in enumerate(valid_bboxes):
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, f"Face {i+1} ({conf:.2f})", (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                out_path = evidence_dir / f"real2_multiface_frame_{f_idx:04d}.jpg"
                cv2.imwrite(str(out_path), annotated)

        f_idx += 1

    cap.release()

    max_faces = max(face_counts) if face_counts else 0
    count_ge_2 = len(multi_face_frames)
    pct_ge_2 = round((count_ge_2 / max(1, len(face_counts))) * 100, 2)

    print("\n" + "=" * 70)
    print("SECTION 4B REAL2 VIDEO SCAN RESULTS:")
    print("=" * 70)
    print(f"1. Total Frames                               : {len(face_counts)}")
    print(f"2. Duration                                   : {duration_s:.2f} s")
    print(f"3. Resolution                                 : {w}x{h}")
    print(f"4. FPS                                        : {fps:.2f}")
    print(f"5. Maximum Simultaneous Human Faces in 1 Frame: {max_faces}")
    print(f"6. Number of Frames with >= 2 Faces           : {count_ge_2}")
    print(f"7. Percentage of Frames with >= 2 Faces       : {pct_ge_2}%")

    passed = (max_faces >= 2) and (count_ge_2 > 0)
    verdict = "PASS" if passed else "BLOCKED"

    result_data = {
        "video_path": str(video_path),
        "file_size_mb": file_size_mb,
        "total_frames": len(face_counts),
        "duration_seconds": duration_s,
        "resolution": f"{w}x{h}",
        "fps": fps,
        "max_simultaneous_faces": max_faces,
        "frames_with_ge_2_faces": count_ge_2,
        "percentage_frames_with_ge_2_faces": pct_ge_2,
        "section4b_video_check": verdict
    }

    out_json = Path("reports/SECTION4B_REAL2_CHECK.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)

    print(f"\nSaved Report -> {out_json}")
    print(f"SECTION4B_VIDEO_CHECK = {verdict}")
    print("=" * 70)
    return passed


if __name__ == "__main__":
    check_real2_video()
