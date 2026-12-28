"""
DubSync AI - Multi-Face Video Candidate Scanner
Script: scripts/inspect_multiface_candidates.py
Scans video files in test_videos/ and uploads/ to detect if any contain simultaneous co-present faces (>1 face in the same frame).
"""

import os
import sys
from pathlib import Path
import cv2

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.visual_speaker_tracking_service import VisualSpeakerTrackingService


def scan_candidate_videos():
    tracker = VisualSpeakerTrackingService()
    
    candidate_paths = []
    if Path("test_videos").exists():
        candidate_paths.extend(list(Path("test_videos").glob("*.mp4")))
    if Path("uploads").exists():
        candidate_paths.extend(list(Path("uploads").glob("*.mp4"))[:30])

    print(f"Scanning {len(candidate_paths)} candidate videos for simultaneous co-present faces...")

    results = []

    for vid in candidate_paths:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        max_simultaneous_faces = 0
        frames_with_multi_faces = 0
        sampled_frames = 0

        # Sample 1 frame every 15 frames
        step = max(1, int(fps * 0.5))
        f_idx = 0

        while f_idx < frame_count and sampled_frames < 200:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            bboxes = tracker.detect_faces_in_frame(frame)
            face_cnt = len(bboxes)
            # Default fallback box is returned if 0 cascade matches; filter real cascade detections
            if tracker.cascade is not None and not tracker.cascade.empty():
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                real_faces = tracker.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(int(h*0.08), int(w*0.08)))
                face_cnt = len(real_faces)
            
            if face_cnt > max_simultaneous_faces:
                max_simultaneous_faces = face_cnt
            if face_cnt >= 2:
                frames_with_multi_faces += 1

            sampled_frames += 1
            f_idx += step

        cap.release()

        res_info = {
            "path": str(vid),
            "resolution": f"{w}x{h}",
            "fps": round(fps, 2),
            "duration_s": round(frame_count / max(1.0, fps), 2),
            "max_simultaneous_faces": max_simultaneous_faces,
            "frames_with_multi_faces": frames_with_multi_faces
        }
        results.append(res_info)
        print(f"  [{vid.name}] Max simultaneous faces: {max_simultaneous_faces} ({frames_with_multi_faces} sampled frames with >=2 faces)")

    print("\nScan Completed.")


if __name__ == "__main__":
    scan_candidate_videos()
