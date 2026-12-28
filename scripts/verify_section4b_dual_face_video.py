"""
DubSync AI - Section 4B Real Dual-Face Video Forensic Inspector
Script: scripts/verify_section4b_dual_face_video.py

Inspects test_videos/section4b_dual_face_real.mp4:
1. Container metadata (duration, resolution, fps, codec, audio presence).
2. Frame-by-frame human face detection and maximum simultaneous face count.
3. Acoustic speech transcription and diarization.
"""

import os
import sys
import json
import time
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure UTF-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService
from services.diarization_service import SpeakerDiarizationService
from services.visual_speaker_tracking_service import VisualSpeakerTrackingService


def inspect_dual_face_video():
    print("=" * 70)
    print("DUBSYNC AI — PHASE 1: SECTION 4B DUAL-FACE VIDEO VERIFICATION")
    print("=" * 70)

    video_path = Path("test_videos/section4b_dual_face_real.mp4")
    if not video_path.exists():
        print(f"ERROR: Video not found at {video_path}")
        sys.exit(1)

    extractor = AudioExtractorService()
    tracker = VisualSpeakerTrackingService()

    # 1. Container Metadata
    meta = extractor.get_media_metadata(str(video_path))
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = round(total_frames / max(1.0, fps), 2)
    file_size_mb = round(os.path.getsize(str(video_path)) / (1024 * 1024), 2)

    print(f"File Path           : {video_path.resolve()}")
    print(f"File Size           : {file_size_mb} MB")
    print(f"Container Resolution: {w}x{h}")
    print(f"Frame Rate (FPS)    : {fps:.2f} FPS")
    print(f"Total Frames        : {total_frames}")
    print(f"Duration            : {duration_s:.2f} s")
    print(f"Has Audio Stream    : {meta.get('has_audio', True)}")

    # 2. Frame-by-Frame Face Detection
    print("\n[Scanning Video Frames for Human Faces & Simultaneous Co-Presence...]")
    frame_face_counts = []
    frames_with_2plus_faces = []
    max_faces = 0

    evidence_dir = Path("reports/section4b_evidence")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp = round(f_idx / max(1.0, fps), 3)

        # Detect human faces
        bboxes = []
        if tracker.cascade is not None and not tracker.cascade.empty():
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = tracker.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(int(h * 0.08), int(w * 0.08))
            )
            for (x, y, fw, fh) in faces:
                bboxes.append((int(x), int(y), int(x + fw), int(y + fh)))

        fc = len(bboxes)
        frame_face_counts.append(fc)
        if fc > max_faces:
            max_faces = fc

        if fc >= 2:
            frames_with_2plus_faces.append({
                "frame_idx": f_idx,
                "timestamp": timestamp,
                "face_count": fc,
                "bboxes": bboxes
            })
            # Save first 3 multi-face evidence frames
            if len(frames_with_2plus_faces) <= 3:
                out_ev = frame.copy()
                for i, (x1, y1, x2, y2) in enumerate(bboxes):
                    cv2.rectangle(out_ev, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(out_ev, f"Face {i+1}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.imwrite(str(evidence_dir / f"simultaneous_faces_frame_{f_idx}.jpg"), out_ev)

        f_idx += 1

    cap.release()

    print(f"Total Frames Analyzed       : {len(frame_face_counts)}")
    print(f"Max Simultaneous Faces      : {max_faces}")
    print(f"Frames with >= 2 Faces      : {len(frames_with_2plus_faces)} ({(len(frames_with_2plus_faces)/max(1, len(frame_face_counts)))*100:.1f}%)")

    # 3. Audio & Acoustic Speaker Analysis
    print("\n[Extracting Audio & Diarizing Acoustic Speakers...]")
    temp_dir = Path("temp/section4b_validation")
    temp_dir.mkdir(parents=True, exist_ok=True)
    audio_path = str(temp_dir / "section4b_extracted_audio.wav")
    extractor.extract_audio(str(video_path), audio_path)

    asr = ASRService()
    diarization = SpeakerDiarizationService()

    trans_res = asr.transcribe_full(audio_path, accent="universal")
    asr_segs = trans_res.to_segments_list()
    diar_segs = diarization.diarize(audio_path, asr_segs)
    asr_segs = diarization.assign_speakers_to_asr_segments(asr_segs, diar_segs)
    unique_speakers = sorted(list(set(s.get("speaker_id", "SPEAKER_00") for s in asr_segs)))

    print(f"Detected Spoken Language    : {trans_res.language} (Confidence: {trans_res.language_confidence:.1%})")
    print(f"Total Speech Segments       : {len(asr_segs)}")
    print(f"Distinct Acoustic Speakers  : {len(unique_speakers)} ({unique_speakers})")

    # 4. Forensics Summary Report
    forensics_data = {
        "video_path": str(video_path),
        "file_size_mb": file_size_mb,
        "resolution": f"{w}x{h}",
        "fps": fps,
        "total_frames": total_frames,
        "duration_seconds": duration_s,
        "detected_language": trans_res.language,
        "acoustic_speakers": unique_speakers,
        "speech_segments_count": len(asr_segs),
        "max_simultaneous_faces": max_faces,
        "frames_with_2plus_faces_count": len(frames_with_2plus_faces),
        "simultaneous_face_requirement_met": bool(max_faces >= 2),
        "two_speaker_requirement_met": bool(len(unique_speakers) >= 2)
    }

    out_forensics = Path("reports/SECTION4B_SIMULTANEOUS_FACE_FORENSICS.json")
    with open(out_forensics, "w", encoding="utf-8") as f:
        json.dump(forensics_data, f, indent=2)

    print(f"\nSaved Forensics -> {out_forensics}")
    print("=" * 70)
    print(f"PHASE 1 VERDICT: Max Simultaneous Faces = {max_faces} | Distinct Speakers = {len(unique_speakers)}")
    print(f"SIMULTANEOUS FACE REQUIREMENT MET: {max_faces >= 2}")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dual_face_video()
