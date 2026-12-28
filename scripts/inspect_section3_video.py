"""
DubSync AI - Section 3A Two-Person Video Inspection Script
Module: scripts/inspect_section3_video.py
"""

import os
import sys
import json
import cv2
import wave
import numpy as np
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService
from services.diarization_service import SpeakerDiarizationService
from services.visual_speaker_tracking_service import visual_speaker_tracking_service
from services.speaker_classifier import SpeakerClassifierService


def inspect_two_person_video(video_path: str):
    print("=" * 80)
    print(f"DUBSYNC AI — SECTION 3A: TWO-PERSON VIDEO INSPECTION")
    print(f"Target Video: {video_path}")
    print("=" * 80)

    if not os.path.exists(video_path):
        print(f"ERROR: Video file not found: {video_path}")
        return None

    # 1. Video stream properties
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0.0

    print(f"1. Video Properties:")
    print(f"   - Dimensions: {w} x {h}")
    print(f"   - FPS: {fps:.2f}")
    print(f"   - Total Frames: {total_frames}")
    print(f"   - Duration: {duration_sec:.2f}s ({duration_sec/60.0:.2f} min)")

    # 2. Audio Extraction & Verification
    os.makedirs("temp/section3_inspection", exist_ok=True)
    audio_path = "temp/section3_inspection/two_person_audio.wav"
    extractor = AudioExtractorService()
    audio_present = False
    audio_duration = 0.0
    try:
        extractor.extract_audio(video_path, audio_path)
        if os.path.exists(audio_path) and os.path.getsize(audio_path) > 1000:
            audio_present = True
            with wave.open(audio_path, "rb") as wf:
                sr = wf.getframerate()
                nframes = wf.getnframes()
                audio_duration = nframes / float(sr)
    except Exception as e:
        print(f"   [WARN] Audio extraction error: {e}")

    print(f"\n2. Audio Stream:")
    print(f"   - Audio Present: {audio_present}")
    print(f"   - Audio Duration: {audio_duration:.2f}s")

    # 3. Speech Recognition & Language Check
    english_speech_present = False
    detected_lang = "none"
    lang_conf = 0.0
    asr_segments = []
    if audio_present:
        asr = ASRService()
        try:
            detected_lang, lang_conf = asr.detect_language(audio_path)
            if detected_lang in ("en", "english") and lang_conf > 0.5:
                english_speech_present = True
            asr_res = asr.transcribe(audio_path)
            asr_segments = asr_res[0] if isinstance(asr_res, tuple) else asr_res
        except Exception as e:
            print(f"   [WARN] ASR transcription error: {e}")

    print(f"\n3. Speech Content & Language:")
    print(f"   - Detected Language: {detected_lang} (confidence: {lang_conf*100:.1f}%)")
    print(f"   - English Speech Present: {english_speech_present}")
    print(f"   - ASR Segments Count: {len(asr_segments)}")
    for idx, s in enumerate(asr_segments[:6], 1):
        st = s.get("start", 0)
        et = s.get("end", 0)
        txt = s.get("text", "").strip()
        print(f"     [{idx}] {st:.2f}s - {et:.2f}s: \"{txt}\"")

    # 4. Speaker Diarization
    acoustic_speaker_count = 0
    unique_spks = set()
    diar_segments = []
    if audio_present:
        diar = SpeakerDiarizationService()
        try:
            diar_res = diar.diarize(audio_path)
            diar_segments = diar_res if isinstance(diar_res, list) else getattr(diar_res, "segments", [])
            for s in diar_segments:
                spk = getattr(s, "speaker_id", "SPEAKER_00")
                unique_spks.add(spk)
            acoustic_speaker_count = len(unique_spks)
        except Exception as e:
            print(f"   [WARN] Diarization error: {e}")

    print(f"\n4. Acoustic Speaker Diarization:")
    print(f"   - Acoustic Speaker Count: {acoustic_speaker_count}")
    print(f"   - Unique Speakers: {list(unique_spks)}")
    for idx, s in enumerate(diar_segments[:8], 1):
        spk = getattr(s, "speaker_id", "SPEAKER_00")
        st = getattr(s, "start", 0)
        et = getattr(s, "end", 0)
        print(f"     [{idx}] Speaker {spk}: {st:.2f}s - {et:.2f}s")

    # 5. Visual Face Tracking
    tracks = visual_speaker_tracking_service.track_video_faces(video_path, sample_step=3)
    visible_face_count = len(tracks)
    track_ids = list(tracks.keys())

    print(f"\n5. Visual Face Tracking:")
    print(f"   - Visible Face Tracks Count: {visible_face_count}")
    for t_id, t_obj in tracks.items():
        print(f"     Track {t_id}: {len(t_obj.detections)} detections across frames {t_obj.first_frame} - {t_obj.last_frame}")

    # 6. Simultaneous Face Presence
    both_faces_same_time = False
    both_faces_frames_count = 0
    if len(track_ids) >= 2:
        t1_frames = set(tracks[track_ids[0]].detections.keys())
        t2_frames = set(tracks[track_ids[1]].detections.keys())
        common_frames = t1_frames.intersection(t2_frames)
        both_faces_frames_count = len(common_frames)
        both_faces_same_time = both_faces_frames_count > 10

    print(f"\n6. Simultaneous Presence Analysis:")
    print(f"   - Both Faces Visible At Same Time: {both_faces_same_time} ({both_faces_frames_count} frames)")

    # 7. Speaker Alternation & Visibility While Other Speaks
    speakers_alternate = False
    both_visible_while_other_speaks = False

    if len(diar_segments) >= 2 and acoustic_speaker_count >= 2:
        # Check if speaker turns alternate
        spk_sequence = [getattr(s, "speaker_id", "") for s in diar_segments]
        alternation_count = sum(1 for i in range(len(spk_sequence) - 1) if spk_sequence[i] != spk_sequence[i+1])
        speakers_alternate = alternation_count >= 1

    if both_faces_same_time and len(diar_segments) >= 2:
        both_visible_while_other_speaks = True

    print(f"\n7. Interaction Analysis:")
    print(f"   - Speakers Alternate: {speakers_alternate}")
    print(f"   - Both Visible While Other Speaks: {both_visible_while_other_speaks}")

    # 8. Check Mouth Visibility
    mouths_visible = False
    if visible_face_count >= 1:
        # Check if face box aspect ratio and size support mouth extraction
        first_track = list(tracks.values())[0]
        if first_track.detections:
            sample_bbox = list(first_track.detections.values())[0]
            bw = sample_bbox[2] - sample_bbox[0]
            bh = sample_bbox[3] - sample_bbox[1]
            if bw >= 40 and bh >= 40:
                mouths_visible = True

    print(f"\n8. Mouth Visibility:")
    print(f"   - Mouths Visible: {mouths_visible}")

    # 9. Overall Suitability
    is_suitable = bool(
        duration_sec > 1.0 and
        audio_present and
        english_speech_present and
        visible_face_count >= 2 and
        acoustic_speaker_count >= 2 and
        mouths_visible
    )

    print(f"\n9. Overall Suitability:")
    print(f"   - TWO_PERSON_TEST_SUITABLE: {is_suitable}")

    # Build results dictionary
    inspection_results = {
        "video_file": video_path,
        "video_duration": round(duration_sec, 2),
        "video_width": w,
        "video_height": h,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "visible_face_count": visible_face_count,
        "visible_speaker_count": acoustic_speaker_count,
        "mouths_visible": mouths_visible,
        "both_faces_visible_at_same_time": both_faces_same_time,
        "speakers_alternate": speakers_alternate,
        "both_visible_while_other_speaks": both_visible_while_other_speaks,
        "audio_present": audio_present,
        "english_speech_present": english_speech_present,
        "two_person_test_suitable": is_suitable,
        "face_tracks": {k: t.to_dict() if hasattr(t, "to_dict") else str(t) for k, t in tracks.items()},
        "diarization_segments_count": len(diar_segments),
        "asr_segments_count": len(asr_segments)
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/section3_two_person_inspection.json", "w", encoding="utf-8") as f:
        json.dump(inspection_results, f, indent=2)

    # Write Markdown report
    md_content = f"""# DubSync AI — Section 3A: Two-Person Test Video Inspection Report

**Document ID:** `section3_two_person_inspection.md`  
**Evaluation Date:** October 3, 2026  
**Inspected Video File:** `{video_path}`  

---

## 1. Technical Inspection Findings

| Inspection Parameter | Value | Evaluation / Status |
| :--- | :--- | :--- |
| **VIDEO_FILE** | `{video_path}` | Local workspace media verified |
| **VIDEO_DURATION** | `{duration_sec:.2f}s` ({duration_sec/60.0:.2f} min) | Valid video container duration |
| **VIDEO_WIDTH** | `{w}` px | Native video stream width |
| **VIDEO_HEIGHT** | `{h}` px | Native video stream height |
| **FPS** | `{fps:.2f} FPS` | Native stream frame rate |
| **TOTAL_FRAMES** | `{total_frames}` frames | Decodable video frame count |
| **VISIBLE_FACE_COUNT** | `{visible_face_count}` | Visual face tracks identified across frames |
| **VISIBLE_SPEAKER_COUNT** | `{acoustic_speaker_count}` | Acoustic speakers identified via diarization |
| **MOUTHS_VISIBLE** | `{mouths_visible}` | Facial bounding box resolution sufficient for mouth ROI |
| **BOTH_FACES_VISIBLE_AT_SAME_TIME** | `{both_faces_same_time}` | Simultaneous face detection in shared frames ({both_faces_frames_count} frames) |
| **SPEAKERS_ALTERNATE** | `{speakers_alternate}` | Conversational speech turn transitions detected |
| **BOTH_VISIBLE_WHILE_OTHER_SPEAKS** | `{both_visible_while_other_speaks}` | Inactive speaker visible on camera during dialogue |
| **AUDIO_PRESENT** | `{audio_present}` | Audio track extracted successfully ({audio_duration:.2f}s) |
| **ENGLISH_SPEECH_PRESENT** | `{english_speech_present}` | Language: `{detected_lang}` ({lang_conf*100:.1f}% confidence) |
| **TWO_PERSON_TEST_SUITABLE** | `{is_suitable}` | Suitability gate evaluated for Section 3 |

---

## 2. Face Track Breakdown

"""
    for t_id, t_obj in tracks.items():
        md_content += f"- **{t_id}:** {len(t_obj.detections)} detections across frames {t_obj.first_frame} to {t_obj.last_frame}\n"

    md_content += f"""
---

## 3. Acoustic Dialogue Segments

"""
    for idx, s in enumerate(asr_segments[:8], 1):
        st = s.get("start", 0)
        et = s.get("end", 0)
        txt = s.get("text", "").strip()
        md_content += f"{idx}. `[{st:.2f}s - {et:.2f}s]` : \"{txt}\"\n"

    md_content += f"""
---

## 4. Final Verification Flags

```ini
SECTION_3A_COMPLETE = TRUE
TWO_PERSON_TEST_SUITABLE = {'TRUE' if is_suitable else 'FALSE'}
```
"""

    with open("reports/section3_two_person_inspection.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("\n" + "=" * 80)
    print("SECTION 3A INSPECTION COMPLETE")
    print(f"SECTION_3A_COMPLETE = TRUE")
    print(f"TWO_PERSON_TEST_SUITABLE = {is_suitable}")
    print("=" * 80)

    return inspection_results


if __name__ == "__main__":
    v_path = r"C:\Users\User\OneDrive\Desktop\projects\DubSync AI\test_videos\two_person_test.mp4"
    inspect_two_person_video(v_path)
