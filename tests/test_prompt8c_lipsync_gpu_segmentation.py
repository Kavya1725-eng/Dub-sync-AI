"""
DubSync AI - Prompt 8C Verification Test Suite
Module: tests/test_prompt8c_lipsync_gpu_segmentation.py

Validates all Prompt 8C objectives:
1. Genuine face detection (zero fabricated centered bbox on slides/blank frames).
2. Co-present multi-speaker visual mouth-motion association & silent-listener preservation.
3. Global partition offset frame mapping (Part 2 / Part 3 alignment) + GPU-first config defaults.
4. Mandatory 25-minute FFprobe upload validation & rejection (>1500s).
5. 8m / 15m / 20m / 25m (10+10+5) splitting with word/sentence boundary preservation & speaker continuity.
6. Final video integrity (black-frame rejection, A/V sync drift) and secured Result Page part preview/download.
"""

import io
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch
from werkzeug.datastructures import FileStorage

from app import create_app
from config import BaseConfig, TestingConfig
from database.db import db
from models.job import DubbingJob
from models.user import User
from services.device_manager import DeviceManager
from services.dubbing_pipeline import validate_final_video_file
from services.global_timeline_service import global_timeline_service
from services.lipsync_service import LipSyncService, OpenCVFaceDetector, Wav2Lip
from services.speaker_classifier import SpeakerClassifierService
from services.upload_service import VideoUploadService
from services.visual_speaker_tracking_service import VisualSpeakerTrackingService, VisualTrack
from services.voice_cloning.speaker_voice_registry import SpeakerVoiceRegistry
from utils.ffmpeg_utils import get_ffmpeg_executable


def _write_test_mp4(path: Path, frames: list, fps: float = 25.0, audio_wav: Path = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    ffmpeg = get_ffmpeg_executable()
    temp_avi = path.with_suffix(".raw.avi")
    writer = cv2.VideoWriter(str(temp_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    if audio_wav is not None and audio_wav.exists():
        cmd = [
            ffmpeg, "-y", "-i", str(temp_avi), "-i", str(audio_wav),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(path)
        ]
    else:
        cmd = [
            ffmpeg, "-y", "-i", str(temp_avi),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    temp_avi.unlink(missing_ok=True)
    assert res.returncode == 0 and path.exists(), f"FFmpeg write failed: {res.stderr}"


class TestPrompt8CFaceAndLipSync:
    """Prompt 8C Sections 3 & 4: Face detection honesty, mouth-motion tracking, and partition sync."""

    def test_01_no_fake_face_bbox_on_slides_and_blank_frames(self, tmp_path):
        """Non-face slides & blank frames return None / [] and remain untouched during Wav2Lip."""
        # Presentation slide with text-like rectangles & chart lines (no human face)
        slide = np.full((360, 640, 3), 240, dtype=np.uint8)
        cv2.rectangle(slide, (40, 30), (600, 90), (40, 60, 120), -1)
        cv2.putText(slide, "Q3 Architecture Review", (60, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.rectangle(slide, (80, 140), (260, 300), (180, 195, 215), -1)
        cv2.line(slide, (320, 280), (560, 160), (20, 120, 40), 4)

        blank = np.zeros((360, 640, 3), dtype=np.uint8)

        det = OpenCVFaceDetector()
        tracker = VisualSpeakerTrackingService()

        assert det.detect_face_bbox(slide) is None
        assert det.detect_face_bbox(blank) is None
        assert tracker.detect_faces_in_frame(slide) == []
        assert tracker.detect_faces_in_frame(blank) == []

        # Run LipSyncService on slide-only video -> must preserve untouched without throwing FaceDetectionError
        slide_vid = tmp_path / "slide_only.mp4"
        _write_test_mp4(slide_vid, [slide.copy() for _ in range(15)], fps=15.0)
        aud_wav = tmp_path / "dub.wav"
        sf.write(str(aud_wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

        chk_path = tmp_path / "wav2lip_test.pth"
        torch.save({"state_dict": Wav2Lip().state_dict()}, str(chk_path))

        out_vid = tmp_path / "slide_dubbed.mp4"
        svc = LipSyncService(checkpoint_path=str(chk_path), device="cpu", allow_fallback=False)
        res = svc.generate_lipsync(str(slide_vid), str(aud_wav), str(out_vid))

        assert res.modifies_mouth_pixels is False
        assert res.diagnostic_info["frames_animated"] == 0
        assert res.diagnostic_info["frames_preserved_untouched"] == 15
        assert out_vid.exists() and out_vid.stat().st_size > 0

    def test_02_copresent_multispeaker_mouth_motion_and_listener_preservation(self):
        """Mouth-ROI motion associates co-present faces accurately and protects listeners & uncertain turns."""
        tracker = VisualSpeakerTrackingService()

        # Two faces sitting co-present for frames 0..74 (25 fps = 3.0s)
        det_frames = [[(50, 50, 170, 210), (300, 50, 420, 210)] for _ in range(75)]
        confs = [[0.92, 0.91] for _ in range(75)]
        motions = []
        for f in range(75):
            if f < 25:        # 0.0-1.0s: Track 1 (left) moving mouth, Track 2 still
                motions.append([0.08, 0.004])
            elif f < 50:      # 1.0-2.0s: Silence
                motions.append([0.003, 0.003])
            else:             # 2.0-3.0s: Track 2 (right) moving mouth, Track 1 still
                motions.append([0.005, 0.09])

        tracker.build_visual_tracks(det_frames, frame_confidences=confs, frame_mouth_motions=motions)
        speaker_segments = [
            {"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.0, "confidence": 0.92},
            {"speaker_id": "SPEAKER_01", "start": 2.0, "end": 3.0, "confidence": 0.90},
        ]
        mapping = tracker.associate_speakers_with_visual_tracks(speaker_segments, fps=25.0)
        assert mapping["SPEAKER_00"] != mapping["SPEAKER_01"]

        # Verify left track got SPEAKER_00 & right track got SPEAKER_01
        t0 = tracker.tracks[mapping["SPEAKER_00"]].get_bbox(10)
        t1 = tracker.tracks[mapping["SPEAKER_01"]].get_bbox(60)
        assert t0[0] < 100 and t1[0] > 250

        # Active turn -> animates ONLY active speaker
        _, _, bbox_a, _, dec_a, _ = tracker.get_active_speaker_association_at_timestamp(0.4, 10, speaker_segments, mapping)
        assert dec_a == "LIPSYNC_APPLIED" and bbox_a[0] < 100

        # Silence pause -> listener faces untouched
        _, _, bbox_sil, _, dec_sil, _ = tracker.get_active_speaker_association_at_timestamp(1.5, 37, speaker_segments, mapping)
        assert dec_sil == "LIPSYNC_SKIPPED_SILENCE" and bbox_sil is None

        # Overlapping turn -> fails safe without animating wrong speaker
        ov_segs = [
            {"speaker_id": "SPEAKER_00", "start": 0.0, "end": 2.0, "confidence": 0.9},
            {"speaker_id": "SPEAKER_01", "start": 1.0, "end": 3.0, "confidence": 0.9},
        ]
        _, _, bbox_ov, _, dec_ov, _ = tracker.get_active_speaker_association_at_timestamp(1.5, 37, ov_segs, mapping)
        assert dec_ov == "LIPSYNC_SKIPPED_AMBIGUOUS" and bbox_ov is None

    def test_03_partitioned_global_offset_lipsync_alignment(self, tmp_path):
        """Part 2 (global_start_offset=600.0s) resolves visual tracks at global video frame index."""
        frame_img = np.full((120, 160, 3), 140, dtype=np.uint8)
        part2_vid = tmp_path / "part2.mp4"
        _write_test_mp4(part2_vid, [frame_img.copy() for _ in range(10)], fps=10.0)
        part2_aud = tmp_path / "part2.wav"
        sf.write(str(part2_aud), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

        chk_path = tmp_path / "wav2lip_p2.pth"
        torch.save({"state_dict": Wav2Lip().state_dict()}, str(chk_path))

        # Global visual track ONLY exists at frames 6000..6010 (i.e. t = 600.0s..601.0s at 10 fps)
        global_track = VisualTrack(
            track_id="FACE_TRACK_01",
            first_frame=6000,
            last_frame=6010,
            detections={f: (30, 20, 120, 100) for f in range(6000, 6011)},
            detection_confidences={f: 0.92 for f in range(6000, 6011)},
            associated_speaker_id="SPEAKER_00",
            association_confidence=0.90,
        )
        speaker_segs = [{"speaker_id": "SPEAKER_00", "target_start": 600.0, "target_end": 601.0, "confidence": 0.92}]

        svc = LipSyncService(checkpoint_path=str(chk_path), device="cpu", allow_fallback=False)
        out_vid = tmp_path / "part2_out.mp4"
        res = svc.generate_lipsync(
            str(part2_vid),
            str(part2_aud),
            str(out_vid),
            speaker_segments=speaker_segs,
            visual_tracks={"FACE_TRACK_01": global_track},
            speaker_to_track_map={"SPEAKER_00": "FACE_TRACK_01"},
            global_start_offset=600.0,
        )

        assert res.modifies_mouth_pixels is True
        assert res.diagnostic_info["frames_animated"] == 10


class TestPrompt8CGPUValidationSplittingAndUI:
    """Prompt 8C Sections 5, 6, 7, 8 & 9: GPU-first defaults, 25m upload, 10+10+5 & Result UI."""

    def test_04_gpu_first_config_and_honest_device_telemetry(self):
        """Windows defaults never pin CUDA models to CPU; telemetry records CPU usage & fallback reasons."""
        assert BaseConfig.DEVICE in ("cuda", "auto") or os.getenv("DEVICE")
        assert BaseConfig.WAV2LIP_DEVICE != "cpu" or os.getenv("WAV2LIP_DEVICE") == "cpu"

        sc = SpeakerClassifierService()
        assert sc.actual_inference_device == "cpu"
        assert "librosa" in sc.cpu_fallback_reason

        log_cloud = DeviceManager.log_model_execution("EdgeTTS", "GENERATING_SPEECH", 0.5, actual_device="cloud")
        assert log_cloud["actual_inference_device"] == "cloud"
        assert log_cloud["cpu_fallback_reason"] == "cloud_api_service"

    def test_05_25min_ffprobe_upload_validation(self, tmp_path):
        """Uploads >25 min (1500s) verified via FFprobe are rejected and cleaned up; <=25m accepted."""
        app = create_app(TestingConfig)
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        with app.app_context():
            db.create_all()
            up_svc = VideoUploadService(upload_folder=str(tmp_path / "uploads"), max_size_bytes=50 * 1024 * 1024)

            too_long = FileStorage(stream=io.BytesIO(b"FAKE_LONG_MP4_BYTES"), filename="long_talk.mp4", content_type="video/mp4")
            with patch("utils.ffmpeg_utils.probe_media_info", return_value={"duration": 1505.0, "has_video": True, "has_audio": True}):
                job, err = up_svc.process_and_save(file=too_long, target_language="hi")
            assert job is None
            assert err == "Maximum supported video duration is 25 minutes."
            assert list((tmp_path / "uploads").glob("*")) == []  # Deleted cleanly

            valid_25m = FileStorage(stream=io.BytesIO(b"FAKE_25M_MP4_BYTES"), filename="ok_25m.mp4", content_type="video/mp4")
            with patch("utils.ffmpeg_utils.probe_media_info", return_value={"duration": 1495.0, "has_video": True, "has_audio": True}):
                job_ok, err_ok = up_svc.process_and_save(file=valid_25m, target_language="kn")
            assert err_ok is None and job_ok is not None
            assert job_ok.duration_seconds == 1495.0
            db.session.remove()
            db.drop_all()

    def test_06_10_10_5_splitting_and_boundary_snapping(self):
        """8m, 15m, 20m, 25m partitions, sentence/word boundary snapping & voice continuity work cleanly."""
        # 1. Exact standard partition patterns (8m, 15m, 20m, 25m)
        p8 = global_timeline_service.compute_partitions(480.0)
        assert [round(p.duration_seconds) for p in p8] == [480]

        p15 = global_timeline_service.compute_partitions(900.0)
        assert [round(p.duration_seconds) for p in p15] == [600, 300]

        p20 = global_timeline_service.compute_partitions(1200.0)
        assert [round(p.duration_seconds) for p in p20] == [600, 600]

        p25 = global_timeline_service.compute_partitions(1500.0)
        assert [round(p.duration_seconds) for p in p25] == [600, 600, 300]

        # 2. Speech crossing 600s snaps cleanly to sentence end; speech crossing 1200s snaps to word pause
        speech_segs = [
            {"start": 596.0, "end": 603.5, "text": "Sentence crossing ten minute mark cleanly."},
            {
                "start": 1180.0,
                "end": 1225.0,
                "text": "Continuous speech across twenty minutes with word pause.",
                "words": [
                    {"word": "Continuous", "start": 1198.0, "end": 1199.5},
                    {"word": "speech", "start": 1199.6, "end": 1201.0},
                    {"word": "across", "start": 1202.4, "end": 1203.1},
                ],
            },
        ]
        snapped = global_timeline_service.compute_partitions(1500.0, speech_segments=speech_segs, boundary_window_sec=15.0)
        assert snapped[0].end_seconds == 603.5 and snapped[0].boundary_adjusted is True
        assert snapped[0].boundary_adjustment_reason == "snapped_to_straddling_sentence_end"
        assert snapped[1].start_seconds == 603.5
        assert snapped[1].end_seconds == 1201.7  # midpoint of [1201.0, 1202.4] word pause!
        assert snapped[1].boundary_adjustment_reason == "snapped_to_word_pause_gap"
        assert snapped[2].start_seconds == 1201.7 and snapped[2].end_seconds == 1500.0
        ok_int, errs = global_timeline_service.validate_partitions_integrity(snapped, 1500.0)
        assert ok_int, errs

        # 3. Speaker voice continuity across all 3 parts
        reg = SpeakerVoiceRegistry()
        rec_p1 = reg.register_or_update_speaker("job_25m", "SPEAKER_00", "kn", f0_mean=122.0, gender="male", speaker_index=0)
        rec_p3 = reg.get_speaker("job_25m", "SPEAKER_00")
        assert rec_p3.target_voice_id == rec_p1.target_voice_id

    def test_07_result_page_parts_display_and_secure_downloads(self, tmp_path):
        """Result page renders validated 10+10+5 part cards/previews and enforces user authorization."""
        app = create_app(TestingConfig)
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        app.config["OUTPUT_FOLDER"] = str(tmp_path / "outputs")
        client = app.test_client()

        with app.app_context():
            db.create_all()
            u1 = User(username="owner8c", email="owner8c@test.com")
            u1.set_password("StrongPass8C!")
            u2 = User(username="other8c", email="other8c@test.com")
            u2.set_password("OtherPass8C!")
            db.session.add_all([u1, u2])
            db.session.commit()

            job_dir = tmp_path / "outputs" / "job_25m_ui"
            job_dir.mkdir(parents=True, exist_ok=True)
            for idx in (1, 2, 3):
                (job_dir / f"dubbed_part_{idx:02d}.mp4").write_bytes(b"FAKE_VALID_MP4_" * 100)
            complete_mp4 = job_dir / "dubbed_complete.mp4"
            complete_mp4.write_bytes(b"FAKE_COMPLETE_MP4_" * 100)

            job = DubbingJob(
                id="job_25m_ui",
                user_id=u1.id,
                original_filename="lecture_25m.mp4",
                stored_filename="lecture_25m.mp4",
                video_path=str(complete_mp4),
                source_language="en",
                target_language="kn",
                duration_seconds=1500.0,
                status="completed",
                progress=100,
                is_segmented=True,
                segment_count=3,
                completed_segments=3,
                output_video_path=str(complete_mp4),
            )
            job.set_segments([
                {"part": 1, "start": 0.0, "end": 600.0, "duration": 600.0, "file": "dubbed_part_01.mp4", "validation_status": "PASSED"},
                {"part": 2, "start": 600.0, "end": 1200.0, "duration": 600.0, "file": "dubbed_part_02.mp4", "validation_status": "PASSED"},
                {"part": 3, "start": 1200.0, "end": 1500.0, "duration": 300.0, "file": "dubbed_part_03.mp4", "validation_status": "PASSED"},
            ])
            db.session.add(job)
            db.session.commit()

            # Other user blocked (403)
            client.post("/login", data={"email": "other8c@test.com", "password": "OtherPass8C!"})
            assert client.get("/result/job_25m_ui").status_code == 403
            assert client.get("/download/job_25m_ui/part/1").status_code == 403
            client.get("/logout")

            # Owner sees Part 1/2/3 durations, previews & secure downloads
            client.post("/login", data={"email": "owner8c@test.com", "password": "StrongPass8C!"})
            res = client.get("/result/job_25m_ui")
            assert res.status_code == 200
            html = res.get_data(as_text=True)
            assert "lecture_25m.mp4" in html
            assert "25 minutes" in html
            assert "Part 1 — 10 minutes" in html
            assert "Part 2 — 10 minutes" in html
            assert "Part 3 — 5 minutes" in html
            assert "/stream/job_25m_ui/part/3" in html
            assert client.get("/download/job_25m_ui/part/2").status_code == 200
            assert client.get("/stream/job_25m_ui/part/1").status_code == 200

            db.session.remove()
            db.drop_all()

    def test_08_final_video_black_frame_and_integrity_checks(self, tmp_path):
        """validate_final_video_file catches pure black corrupted video and passes healthy H.264/AAC MP4."""
        aud_wav = tmp_path / "ok.wav"
        sf.write(str(aud_wav), np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, 16000)).astype(np.float32) * 0.2, 16000, subtype="PCM_16")

        black_mp4 = tmp_path / "all_black.mp4"
        black_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(15)]
        _write_test_mp4(black_mp4, black_frames, fps=15.0, audio_wav=aud_wav)

        ok_blk, tel_blk, err_blk = validate_final_video_file(black_mp4, expected_duration=1.0)
        assert ok_blk is False
        assert "black frames" in (err_blk or "").lower()

        good_mp4 = tmp_path / "healthy.mp4"
        good_frames = [np.full((120, 160, 3), 135, dtype=np.uint8) for _ in range(15)]
        _write_test_mp4(good_mp4, good_frames, fps=15.0, audio_wav=aud_wav)

        ok_gd, tel_gd, err_gd = validate_final_video_file(good_mp4, expected_duration=1.0)
        assert ok_gd is True, err_gd
        assert tel_gd["black_frame_count"] == 0
        assert tel_gd["aspect_ratio"] == round(160 / 120, 3)
        assert "av_sync_drift_seconds" in tel_gd
