"""
DubSync AI - Long Video Segmentation & Manifest Test Suite
Module: tests/test_long_video_segmentation.py

Verifies:
1. Acceptance of videos <= 25 minutes (1500s).
2. Rejection of videos > 25 minutes with exact error message: "Maximum supported video duration is 25 minutes."
3. Dynamic segmentation partitioning:
   - 7 min (420s) -> 1 part (0-420s)
   - 10 min (600s) -> 1 part (0-600s)
   - 15 min (900s) -> 2 parts (0-600s, 600-900s)
   - 17 min (1020s) -> 2 parts (0-600s, 600-1020s)
   - 23 min (1380s) -> 3 parts (0-600s, 600-1200s, 1200-1380s)
   - 25 min (1500s) -> 3 parts (0-600s, 600-1200s, 1200-1500s)
4. Absence of empty segments.
5. Exact boundary alignment without gaps or duplicated audio/video.
6. Manifest generation and structure validation.
7. Segments API endpoints and authorization checks.
"""

import os
import json
import pytest
from pathlib import Path
from app import create_app
from database.db import db
from models.job import DubbingJob
from models.user import User
from utils.validators import validate_video_duration, MAX_VIDEO_DURATION_SECONDS
from services.global_timeline_service import global_timeline_service, VideoSegmentPartition


from config import TestingConfig


@pytest.fixture
def app_ctx():
    """Create isolated in-memory Flask application context for testing."""
    app = create_app(TestingConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app_ctx):
    return app_ctx.test_client()


# ==============================================================================
# 1. Video Duration Validation Tests
# ==============================================================================

def test_duration_under_25_minutes_accepted():
    """Verify that video durations <= 1500s are accepted."""
    durations = [1.0, 60.0, 420.0, 600.0, 1020.0, 1380.0, 1500.0]
    for d in durations:
        is_valid, err = validate_video_duration(d)
        assert is_valid is True, f"Duration {d}s should be accepted."
        assert err is None


def test_duration_over_25_minutes_rejected():
    """Verify that video durations > 1500s are rejected with exact error message."""
    invalid_durations = [1500.1, 1501.0, 1800.0, 3600.0]
    for d in invalid_durations:
        is_valid, err = validate_video_duration(d)
        assert is_valid is False, f"Duration {d}s should be rejected."
        assert err == "Maximum supported video duration is 25 minutes."


def test_zero_or_negative_duration_rejected():
    """Verify that 0s or negative durations are rejected."""
    for d in [0.0, -10.0, -0.01]:
        is_valid, err = validate_video_duration(d)
        assert is_valid is False


# ==============================================================================
# 2. Dynamic Partitioning Tests
# ==============================================================================

def test_dynamic_partitioning_7_minutes():
    """7 min (420s) video creates exactly 1 partition: 0 to 420s."""
    parts = global_timeline_service.compute_partitions(420.0)
    assert len(parts) == 1
    assert parts[0].part_index == 1
    assert parts[0].start_seconds == 0.0
    assert parts[0].end_seconds == 420.0
    assert parts[0].duration_seconds == 420.0
    assert parts[0].output_filename == "dubbed_part_01.mp4"


def test_dynamic_partitioning_10_minutes():
    """10 min (600s) video creates exactly 1 partition: 0 to 600s."""
    parts = global_timeline_service.compute_partitions(600.0)
    assert len(parts) == 1
    assert parts[0].start_seconds == 0.0
    assert parts[0].end_seconds == 600.0
    assert parts[0].duration_seconds == 600.0


def test_dynamic_partitioning_15_minutes():
    """15 min (900s) video creates exactly 2 partitions: 10 min + 5 min."""
    parts = global_timeline_service.compute_partitions(900.0)
    assert len(parts) == 2
    assert parts[0].start_seconds == 0.0
    assert parts[0].end_seconds == 600.0
    assert parts[0].duration_seconds == 600.0

    assert parts[1].start_seconds == 600.0
    assert parts[1].end_seconds == 900.0
    assert parts[1].duration_seconds == 300.0


def test_dynamic_partitioning_17_minutes():
    """17 min (1020s) video creates exactly 2 partitions: 10 min + 7 min."""
    parts = global_timeline_service.compute_partitions(1020.0)
    assert len(parts) == 2
    assert parts[0].start_seconds == 0.0
    assert parts[0].end_seconds == 600.0
    assert parts[0].duration_seconds == 600.0

    assert parts[1].start_seconds == 600.0
    assert parts[1].end_seconds == 1020.0
    assert parts[1].duration_seconds == 420.0


def test_dynamic_partitioning_23_minutes():
    """23 min (1380s) video creates exactly 3 partitions: 10 min + 10 min + 3 min."""
    parts = global_timeline_service.compute_partitions(1380.0)
    assert len(parts) == 3
    assert parts[0].start_seconds == 0.0
    assert parts[0].end_seconds == 600.0
    assert parts[0].duration_seconds == 600.0

    assert parts[1].start_seconds == 600.0
    assert parts[1].end_seconds == 1200.0
    assert parts[1].duration_seconds == 600.0

    assert parts[2].start_seconds == 1200.0
    assert parts[2].end_seconds == 1380.0
    assert parts[2].duration_seconds == 180.0


def test_dynamic_partitioning_25_minutes():
    """25 min (1500s) video creates exactly 3 partitions: 10 min + 10 min + 5 min."""
    parts = global_timeline_service.compute_partitions(1500.0)
    assert len(parts) == 3
    assert parts[0].duration_seconds == 600.0
    assert parts[1].duration_seconds == 600.0
    assert parts[2].duration_seconds == 300.0

    # Verify no empty segments and total sum
    total_calc = sum(p.duration_seconds for p in parts)
    assert total_calc == 1500.0
    for p in parts:
        assert p.duration_seconds > 0.0


# ==============================================================================
# 3. Manifest Generation Tests
# ==============================================================================

def test_manifest_generation(tmp_path):
    """Verify manifest.json structure."""
    job_id = "test-job-manifest-123"
    partitions = global_timeline_service.compute_partitions(1500.0)
    manifest_path = global_timeline_service.generate_manifest(
        job_id=job_id,
        source_duration=1500.0,
        partitions=partitions,
        output_dir=str(tmp_path)
    )

    assert os.path.exists(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["job_id"] == job_id
    assert data["source_duration"] == 1500.0
    assert data["segment_count"] == 3
    assert len(data["segments"]) == 3
    assert data["segments"][0]["part"] == 1
    assert data["segments"][0]["duration"] == 600.0
    assert data["segments"][1]["part"] == 2
    assert data["segments"][1]["duration"] == 600.0
    assert data["segments"][2]["part"] == 3
    assert data["segments"][2]["duration"] == 300.0
    assert data["complete_video"] == "dubbed_complete.mp4"


# ==============================================================================
# 4. API Segments & Manifest Endpoints Tests
# ==============================================================================

def test_api_job_segments_and_manifest(client, app_ctx, tmp_path):
    """Verify GET /api/jobs/<job_id>/segments and GET /api/jobs/<job_id>/manifest."""
    job = DubbingJob(
        id="test-segmented-job-001",
        original_filename="sample_lecture_25m.mp4",
        stored_filename="sample_lecture_25m.mp4",
        video_path="temp/test.mp4",
        duration_seconds=1500.0,
        source_language="en",
        target_language="hi",
        status="completed",
        progress=100
    )
    partitions = global_timeline_service.compute_partitions(1500.0)
    job.set_segments([p.to_manifest_dict() for p in partitions])
    job.completed_segments = 3
    job.current_segment = 3

    out_dir = Path("outputs") / job.id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = global_timeline_service.generate_manifest(
        job_id=job.id,
        source_duration=1500.0,
        partitions=partitions,
        output_dir=str(out_dir)
    )
    job.output_manifest_path = manifest_file
    db.session.add(job)
    db.session.commit()

    # Test segments endpoint
    res = client.get(f"/api/jobs/{job.id}/segments")
    assert res.status_code == 200
    data = res.get_json()
    assert data["success"] is True
    assert data["is_segmented"] is True
    assert data["segment_count"] == 3
    assert len(data["segments"]) == 3

    # Test manifest endpoint
    res_m = client.get(f"/api/jobs/{job.id}/manifest")
    assert res_m.status_code == 200
    m_data = res_m.get_json()
    assert m_data["success"] is True
    assert m_data["manifest"]["segment_count"] == 3


# ==============================================================================
# 5. Prompt 5.1 Tiny Trailing-Segment Absorption Tests
# ==============================================================================

def test_tiny_trailing_segment_absorbed_above_10_minutes():
    """600.07s .. 615.0s absorbs tiny trailing sliver into 1 partition preserving exact duration."""
    for dur in (600.07, 600.5, 605.0, 615.0):
        parts = global_timeline_service.compute_partitions(dur)
        assert len(parts) == 1, f"Expected 1 partition for {dur}s, got {len(parts)}"
        assert parts[0].start_seconds == 0.0
        assert parts[0].end_seconds == round(dur, 2)
        assert parts[0].duration_seconds == round(dur, 2)
        assert parts[0].boundary_adjusted is True
        assert parts[0].boundary_adjustment_reason == "tiny_trailing_segment_absorbed"
        ok, errs = global_timeline_service.validate_partitions_integrity(parts, dur)
        assert ok is True, errs


def test_tiny_trailing_segment_absorbed_above_20_minutes():
    """1200.07s .. 1215.0s absorbs tiny trailing sliver into Part 2 (2 partitions total)."""
    for dur in (1200.07, 1208.0, 1215.0):
        parts = global_timeline_service.compute_partitions(dur)
        assert len(parts) == 2, f"Expected 2 partitions for {dur}s, got {len(parts)}"
        assert parts[0].start_seconds == 0.0 and parts[0].end_seconds == 600.0
        assert parts[1].start_seconds == 600.0 and parts[1].end_seconds == round(dur, 2)
        assert parts[1].boundary_adjusted is True
        assert parts[1].boundary_adjustment_reason == "tiny_trailing_segment_absorbed"
        ok, errs = global_timeline_service.validate_partitions_integrity(parts, dur)
        assert ok is True, errs


def test_trailing_segment_beyond_threshold_and_forward_snap_guard():
    """615.5s and 620.0s split cleanly without forward-snapping into a <15s final sliver."""
    p_split = global_timeline_service.compute_partitions(615.5)
    assert len(p_split) == 2
    assert p_split[0].duration_seconds == 600.0
    assert p_split[1].duration_seconds == 15.5

    # Straddling sentence ends at 612.0s (which would leave only 8.0s < 15.0s if snapped forward);
    # guard must snap back to 596.0s instead so Part 2 is 24.0s (>= 15.0s).
    speech_segs = [
        {"start": 596.0, "end": 612.0, "text": "Long sentence crossing near the tail."}
    ]
    snapped = global_timeline_service.compute_partitions(620.0, speech_segments=speech_segs, boundary_window_sec=15.0)
    assert len(snapped) == 2
    assert snapped[0].end_seconds == 596.0
    assert snapped[1].start_seconds == 596.0
    assert snapped[1].duration_seconds == 24.0
    assert all(p.duration_seconds >= 15.0 for p in snapped)
    ok, errs = global_timeline_service.validate_partitions_integrity(snapped, 620.0)
    assert ok is True, errs


def test_boundary_sweep_chronological_continuity():
    """Sweep across critical durations preserves chronological continuity, zero gaps, and exact totals."""
    for dur in (599.9, 600.0, 600.07, 615.0, 615.1, 900.0, 1200.0, 1200.07, 1215.0, 1215.1, 1484.38, 1500.0):
        parts = global_timeline_service.compute_partitions(dur)
        assert parts[0].start_seconds == 0.0
        assert parts[-1].end_seconds == round(dur, 2)
        assert sum(p.duration_seconds for p in parts) == pytest.approx(round(dur, 2), abs=0.05)
        for i in range(len(parts) - 1):
            assert parts[i].end_seconds == parts[i + 1].start_seconds
            assert parts[i].part_index < parts[i + 1].part_index
        ok, errs = global_timeline_service.validate_partitions_integrity(parts, dur)
        assert ok is True, f"Failed integrity at {dur}s: {errs}"
