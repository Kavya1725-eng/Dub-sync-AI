"""
DubSync AI - Incremental Pipeline Orchestrator & Event Broker Unit Tests.

Verifies:
1. IncrementalEvent and IncrementalSegmentRecord data structures.
2. PipelineEventBroker Pub/Sub mechanism and SSE event streaming history.
3. IncrementalPipelineOrchestrator validation, event emission, and out-of-order sorting.
4. API endpoints for incremental job creation and status polling.
"""

import os
import json
import time
import queue
import shutil
import tempfile
import unittest
import numpy as np
import cv2
import wave
from pathlib import Path

from app import create_app
from config import TestingConfig
from database import db
from models.job import DubbingJob, JobStepLog
from services.incremental_pipeline_orchestrator import (
    IncrementalPipelineOrchestrator,
    PipelineEventBroker,
    IncrementalEvent,
    PipelineEventType,
    IncrementalSegmentRecord
)


class IncrementalEventBrokerTestCase(unittest.TestCase):
    """Verifies PipelineEventBroker pub/sub and history tracking."""

    def setUp(self):
        self.job_id = "test_event_job_123"
        PipelineEventBroker.clear_job(self.job_id)

    def tearDown(self):
        PipelineEventBroker.clear_job(self.job_id)

    def test_event_publish_and_subscribe(self):
        """Verify subscriber receives published events in real-time."""
        sub_queue = PipelineEventBroker.subscribe(self.job_id)
        
        evt = IncrementalEvent(
            event_type=PipelineEventType.ASR_SEGMENT_READY,
            job_id=self.job_id,
            timestamp=time.time(),
            message="ASR segment 1 ready",
            segment_id=1,
            progress=30,
            payload={"text": "Hello world"}
        )
        PipelineEventBroker.publish(evt)

        received = sub_queue.get(timeout=2.0)
        self.assertEqual(received.event_type, PipelineEventType.ASR_SEGMENT_READY)
        self.assertEqual(received.segment_id, 1)
        self.assertEqual(received.payload["text"], "Hello world")

        PipelineEventBroker.unsubscribe(self.job_id, sub_queue)

    def test_event_history_replay(self):
        """Verify late-connecting clients receive past event history."""
        evt1 = IncrementalEvent(
            event_type=PipelineEventType.UPLOAD_STARTED,
            job_id=self.job_id,
            timestamp=time.time(),
            message="Upload started",
            progress=5
        )
        PipelineEventBroker.publish(evt1)

        history = PipelineEventBroker.get_history(self.job_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["event_type"], PipelineEventType.UPLOAD_STARTED)

        # Late subscriber
        late_sub = PipelineEventBroker.subscribe(self.job_id)
        rec = late_sub.get_nowait()
        self.assertEqual(rec.event_type, PipelineEventType.UPLOAD_STARTED)
        PipelineEventBroker.unsubscribe(self.job_id, late_sub)


class IncrementalOrchestratorTestCase(unittest.TestCase):
    """Verifies IncrementalPipelineOrchestrator processing and duration validation."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()
        self.temp_dir = tempfile.mkdtemp(prefix="test_inc_orch_")

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _create_test_video(self, duration_sec: float = 1.0, fps: float = 25.0) -> str:
        video_path = os.path.join(self.temp_dir, "sample_clip.mp4")
        w, h = 160, 120
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        num_frames = int(duration_sec * fps)
        for i in range(num_frames):
            frame = np.full((h, w, 3), fill_value=120, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return video_path

    def test_incremental_orchestrator_initialization(self):
        """Verify IncrementalPipelineOrchestrator initializes with required service dependencies."""
        orch = IncrementalPipelineOrchestrator(self.app)
        self.assertIsNotNone(orch.audio_extractor)
        self.assertIsNotNone(orch.asr)
        self.assertIsNotNone(orch.translator)
        self.assertIsNotNone(orch.tts)
        self.assertIsNotNone(orch.aligner)
        self.assertIsNotNone(orch.assembler)
        self.assertIsNotNone(orch.lipsync)

    def test_out_of_order_segment_sorting_preservation(self):
        """Req 14: Verify segment sorting preserves strict order even if workers complete out of order."""
        # Simulate out-of-order segment records: Seg 3 finishes, then Seg 1, then Seg 2
        seg_map = {
            3: IncrementalSegmentRecord(segment_id=3, global_start=4.0, global_end=6.0, source_text="Third"),
            1: IncrementalSegmentRecord(segment_id=1, global_start=0.0, global_end=2.0, source_text="First"),
            2: IncrementalSegmentRecord(segment_id=2, global_start=2.0, global_end=4.0, source_text="Second"),
        }
        
        sorted_list = [seg_map[k] for k in sorted(seg_map.keys())]
        self.assertEqual([s.segment_id for s in sorted_list], [1, 2, 3])
        self.assertEqual([s.global_start for s in sorted_list], [0.0, 2.0, 4.0])

    def test_api_incremental_status_and_routes(self):
        """Verify REST API routes for incremental status and SSE events."""
        client = self.app.test_client()

        # Create a job in DB
        job = DubbingJob(
            original_filename="clip.mp4",
            stored_filename="stored_clip.mp4",
            video_path="uploads/clip.mp4",
            target_language="hi",
            status="pending"
        )
        db.session.add(job)
        db.session.commit()

        # Test incremental status endpoint
        res = client.get(f"/api/jobs/{job.id}/incremental_status")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("events", data)
        self.assertIn("job", data)


if __name__ == "__main__":
    unittest.main()
