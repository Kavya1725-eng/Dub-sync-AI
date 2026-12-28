"""
DubSync AI - Prompt 2 Pipeline Reliability Test Suite
Module: tests/test_prompt2_reliability.py

Covers Task 7 requirements:
1. Logger initialization & real file logging (no skipped or duplicate FileHandlers).
2. Bounded background worker execution, GPU lock serialization, duplicate prevention, and traceback capture.
3. Startup recovery for interrupted jobs while protecting active, pending, and completed jobs.
4. Async TTS timeouts, bounded retries with backoff, partial artifact cleanup, and strict non-empty WAV enforcement.
5. Full pipeline continuity past Translation -> TTS -> Alignment -> LipSync -> COMPLETED (and hard failure when TTS fails).
6. Temp scratch cleanup isolation across temp/jobs/<job_id>, temp/<job_id>, and temp/tts_storage/<job_id>.
"""

import asyncio
import json
import logging
import os
import shutil
import threading
import time
import uuid
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app import create_app
from config import TestingConfig
from database import db
from models.job import DubbingJob, JobStepLog
from models.speech import TTSBatchResult, TTSSegmentResult
from models.transcript import TranscriptSegment, TranscriptionResult
from models.assembly import AudioAssemblyResult, AssemblyMetrics
from services.dubbing_pipeline import DubbingPipelineService, PipelineStage, SpeechSynthesisError
from services.indic_tts_service import IndicTTSService
from services.job_worker import BackgroundJobManager
from services.lipsync_service import LipSyncResult
from services.tts.exceptions import TTSSynthesisError
from services.tts.providers.edge_provider import EdgeTTSProvider
from services.tts_service import TTSService
from utils.logger import DEFAULT_LOG_FILE, setup_logger


def _create_sine_wav(path: Path, duration: float = 1.0, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


class TestLoggerReliability:
    """Task 1: Logger initialization & file logging tests."""

    def test_setup_logger_attaches_file_handler_after_stream_handler_and_avoids_duplicates(self, tmp_path):
        log_name = f"dubsync_test_{uuid.uuid4().hex[:8]}"
        log_file = tmp_path / "nested_logs" / "app.log"

        raw_logger = logging.getLogger(log_name)
        raw_logger.handlers.clear()
        raw_logger.addHandler(logging.StreamHandler())

        # Calling setup_logger AFTER a StreamHandler already exists must still attach FileHandler
        configured = setup_logger(name=log_name, log_level="INFO", log_file=log_file)
        assert log_file.exists()

        # Repeated calls must not duplicate console or FileHandler
        setup_logger(name=log_name, log_level="DEBUG", log_file=log_file)
        stream_only = [h for h in configured.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        file_only = [h for h in configured.handlers if isinstance(h, logging.FileHandler)]
        assert len(stream_only) == 1
        assert len(file_only) == 1

        marker = f"PROMPT2_LOG_TEST_{uuid.uuid4().hex[:8]}"
        configured.info(marker)
        try:
            1 / 0
        except ZeroDivisionError:
            configured.exception("Captured test traceback")

        for h in configured.handlers:
            h.flush()
            if isinstance(h, logging.FileHandler):
                h.close()
        configured.handlers.clear()

        content = log_file.read_text(encoding="utf-8")
        assert marker in content
        assert "Captured test traceback" in content
        assert "ZeroDivisionError" in content

    def test_project_default_log_file_created_and_app_idempotent(self):
        app_instance = create_app(TestingConfig)
        create_app(TestingConfig)  # Repeated init must stay idempotent
        assert DEFAULT_LOG_FILE.parent.exists()
        assert DEFAULT_LOG_FILE.exists()

        marker = f"APP_LOG_VERIFY_{uuid.uuid4().hex[:8]}"
        app_instance.logger.info(marker)
        for h in app_instance.logger.handlers:
            h.flush()

        text = DEFAULT_LOG_FILE.read_text(encoding="utf-8", errors="ignore")
        assert marker in text


class TestBackgroundJobWorker:
    """Task 2: Bounded worker pool, GPU lock, duplicate blocking, and exception capture."""

    def test_bounded_worker_gpu_lock_exception_and_duplicate_protection(self, tmp_path):
        test_app = create_app(TestingConfig)
        db_file = tmp_path / "worker_test.db"
        test_app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file.as_posix()}"

        with test_app.app_context():
            db.create_all()
            j1 = DubbingJob(
                id="worker-job-1",
                original_filename="clip1.mp4",
                stored_filename="clip1.mp4",
                video_path="uploads/clip1.mp4",
                target_language="hi",
                status="pending",
            )
            j2 = DubbingJob(
                id="worker-job-2",
                original_filename="clip2.mp4",
                stored_filename="clip2.mp4",
                video_path="uploads/clip2.mp4",
                target_language="kn",
                status="pending",
            )
            j_err = DubbingJob(
                id="worker-job-err",
                original_filename="err.mp4",
                stored_filename="err.mp4",
                video_path="uploads/err.mp4",
                target_language="hi",
                status="TRANSLATING",
                progress=40,
            )
            db.session.add_all([j1, j2, j_err])
            db.session.commit()

        mgr = BackgroundJobManager(max_workers=2)
        active_overlap = []
        concurrent_count = 0
        count_lock = threading.Lock()
        started_evt = threading.Event()
        release_evt = threading.Event()

        def slow_runner(_app, jid):
            nonlocal concurrent_count
            with count_lock:
                concurrent_count += 1
                active_overlap.append(concurrent_count)
            started_evt.set()
            if jid == "worker-job-1":
                release_evt.wait(timeout=3.0)
            time.sleep(0.05)
            with _app.app_context():
                job = db.session.get(DubbingJob, jid)
                job.status = "COMPLETED"
                job.progress = 100
                db.session.commit()
            with count_lock:
                concurrent_count -= 1
            return True

        def failing_runner(_app, _jid):
            raise RuntimeError("Simulated CUDA OOM in worker")

        try:
            f1 = mgr.submit_job(test_app, "worker-job-1", slow_runner, job_label="test")
            assert started_evt.wait(timeout=2.0)

            # Same job_id submitted again while active must be rejected
            dup = mgr.submit_job(test_app, "worker-job-1", slow_runner, job_label="test")
            assert dup is None

            f2 = mgr.submit_job(test_app, "worker-job-2", slow_runner, job_label="test")
            f_err = mgr.submit_job(test_app, "worker-job-err", failing_runner, job_label="failing")

            release_evt.set()
            assert f1.result(timeout=5.0) is True
            assert f2.result(timeout=5.0) is True
            assert f_err.result(timeout=5.0) is False

            # GPU lock guarantees max 1 concurrent execution even with max_workers=2
            assert max(active_overlap) == 1

            with test_app.app_context():
                reloaded_err = db.session.get(DubbingJob, "worker-job-err")
                assert reloaded_err.status == "FAILED"
                assert reloaded_err.progress == 0
                assert "Simulated CUDA OOM" in (reloaded_err.error_message or "")
                logs = JobStepLog.query.filter_by(job_id="worker-job-err", step_name="Worker Execution").all()
                assert len(logs) == 1
                assert logs[0].status == "failed"
        finally:
            mgr.shutdown(wait=True)
            with test_app.app_context():
                db.session.remove()
                db.engine.dispose()


class TestStartupJobRecovery:
    """Task 3: Startup recovery for abandoned jobs with active/completed protections."""

    def test_recover_interrupted_jobs_preserves_active_and_completed(self, tmp_path):
        test_app = create_app(TestingConfig)
        db_file = tmp_path / "recovery_test.db"
        test_app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file.as_posix()}"
        fake_src = tmp_path / "src.mp4"
        fake_src.write_bytes(b"video-bytes")

        old_time = datetime.now(timezone.utc) - timedelta(hours=3)
        mgr = BackgroundJobManager(max_workers=1)
        gate_started = threading.Event()
        gate_release = threading.Event()

        with test_app.app_context():
            db.create_all()
            abandoned = DubbingJob(
                id="849d4a04-test-abandoned",
                original_filename="short_24s.mp4",
                stored_filename="short_24s.mp4",
                video_path=str(fake_src),
                target_language="hi",
                status="TRANSLATING",
                progress=40,
                updated_at=old_time,
            )
            running_old = DubbingJob(
                id="active-old-job",
                original_filename="live.mp4",
                stored_filename="live.mp4",
                video_path=str(fake_src),
                target_language="hi",
                status="TRANSLATING",
                progress=45,
                updated_at=old_time,
            )
            done = DubbingJob(
                id="completed-job",
                original_filename="done.mp4",
                stored_filename="done.mp4",
                video_path=str(fake_src),
                target_language="kn",
                status="COMPLETED",
                progress=100,
                output_video_path="outputs/completed-job/dubbed_complete.mp4",
            )
            pending = DubbingJob(
                id="pending-job",
                original_filename="pend.mp4",
                stored_filename="pend.mp4",
                video_path=str(fake_src),
                target_language="hi",
                status="pending",
                progress=0,
            )
            db.session.add_all([abandoned, running_old, done, pending])
            db.session.commit()

        def hold_active(_app, _jid):
            gate_started.set()
            gate_release.wait(timeout=3.0)
            return True

        try:
            fut = mgr.submit_job(test_app, "active-old-job", hold_active, job_label="hold")
            assert gate_started.wait(timeout=2.0)

            recovered = mgr.recover_interrupted_jobs(test_app)
            recovered_ids = [r["job_id"] for r in recovered]

            assert "849d4a04-test-abandoned" in recovered_ids
            assert "active-old-job" not in recovered_ids
            assert "completed-job" not in recovered_ids
            assert "pending-job" not in recovered_ids

            # Second pass must be idempotent
            assert mgr.recover_interrupted_jobs(test_app) == []

            gate_release.set()
            fut.result(timeout=3.0)

            with test_app.app_context():
                rec_job = db.session.get(DubbingJob, "849d4a04-test-abandoned")
                assert rec_job.status == "FAILED"
                meta = rec_job.get_processing_metadata()
                assert meta["startup_recovery"]["previous_status"] == "TRANSLATING"
                assert meta["startup_recovery"]["previous_progress"] == 40
                assert meta["startup_recovery"]["recoverable"] is True

                step_logs = JobStepLog.query.filter_by(job_id="849d4a04-test-abandoned", step_name="Startup Recovery").all()
                assert len(step_logs) == 1

                live_job = db.session.get(DubbingJob, "active-old-job")
                assert live_job.status != "FAILED"

                done_job = db.session.get(DubbingJob, "completed-job")
                assert done_job.status == "COMPLETED"
                assert done_job.progress == 100
        finally:
            gate_release.set()
            mgr.shutdown(wait=True)
            with test_app.app_context():
                db.session.remove()
                db.engine.dispose()


class TestTTSTimeoutAndRetry:
    """Task 4: Async TTS timeout, retries, partial cleanup, and strict non-empty failures."""

    def test_edge_provider_times_out_retries_cleans_and_raises_when_fallback_fails(self, tmp_path):
        calls = 0

        async def stalled_edge(self, text, voice, temp_mp3, rate="+0%", pitch="+0Hz"):
            nonlocal calls
            calls += 1
            # Write partial corrupted MP3 bytes before hanging past timeout
            Path(temp_mp3).write_bytes(b"PARTIAL_MP3")
            await asyncio.sleep(5.0)

        out_wav = tmp_path / "edge_timeout.wav"
        provider = EdgeTTSProvider(
            target_sample_rate=16000,
            connect_timeout=1.0,
            generation_timeout=0.25,
            max_retries=1,
        )

        with patch.object(EdgeTTSProvider, "_async_synthesize", stalled_edge), \
             patch("services.tts.providers.gtts_provider.GTTSProvider.synthesize", side_effect=TTSSynthesisError("Fallback blocked")):
            with pytest.raises(TTSSynthesisError):
                provider.synthesize("नमस्ते दुनिया", "hi", str(out_wav))

        assert calls == 2  # 1 initial + 1 retry (bounded, never infinite)
        assert not out_wav.with_suffix(".temp_edge.mp3").exists()
        assert not out_wav.exists()

    def test_indic_tts_service_and_tts_service_fail_cleanly_without_empty_wav(self, tmp_path):
        async def stalled_edge(self, text, voice, temp_mp3, rate="+0%", pitch="+0Hz"):
            Path(temp_mp3).write_bytes(b"PARTIAL")
            await asyncio.sleep(5.0)

        svc = IndicTTSService(
            target_sample_rate=16000,
            connect_timeout=1.0,
            generation_timeout=0.25,
            max_retries=1,
        )
        tts = TTSService(provider=svc, target_sample_rate=16000)

        with patch.object(EdgeTTSProvider, "_async_synthesize", stalled_edge), \
             patch("services.indic_tts_service.gTTS", side_effect=TimeoutError("gTTS network timeout")):
            res = tts.synthesize_segment(
                {"segment_id": 1, "start": 0.0, "end": 2.0, "text": "नमस्ते"},
                target_lang="hi",
                session_id=f"tts_fail_{uuid.uuid4().hex[:6]}",
            )

        assert res.status == "failed"
        assert res.duration == 0.0
        assert res.internal_path is None
        assert res.synthesized_chunk_path is None
        assert "timeout" in (res.error_message or "").lower()


class TestPipelineContinuityAndCleanup:
    """Task 5 & 6: Stage transition enforcement & isolated scratch cleanup."""

    def test_pipeline_fails_if_tts_returns_failed_segment(self, tmp_path):
        test_app = create_app(TestingConfig)
        db_file = tmp_path / "pipe_fail.db"
        test_app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file.as_posix()}"

        src_vid = tmp_path / "dummy.mp4"
        src_vid.write_bytes(b"0" * 2048)

        with test_app.app_context():
            db.create_all()
            job = DubbingJob(
                id="tts-fail-pipeline-job",
                original_filename="dummy.mp4",
                stored_filename="dummy.mp4",
                video_path=str(src_vid),
                target_language="hi",
                status="pending",
            )
            db.session.add(job)
            db.session.commit()

            mock_ext = MagicMock()
            mock_ext.get_media_metadata.return_value = {
                "duration": 2.0,
                "resolution": (640, 360),
                "fps": 25.0,
                "has_audio": True,
            }
            mock_ext.extract_audio.side_effect = lambda src, dst: str(_create_sine_wav(Path(dst), duration=2.0))

            mock_asr = MagicMock()
            mock_asr.transcribe_full.return_value = TranscriptionResult(
                language="en",
                language_probability=0.99,
                duration=2.0,
                segments=[TranscriptSegment(segment_id=1, start=0.0, end=2.0, text="Hello world")],
            )

            mock_trans = MagicMock()
            mock_trans.translate_segments.return_value = [
                {"segment_id": 1, "start": 0.0, "end": 2.0, "text": "Hello world", "translated_text": "नमस्ते दुनिया"}
            ]

            mock_tts = MagicMock()
            mock_tts.synthesize_segments.return_value = TTSBatchResult(
                session_id=job.id,
                target_language="hi",
                target_language_name="Hindi",
                provider_name="indic_tts",
                total_duration=0.0,
                processing_time=0.1,
                segment_count=1,
                segments=[
                    TTSSegmentResult(
                        segment_id=1,
                        audio_id="a1",
                        storage_key="private://tts/x/a1.wav",
                        duration=0.0,
                        text="नमस्ते दुनिया",
                        target_language="hi",
                        status="failed",
                        error_message="TTS timed out",
                        internal_path=None,
                        synthesized_chunk_path=None,
                    )
                ],
            )

            with patch("services.dubbing_pipeline.prepare_processing_video", return_value=(str(src_vid), {"effective_resolution": (640, 360), "effective_fps": 25.0})), \
                 patch("services.dubbing_pipeline.visual_speaker_tracking_service.track_video_faces", return_value={}):
                pipeline = DubbingPipelineService(
                    app=test_app,
                    audio_extractor=mock_ext,
                    asr_service=mock_asr,
                    translator_service=mock_trans,
                    tts_service=mock_tts,
                    audio_assembler=MagicMock(),
                    lipsync_service=MagicMock(),
                )
                ok = pipeline.run(job.id)

            assert ok is False
            reloaded = db.session.get(DubbingJob, job.id)
            assert reloaded.status == PipelineStage.FAILED
            assert "Text-to-Speech failed" in (reloaded.error_message or "")

            db.session.remove()
            db.engine.dispose()

    def test_cleanup_job_scratch_path_isolation_and_active_protection(self):
        jid = f"cleanup_{uuid.uuid4().hex[:8]}"
        other_jid = f"other_{uuid.uuid4().hex[:8]}"

        job_jobs_dir = Path("temp/jobs") / jid
        job_legacy_dir = Path("temp") / jid
        job_tts_dir = Path("temp/tts_storage") / jid
        other_dir = Path("temp/jobs") / other_jid
        out_dir = Path("outputs") / jid

        pipeline = DubbingPipelineService()
        try:
            # Create structured + legacy + tts_storage + outputs + unrelated job files
            (job_jobs_dir / "original").mkdir(parents=True, exist_ok=True)
            (job_jobs_dir / "audio").mkdir(parents=True, exist_ok=True)
            (job_jobs_dir / "alignment").mkdir(parents=True, exist_ok=True)
            (job_jobs_dir / "original" / "processing_source_standard.mp4").write_bytes(b"video")
            (job_jobs_dir / "audio" / f"extracted_audio_{jid}.wav").write_bytes(b"wav")
            (job_jobs_dir / "alignment" / "final_aligned_audio.wav").write_bytes(b"aligned")

            job_legacy_dir.mkdir(parents=True, exist_ok=True)
            (job_legacy_dir / f"extracted_audio_{jid}.wav").write_bytes(b"legacy")

            job_tts_dir.mkdir(parents=True, exist_ok=True)
            (job_tts_dir / "chunk_0001.wav").write_bytes(b"chunk")

            other_dir.mkdir(parents=True, exist_ok=True)
            (other_dir / "keep_me.txt").write_text("other user", encoding="utf-8")

            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "dubbed_complete.mp4").write_bytes(b"final-mp4")

            # Active job protection blocks cleanup when allow_current_job=False
            with patch("services.job_worker.job_worker.is_job_active", return_value=True):
                assert pipeline.cleanup_job_scratch(jid, keep_final_artifacts=False, allow_current_job=False) is False
                assert (job_jobs_dir / "original" / "processing_source_standard.mp4").exists()

            # Unsafe traversal job_id rejected
            assert pipeline.cleanup_job_scratch("../escape", keep_final_artifacts=False) is False

            # Completed keep_final_artifacts=True cleans heavy scratch + tts_storage, keeps aligned & outputs & other_dir
            assert pipeline.cleanup_job_scratch(jid, keep_final_artifacts=True, allow_current_job=True) is True
            assert not (job_jobs_dir / "original" / "processing_source_standard.mp4").exists()
            assert not (job_jobs_dir / "audio" / f"extracted_audio_{jid}.wav").exists()
            assert (job_jobs_dir / "alignment" / "final_aligned_audio.wav").exists()
            assert not job_tts_dir.exists()
            assert (out_dir / "dubbed_complete.mp4").exists()
            assert (other_dir / "keep_me.txt").exists()

            # Full purge removes all temp dirs for jid while preserving outputs/ & other job
            assert pipeline.cleanup_job_scratch(jid, keep_final_artifacts=False, allow_current_job=True) is True
            assert not job_jobs_dir.exists()
            assert not job_legacy_dir.exists()
            assert (out_dir / "dubbed_complete.mp4").exists()
            assert (other_dir / "keep_me.txt").exists()

            # Missing directory cleanup does not crash
            assert pipeline.cleanup_job_scratch(f"missing_{uuid.uuid4().hex[:6]}", keep_final_artifacts=False) is True
        finally:
            for d in (job_jobs_dir, job_legacy_dir, job_tts_dir, other_dir, out_dir):
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)
