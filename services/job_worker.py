"""
DubSync AI - Bounded Background Job Execution & Startup Recovery Manager
Module: services/job_worker.py

Provides:
1. Bounded ThreadPoolExecutor replacing raw unmanaged daemon=True threads.
2. Process-wide GPU execution lock preventing concurrent jobs from exhausting RTX 3050 VRAM.
3. Duplicate-submission protection for active job IDs.
4. Guaranteed exception capture, traceback logging, and FAILED state persistence.
5. Safe startup recovery for jobs interrupted by a previous server shutdown.
"""

import os
import json
import atexit
import threading
import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from utils.logger import logger


INTERRUPTED_STATUSES: Set[str] = {
    "queued",
    "uploading",
    "validating",
    "downloading_url",
    "checking_length",
    "extracting_audio",
    "transcribing",
    "detecting_speakers",
    "classifying_speakers",
    "translating",
    "detecting_pauses",
    "analyzing_pauses",
    "generating_speech",
    "generating_tts",
    "synthesizing_speech",
    "aligning_audio",
    "timing_adjustment",
    "verifying_audio",
    "lip_sync",
    "merging_lipsync",
    "finalizing",
}

TERMINAL_STATUSES: Set[str] = {"completed", "failed"}


class BackgroundJobManager:
    """
    Bounded background worker pool with GPU mutual exclusion, exception recovery,
    duplicate-job prevention, and startup recovery for interrupted jobs.
    """

    def __init__(self, max_workers: Optional[int] = None):
        env_workers = os.getenv("MAX_BACKGROUND_WORKERS", "1")
        try:
            resolved_workers = int(max_workers if max_workers is not None else env_workers)
        except (TypeError, ValueError):
            resolved_workers = 1
        self.max_workers: int = max(1, resolved_workers)

        self._state_lock = threading.Lock()
        self.gpu_lock = threading.RLock()
        self._active_jobs: Dict[str, str] = {}
        self._futures: Dict[str, concurrent.futures.Future] = {}
        self._last_errors: Dict[str, str] = {}
        self._shutdown = False
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="dubsync-worker"
        )
        atexit.register(self.shutdown, False)

    def _ensure_executor(self) -> None:
        if self._shutdown or getattr(self._executor, "_shutdown", False):
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="dubsync-worker"
            )
            self._shutdown = False

    def is_job_active(self, job_id: str) -> bool:
        """Returns True if job_id is currently queued or running in this worker process."""
        if not job_id:
            return False
        with self._state_lock:
            return job_id in self._active_jobs

    def get_job_state(self, job_id: str) -> Optional[str]:
        """Returns 'queued', 'running', or None if not active."""
        with self._state_lock:
            return self._active_jobs.get(job_id)

    def get_active_job_ids(self) -> Set[str]:
        """Returns a snapshot set of currently queued/running job IDs."""
        with self._state_lock:
            return set(self._active_jobs.keys())

    def get_last_error(self, job_id: str) -> Optional[str]:
        """Returns the last recorded worker error for job_id, if any."""
        with self._state_lock:
            return self._last_errors.get(job_id)

    def submit_job(
        self,
        app: Any,
        job_id: str,
        runner_fn: Callable[[Any, str], Any],
        *,
        job_label: str = "pipeline"
    ) -> Optional[concurrent.futures.Future]:
        """
        Submits a dubbing job to the bounded worker pool unless already active.
        """
        with self._state_lock:
            if job_id in self._active_jobs:
                logger.warning(
                    f"[JOB_WORKER] Duplicate submission blocked for active job '{job_id}' "
                    f"(state={self._active_jobs[job_id]})."
                )
                return None

            self._ensure_executor()
            self._active_jobs[job_id] = "queued"
            self._last_errors.pop(job_id, None)
            future = self._executor.submit(
                self._execute_job,
                app,
                job_id,
                runner_fn,
                job_label
            )
            self._futures[job_id] = future

        logger.info(
            f"[JOB_WORKER] Queued job '{job_id}' ({job_label}) on bounded worker pool "
            f"(max_workers={self.max_workers})."
        )
        return future

    def _mark_job_failed_safely(
        self,
        app: Any,
        job_id: str,
        error_msg: str,
        step_name: str = "Worker Execution"
    ) -> None:
        """Records FAILED status and step log in SQLite without raising secondary errors."""
        from database.db import db
        from models.job import DubbingJob, JobStepLog

        try:
            with app.app_context():
                try:
                    db.session.rollback()
                except Exception:
                    pass

                job = db.session.get(DubbingJob, job_id)
                if not job:
                    return

                curr_status = (job.status or "").strip().lower()
                if curr_status in TERMINAL_STATUSES:
                    return

                job.status = "FAILED"
                job.progress = 0
                job.current_step = f"{step_name} Failed"
                job.error_message = error_msg
                job.updated_at = datetime.now(timezone.utc)

                log = JobStepLog(
                    job_id=job_id,
                    step_name=step_name,
                    status="failed",
                    message=error_msg,
                    timestamp=datetime.now(timezone.utc)
                )
                db.session.add(log)
                db.session.commit()
        except Exception as db_exc:
            logger.error(
                f"[JOB_WORKER] Failed to persist FAILED status for job '{job_id}': {db_exc}"
            )
        finally:
            try:
                db.session.remove()
            except Exception:
                pass

    def _execute_job(
        self,
        app: Any,
        job_id: str,
        runner_fn: Callable[[Any, str], Any],
        job_label: str
    ) -> Any:
        """Executes job under GPU serialization lock with comprehensive exception capture."""
        from database.db import db
        from models.job import DubbingJob

        with self._state_lock:
            self._active_jobs[job_id] = "running"

        logger.info(f"[JOB_WORKER] Acquiring GPU execution lock for job '{job_id}' ({job_label})...")
        result = False
        unhandled_exc: Optional[BaseException] = None

        try:
            with self.gpu_lock:
                logger.info(f"[JOB_WORKER] Starting execution of job '{job_id}' ({job_label}).")
                with app.app_context():
                    result = runner_fn(app, job_id)
                    try:
                        db.session.remove()
                    except Exception:
                        pass
        except BaseException as exc:
            unhandled_exc = exc
            err_msg = f"Unhandled worker exception in {job_label} ({type(exc).__name__}): {exc}"
            with self._state_lock:
                self._last_errors[job_id] = err_msg
            logger.exception(f"[JOB_WORKER] {err_msg} for job '{job_id}'")
            self._mark_job_failed_safely(app, job_id, error_msg=err_msg, step_name="Worker Execution")
            result = False
        finally:
            # Ensure non-terminal jobs never linger if runner aborted cleanly without failing status
            if unhandled_exc is None and result is False:
                try:
                    with app.app_context():
                        job = db.session.get(DubbingJob, job_id)
                        if job and (job.status or "").strip().lower() not in TERMINAL_STATUSES:
                            self._mark_job_failed_safely(
                                app,
                                job_id,
                                error_msg="Pipeline terminated without reaching COMPLETED status.",
                                step_name="Worker Execution"
                            )
                except Exception:
                    pass
                finally:
                    try:
                        db.session.remove()
                    except Exception:
                        pass

            with self._state_lock:
                self._active_jobs.pop(job_id, None)
                self._futures.pop(job_id, None)

            logger.info(f"[JOB_WORKER] Released GPU lock and finished lifecycle for job '{job_id}' (result={result}).")

        return result

    def recover_interrupted_jobs(
        self,
        app: Any,
        *,
        stale_threshold_seconds: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Inspects DubbingJob rows on startup and safely recovers jobs left in non-terminal
        in-progress states due to a prior server shutdown. Never touches COMPLETED, FAILED,
        or currently active jobs running in this worker process.
        """
        from database.db import db
        from models.job import DubbingJob, JobStepLog

        recovered: List[Dict[str, Any]] = []
        now_utc = datetime.now(timezone.utc)

        with app.app_context():
            try:
                jobs = DubbingJob.query.all()
                for job in jobs:
                    status_norm = (job.status or "").strip().lower()
                    if status_norm in TERMINAL_STATUSES or status_norm not in INTERRUPTED_STATUSES:
                        continue

                    if self.is_job_active(job.id):
                        logger.info(
                            f"[STARTUP_RECOVERY] Skipping active job '{job.id}' currently managed by worker."
                        )
                        continue

                    if stale_threshold_seconds is not None and stale_threshold_seconds > 0:
                        ref_dt = job.updated_at or job.created_at
                        if ref_dt is not None:
                            if ref_dt.tzinfo is None:
                                ref_dt = ref_dt.replace(tzinfo=timezone.utc)
                            age_sec = (now_utc - ref_dt).total_seconds()
                            if age_sec < stale_threshold_seconds:
                                continue

                    prev_status = job.status
                    prev_progress = int(job.progress or 0)

                    # Inspect existing intermediate artifacts on disk
                    job_temp_dir = Path("temp") / "jobs" / job.id
                    found_artifacts: List[str] = []
                    if job_temp_dir.exists():
                        for rel in (
                            "audio",
                            "asr/transcription.json",
                            "diarization/speaker_segments.json",
                            "translation/translated_segments.json",
                            "alignment/final_aligned_audio.wav",
                        ):
                            cand = job_temp_dir / rel
                            if cand.exists():
                                found_artifacts.append(rel)

                    source_exists = bool(job.video_path and os.path.exists(job.video_path))
                    reason = (
                        f"Interrupted at stage '{prev_status}' ({prev_progress}%) due to previous server shutdown "
                        f"or worker termination."
                    )

                    meta = job.get_processing_metadata()
                    meta["startup_recovery"] = {
                        "recovered_at": now_utc.isoformat(),
                        "previous_status": prev_status,
                        "previous_progress": prev_progress,
                        "reason": reason,
                        "recoverable": source_exists,
                        "completed_artifacts": found_artifacts,
                    }
                    job.processing_metadata_json = json.dumps(meta)
                    job.status = "FAILED"
                    job.progress = 0
                    job.current_step = f"Interrupted during {prev_status} (Recovered on Startup)"
                    job.error_message = reason
                    job.updated_at = now_utc

                    step_log = JobStepLog(
                        job_id=job.id,
                        step_name="Startup Recovery",
                        status="failed",
                        message=f"{reason} Source present={source_exists}; artifacts={found_artifacts}.",
                        timestamp=now_utc
                    )
                    db.session.add(step_log)
                    db.session.commit()

                    logger.warning(
                        f"[STARTUP_RECOVERY] Recovered interrupted job '{job.id}' "
                        f"(was '{prev_status}' {prev_progress}% -> marked FAILED; artifacts={found_artifacts})."
                    )
                    recovered.append({
                        "job_id": job.id,
                        "previous_status": prev_status,
                        "previous_progress": prev_progress,
                        "reason": reason,
                        "recoverable": source_exists,
                        "completed_artifacts": found_artifacts,
                    })
            except Exception as exc:
                logger.exception(f"[STARTUP_RECOVERY] Error during startup job recovery: {exc}")
                try:
                    db.session.rollback()
                except Exception:
                    pass
            finally:
                try:
                    db.session.remove()
                except Exception:
                    pass

        return recovered

    def wait_for_all(self, timeout: Optional[float] = None) -> None:
        """Waits for currently queued futures to finish (primarily for tests/graceful shutdown)."""
        with self._state_lock:
            pending = list(self._futures.values())
        for fut in pending:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def shutdown(self, wait: bool = False) -> None:
        """Cleanly shuts down the bounded worker pool."""
        if self._shutdown:
            return
        self._shutdown = True
        try:
            self._executor.shutdown(wait=wait, cancel_futures=False)
        except Exception:
            pass


# Global singleton background worker manager
job_worker = BackgroundJobManager()
