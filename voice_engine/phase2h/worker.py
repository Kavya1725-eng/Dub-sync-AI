"""Isolated persistent single-GPU worker prototype for Phase 2H (DubSync AI).

Features:
- Loads unmodified Phase 2G `IndicF5Adapter` ONCE at worker startup (`strict=True` 447/447 + SHA-256).
- Dedicated single worker thread + local FIFO `queue.Queue` => strictly ONE GPU inference job at a time.
- Supports Hindi ('hi') and Kannada ('kn') ONLY; C4 primary, C3/C2 explicit fallbacks.
- Preserves strict per-speaker reference isolation via Phase 2G `SpeakerManager`.
- Per-job error recovery: bad requests / isolation errors fail ONLY that job without crashing worker.
- Hard thermal safety stop at >= 85°C: halts worker, releases safe temp CUDA memory, cancels queued jobs.
- Graceful shutdown, temp-file cleanup, live health/status reporting, and clean restart lifecycle.

Does NOT connect to Flask, PostgreSQL, Redis, or any production queue.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from voice_engine.phase2g.adapter import IndicF5Adapter, query_gpu_telemetry
from voice_engine.phase2g.config import (
    DEFAULT_HF_CACHE,
    THERMAL_HARD_STOP_C,
)
from voice_engine.phase2g.exceptions import (
    InvalidInputTextError,
    Phase2GError,
    ReferenceAudioError,
    SpeakerIsolationError,
    ThermalSafetyError,
    UnsupportedConfigurationError,
    UnsupportedLanguageError,
)
from voice_engine.phase2h.protocol import JobResult, SynthesisJobRequest, validate_job_request

_REJECT_EXCEPTIONS = (
    UnsupportedLanguageError,
    InvalidInputTextError,
    ReferenceAudioError,
    UnsupportedConfigurationError,
    ValueError,
)


class PersistentIndicF5Worker:
    """Single-process, single-GPU persistent worker with local FIFO job queue."""

    def __init__(
        self,
        *,
        hf_cache: str | Path = DEFAULT_HF_CACHE,
        device: str = "cuda",
        verify_sha256: bool = True,
        allow_fp32_fallback: bool = False,
        thermal_hard_stop_c: int = THERMAL_HARD_STOP_C,
        max_queue_size: int = 32,
        temp_dir: Optional[str | Path] = None,
    ):
        self.hf_cache = Path(hf_cache)
        self.device = device
        self.verify_sha256 = verify_sha256
        self.allow_fp32_fallback = allow_fp32_fallback
        self.thermal_hard_stop_c = int(thermal_hard_stop_c)
        self.max_queue_size = int(max_queue_size)
        self.temp_dir = Path(temp_dir) if temp_dir else (Path.home() / "dubsync_voice" / "work" / "phase2h_tmp")

        self._lock = threading.RLock()
        self._queue: queue.Queue[Optional[SynthesisJobRequest]] = queue.Queue(maxsize=self.max_queue_size)
        self._results: Dict[str, JobResult] = {}
        self._events: Dict[str, threading.Event] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop_requested = threading.Event()
        self._adapter: Optional[IndicF5Adapter] = None

        self.state: str = "STOPPED"  # STOPPED | STARTING | READY | BUSY | THERMAL_HALTED | STOPPING | FAILED
        self.started_at: Optional[float] = None
        self.start_count: int = 0
        self.last_error: Optional[str] = None
        self.counters: Dict[str, int] = {
            "submitted": 0,
            "succeeded": 0,
            "failed": 0,
            "rejected": 0,
            "thermal_aborted": 0,
            "cancelled": 0,
        }
        self._tracked_temps: List[Path] = []

    def start(self) -> Dict[str, Any]:
        """Start worker thread and load IndicF5 exactly once (idempotent when READY/BUSY)."""
        with self._lock:
            if self.state in ("READY", "BUSY", "STARTING"):
                return self.health()
            self.state = "STARTING"
            self.last_error = None
            self._stop_requested.clear()
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            # Clear stale sentinels if restarting
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            adapter = IndicF5Adapter(
                hf_cache=self.hf_cache,
                device=self.device,
                verify_sha256=self.verify_sha256,
                allow_fp32_fallback=self.allow_fp32_fallback,
                thermal_hard_stop_c=self.thermal_hard_stop_c,
            )
            try:
                adapter.load()
            except Exception as exc:
                self.state = "FAILED"
                self.last_error = f"{type(exc).__name__}: {exc}"
                adapter.cleanup()
                raise

            self._adapter = adapter
            self.started_at = time.time()
            self.start_count += 1
            self.state = "READY"
            self._thread = threading.Thread(target=self._run_loop, name="Phase2H-IndicF5-Worker", daemon=True)
            self._thread.start()
            return self.health()

    def submit(self, req: SynthesisJobRequest) -> JobResult:
        """Validate & enqueue a job onto the local FIFO queue. Returns initial JobResult."""
        with self._lock:
            if self.state == "THERMAL_HALTED":
                res = JobResult(
                    job_id=req.job_id,
                    state="THERMAL_ABORTED",
                    submitted_at=req.submitted_at,
                    finished_at=time.time(),
                    error_type="ThermalSafetyError",
                    error_message="Worker is halted due to GPU thermal safety limit (>=85°C).",
                )
                self._results[req.job_id] = res
                self.counters["submitted"] += 1
                self.counters["thermal_aborted"] += 1
                return res

            if self.state not in ("READY", "BUSY") or self._adapter is None:
                res = JobResult(
                    job_id=req.job_id,
                    state="REJECTED",
                    submitted_at=req.submitted_at,
                    finished_at=time.time(),
                    error_type="WorkerNotReadyError",
                    error_message=f"Worker cannot accept jobs in state '{self.state}'.",
                )
                self._results[req.job_id] = res
                self.counters["submitted"] += 1
                self.counters["rejected"] += 1
                return res

            # Pre-validate upfront (fast fail without touching GPU queue)
            bf16_ok = bool(self._adapter.checkpoint_meta.get("bf16_supported", False))
            try:
                validate_job_request(req, bf16_supported=bf16_ok, allow_fp32_fallback=self.allow_fp32_fallback)
            except _REJECT_EXCEPTIONS as exc:
                res = JobResult(
                    job_id=req.job_id,
                    state="REJECTED",
                    submitted_at=req.submitted_at,
                    finished_at=time.time(),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                self._results[req.job_id] = res
                self.counters["submitted"] += 1
                self.counters["rejected"] += 1
                return res

            ev = threading.Event()
            res = JobResult(job_id=req.job_id, state="QUEUED", submitted_at=req.submitted_at)
            try:
                self._queue.put_nowait(req)
            except queue.Full:
                res.state = "REJECTED"
                res.finished_at = time.time()
                res.error_type = "QueueFullError"
                res.error_message = f"Local job queue is full (max={self.max_queue_size})."
                self._results[req.job_id] = res
                self.counters["submitted"] += 1
                self.counters["rejected"] += 1
                return res

            self._results[req.job_id] = res
            self._events[req.job_id] = ev
            self.counters["submitted"] += 1
            return res

    def wait_for_job(self, job_id: str, timeout: float = 120.0) -> JobResult:
        with self._lock:
            res = self._results.get(job_id)
            ev = self._events.get(job_id)
        if res is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        if ev is not None and res.state in ("QUEUED", "RUNNING"):
            ev.wait(timeout=timeout)
        with self._lock:
            return self._results[job_id]

    def get_result(self, job_id: str) -> Optional[JobResult]:
        with self._lock:
            return self._results.get(job_id)

    def register_temp_file(self, path: str | Path) -> None:
        with self._lock:
            self._tracked_temps.append(Path(path))

    def _cleanup_temp_files(self) -> int:
        removed = 0
        with self._lock:
            targets = list(self._tracked_temps)
            self._tracked_temps.clear()
        for tp in targets:
            if tp.exists():
                try:
                    tp.unlink()
                    removed += 1
                except OSError:
                    pass
        if self.temp_dir.exists():
            for p in list(self.temp_dir.glob("*.tmp")):
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def _cancel_remaining_queue(self, reason: str, target_state: str = "CANCELLED") -> int:
        cancelled = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                continue
            with self._lock:
                res = self._results.get(item.job_id)
                if res and res.state == "QUEUED":
                    res.state = target_state
                    res.finished_at = time.time()
                    res.error_type = "ThermalSafetyError" if target_state == "THERMAL_ABORTED" else "WorkerStoppedError"
                    res.error_message = reason
                    self.counters["thermal_aborted" if target_state == "THERMAL_ABORTED" else "cancelled"] += 1
                    cancelled += 1
                ev = self._events.get(item.job_id)
                if ev:
                    ev.set()
        return cancelled

    def _run_loop(self) -> None:
        while not self._stop_requested.is_set():
            try:
                req = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if req is None:
                break

            with self._lock:
                if self.state == "THERMAL_HALTED":
                    res = self._results[req.job_id]
                    res.state = "THERMAL_ABORTED"
                    res.finished_at = time.time()
                    res.error_type = "ThermalSafetyError"
                    res.error_message = "Worker halted due to GPU thermal limit."
                    self.counters["thermal_aborted"] += 1
                    ev = self._events.get(req.job_id)
                    if ev:
                        ev.set()
                    continue
                self.state = "BUSY"
                res = self._results[req.job_id]
                res.state = "RUNNING"
                res.started_at = time.time()
                res.queue_wait_ms = round((res.started_at - res.submitted_at) * 1000.0, 2)

            t0 = time.perf_counter()
            try:
                assert self._adapter is not None
                out = self._adapter.generate_speech(
                    text=req.text,
                    language=req.language,
                    speaker_id=req.speaker_id,
                    reference_audio=req.reference_audio,
                    reference_text=req.reference_text,
                    output_path=req.output_path,
                    duration_target=req.duration_target,
                    quality_profile=req.quality_profile,
                    normalize=req.normalize,
                    trim_silence=req.trim_silence,
                    seed=req.seed,
                )
                with self._lock:
                    res.state = "SUCCEEDED"
                    res.adapter_result = out
                    res.finished_at = time.time()
                    res.exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.counters["succeeded"] += 1
                    self.state = "READY"
            except ThermalSafetyError as exc:
                with self._lock:
                    res.state = "THERMAL_ABORTED"
                    res.error_type = type(exc).__name__
                    res.error_message = str(exc)
                    res.finished_at = time.time()
                    res.exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.counters["thermal_aborted"] += 1
                    self.last_error = str(exc)
                    self.state = "THERMAL_HALTED"
                self._cancel_remaining_queue(f"Thermal abort triggered: {exc}", target_state="THERMAL_ABORTED")
            except (SpeakerIsolationError, Phase2GError, Exception) as exc:
                # Per-job isolation: recover cleanly and continue serving queued jobs!
                with self._lock:
                    res.state = "FAILED"
                    res.error_type = type(exc).__name__
                    res.error_message = str(exc)
                    res.finished_at = time.time()
                    res.exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.counters["failed"] += 1
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    if self.state != "THERMAL_HALTED":
                        self.state = "READY"
            finally:
                with self._lock:
                    ev = self._events.get(req.job_id)
                    if ev:
                        ev.set()

    def stop(self, *, drain: bool = False, join_timeout: float = 15.0) -> Dict[str, Any]:
        """Gracefully stop worker, clean temp files, unload model, and release GPU VRAM."""
        with self._lock:
            if self.state == "STOPPED":
                return {"already_stopped": True, "health": self.health()}
            self.state = "STOPPING"
            if not drain:
                self._cancel_remaining_queue("Worker shutdown requested.", target_state="CANCELLED")
            self._stop_requested.set()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            thread = self._thread
            adapter = self._adapter

        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout)

        temps_removed = self._cleanup_temp_files()
        cleanup_info = adapter.cleanup() if adapter is not None else {"model_unloaded": False, "speakers_invalidated": 0}
        with self._lock:
            self._adapter = None
            self._thread = None
            self.state = "STOPPED"
        return {
            "already_stopped": False,
            "temps_removed": temps_removed,
            "adapter_cleanup": cleanup_info,
            "health": self.health(),
        }

    def health(self) -> Dict[str, Any]:
        """Return structured live worker health & telemetry snapshot."""
        with self._lock:
            adapter = self._adapter
            return {
                "state": self.state,
                "start_count": self.start_count,
                "uptime_s": round(time.time() - self.started_at, 2) if (self.started_at and self.state != "STOPPED") else 0.0,
                "queue_depth": self._queue.qsize(),
                "counters": dict(self.counters),
                "model_loaded": bool(adapter and adapter.loaded),
                "adapter_call_count": adapter.call_count if adapter else 0,
                "checkpoint_sha256": adapter.checkpoint_meta.get("ckpt_sha256") if adapter else None,
                "checkpoint_revision": adapter.checkpoint_meta.get("ckpt_revision") if adapter else None,
                "cached_speakers": adapter.speaker_manager.list_speakers() if adapter else [],
                "thermal_hard_stop_c": self.thermal_hard_stop_c,
                "thermal_halted": self.state == "THERMAL_HALTED",
                "last_error": self.last_error,
                "gpu": query_gpu_telemetry(),
            }
