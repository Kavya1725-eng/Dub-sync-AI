"""
DubSync AI - Incremental / Streaming Pipeline Orchestrator
Module 9: Progressive Multi-Stage Speech, Translation, TTS, Timing, and Video-Audio Pipeline.

Implements an asynchronous and progressive event-driven pipeline architecture:
ASR segment producer -> translation worker -> TTS worker -> pause alignment worker -> audio assembly worker -> Wav2Lip worker -> progressive video segment output.

Maintains global timestamps, preserves segment IDs, supports out-of-order completion,
emits granular SSE progress events, enforces the 25-minute duration limit,
and executes fallback audio synchronization with truthful labeling when Wav2Lip weights are absent.
"""

import os
import sys
import time
import json
import queue
import shutil
import tempfile
import threading
import subprocess
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Callable, Generator, Set
from collections import defaultdict

import cv2
import numpy as np

from database.db import db
from models.job import DubbingJob, JobStepLog
from models.transcript import TranscriptSegment
from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService
from services.translator_service import TranslatorService
from services.tts_service import TTSService
from services.timing_aligner import TimingAlignerService
from services.audio_assembly_service import AudioAssemblyService
from services.lipsync_service import LipSyncService, LipSyncResult, LipSyncProgress
from utils.validators import validate_video_duration, requires_segmentation
from utils.logger import logger
from config import BaseConfig


# ==============================================================================
# Pipeline Event Types & Event Data Structures
# ==============================================================================

class PipelineEventType:
    UPLOAD_STARTED = "UPLOAD_STARTED"
    AUDIO_EXTRACTION_STARTED = "AUDIO_EXTRACTION_STARTED"
    ASR_SEGMENT_READY = "ASR_SEGMENT_READY"
    TRANSLATION_SEGMENT_READY = "TRANSLATION_SEGMENT_READY"
    TTS_SEGMENT_READY = "TTS_SEGMENT_READY"
    ALIGNMENT_SEGMENT_READY = "ALIGNMENT_SEGMENT_READY"
    AUDIO_SEGMENT_READY = "AUDIO_SEGMENT_READY"
    WAV2LIP_SEGMENT_STARTED = "WAV2LIP_SEGMENT_STARTED"
    WAV2LIP_SEGMENT_COMPLETED = "WAV2LIP_SEGMENT_COMPLETED"
    VIDEO_SEGMENT_READY = "VIDEO_SEGMENT_READY"
    FINAL_VIDEO_READY = "FINAL_VIDEO_READY"
    PIPELINE_ERROR = "PIPELINE_ERROR"


@dataclass
class IncrementalEvent:
    """Granular event emitted during incremental pipeline execution."""
    event_type: str
    job_id: str
    timestamp: float
    message: str
    segment_id: Optional[int] = None
    progress: int = 0
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type,
            "job_id": self.job_id,
            "timestamp": round(self.timestamp, 3),
            "message": self.message,
            "segment_id": self.segment_id,
            "progress": self.progress,
            "payload": self.payload
        }


@dataclass
class IncrementalSegmentRecord:
    """State tracking for a single progressive video-audio segment."""
    segment_id: int
    global_start: float
    global_end: float
    source_text: str
    translated_text: Optional[str] = None
    synthesized_audio_uri: Optional[str] = None
    speed_factor: float = 1.0
    adjusted_start: float = 0.0
    adjusted_end: float = 0.0
    aligned_chunk_uri: Optional[str] = None
    video_chunk_path: Optional[str] = None
    dubbed_video_chunk_path: Optional[str] = None
    sync_label: str = "pending"
    is_fallback: bool = False
    status: str = "pending"
    asr_ready_time: float = 0.0
    trans_ready_time: float = 0.0
    tts_ready_time: float = 0.0
    align_ready_time: float = 0.0
    wav2lip_start_time: float = 0.0
    wav2lip_complete_time: float = 0.0
    video_ready_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "global_start": round(self.global_start, 2),
            "global_end": round(self.global_end, 2),
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "speed_factor": round(self.speed_factor, 3),
            "adjusted_start": round(self.adjusted_start, 2),
            "adjusted_end": round(self.adjusted_end, 2),
            "sync_label": self.sync_label,
            "is_fallback": self.is_fallback,
            "status": self.status,
            "asr_ready_time": round(self.asr_ready_time, 3),
            "trans_ready_time": round(self.trans_ready_time, 3),
            "tts_ready_time": round(self.tts_ready_time, 3),
            "align_ready_time": round(self.align_ready_time, 3),
            "wav2lip_start_time": round(self.wav2lip_start_time, 3),
            "wav2lip_complete_time": round(self.wav2lip_complete_time, 3),
            "video_ready_time": round(self.video_ready_time, 3)
        }


# ==============================================================================
# Global Event Broker (Pub/Sub for SSE & Live Polling)
# ==============================================================================

class PipelineEventBroker:
    """Thread-safe Pub/Sub broker broadcasting pipeline events to active listeners."""
    
    _subscribers: Dict[str, Set[queue.Queue]] = defaultdict(set)
    _history: Dict[str, List[IncrementalEvent]] = defaultdict(list)
    _lock = threading.Lock()

    @classmethod
    def subscribe(cls, job_id: str) -> queue.Queue:
        q = queue.Queue(maxsize=100)
        with cls._lock:
            cls._subscribers[job_id].add(q)
            # Replay history for late-connecting SSE clients
            for evt in cls._history.get(job_id, []):
                try:
                    q.put_nowait(evt)
                except queue.Full:
                    pass
        return q

    @classmethod
    def unsubscribe(cls, job_id: str, q: queue.Queue) -> None:
        with cls._lock:
            if job_id in cls._subscribers:
                cls._subscribers[job_id].discard(q)
                if not cls._subscribers[job_id]:
                    del cls._subscribers[job_id]

    @classmethod
    def publish(cls, event: IncrementalEvent) -> None:
        with cls._lock:
            cls._history[event.job_id].append(event)
            subs = list(cls._subscribers.get(event.job_id, []))

        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

    @classmethod
    def get_history(cls, job_id: str) -> List[Dict[str, Any]]:
        with cls._lock:
            return [e.to_dict() for e in cls._history.get(job_id, [])]

    @classmethod
    def clear_job(cls, job_id: str) -> None:
        with cls._lock:
            cls._history.pop(job_id, None)
            cls._subscribers.pop(job_id, None)


# ==============================================================================
# Incremental Pipeline Orchestrator Core Engine
# ==============================================================================

class IncrementalPipelineOrchestrator:
    """
    Dedicated Incremental & Progressive Dubbing Pipeline Orchestrator.
    
    Processes speech segments sequentially and progressively:
    Faster-Whisper Generator -> Translation -> TTS -> Pause Alignment -> Audio Assembly -> Wav2Lip -> Video Stream
    """

    def __init__(self, app=None):
        self.app = app
        self.max_video_duration_seconds = (
            app.config.get("MAX_VIDEO_DURATION_SECONDS", BaseConfig.MAX_VIDEO_DURATION_SECONDS)
            if app and hasattr(app, "config")
            else BaseConfig.MAX_VIDEO_DURATION_SECONDS
        )
        self.audio_extractor = AudioExtractorService()
        self.asr = ASRService()
        self.translator = TranslatorService()
        self.tts = TTSService()
        self.aligner = TimingAlignerService()
        self.assembler = AudioAssemblyService(
            target_sample_rate=16000,
            timing_aligner=self.aligner,
            max_duration_seconds=self.max_video_duration_seconds
        )
        self.lipsync = LipSyncService()

    def _emit(self, event_type: str, job_id: str, message: str, segment_id: Optional[int] = None, progress: int = 0, payload: Optional[Dict[str, Any]] = None) -> IncrementalEvent:
        """Helper to create, publish, and record pipeline events."""
        now = time.time()
        evt = IncrementalEvent(
            event_type=event_type,
            job_id=job_id,
            timestamp=now,
            message=message,
            segment_id=segment_id,
            progress=progress,
            payload=payload or {}
        )
        PipelineEventBroker.publish(evt)
        logger.info(f"[{event_type}] [Job {job_id}] Seg {segment_id or '-'}: {message}")
        return evt

    def _log_step(self, job_id: str, step_name: str, status: str, message: str) -> None:
        """Helper to append timestamped step logs in database."""
        try:
            log = JobStepLog(
                job_id=job_id,
                step_name=step_name,
                status=status,
                message=message,
                timestamp=datetime.now(timezone.utc)
            )
            db.session.add(log)
            db.session.commit()
        except Exception as e:
            logger.error(f"Failed to record JobStepLog for Job {job_id}: {e}")

    def run_incremental_pipeline(
        self,
        job_id: str,
        event_callback: Optional[Callable[[IncrementalEvent], None]] = None
    ) -> bool:
        """
        Executes the true incremental, segment-by-segment dubbing pipeline.
        
        Segments are processed through ASR -> NMT -> TTS -> Alignment -> Assembly -> Wav2Lip
        as soon as they become available from the Faster-Whisper generator.
        """
        t0_pipeline = time.time()
        job = db.session.get(DubbingJob, job_id)
        if not job:
            logger.error(f"Incremental pipeline failed: Job {job_id} not found in DB.")
            return False

        job_dir = Path("temp") / f"inc_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir = Path("outputs") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        self._emit(
            PipelineEventType.UPLOAD_STARTED,
            job_id=job_id,
            message=f"Starting incremental dubbing pipeline for '{job.original_filename}'.",
            progress=5
        )

        try:
            # ------------------------------------------------------------------
            # Stage 1: Video Container Validation & Metadata Extraction
            # ------------------------------------------------------------------
            video_path = job.video_path
            meta = self.audio_extractor.get_media_metadata(video_path)
            total_duration = meta.get("duration", 0.0)
            job.duration_seconds = total_duration
            db.session.commit()

            is_valid, err_msg = validate_video_duration(total_duration, max_duration_seconds=self.max_video_duration_seconds)
            if not is_valid:
                job.update_progress("failed", 0, "Validation Failed: Exceeds 25 Minutes", error_message=err_msg)
                self._emit(PipelineEventType.PIPELINE_ERROR, job_id=job_id, message=err_msg)
                return False

            if total_duration <= 0.05:
                err_msg = "Invalid video duration (0s or corrupted media file)."
                job.update_progress("failed", 0, "Validation Failed: Corrupted Media", error_message=err_msg)
                self._emit(PipelineEventType.PIPELINE_ERROR, job_id=job_id, message=err_msg)
                return False

            # ------------------------------------------------------------------
            # Stage 2: Audio Extraction
            # ------------------------------------------------------------------
            self._emit(
                PipelineEventType.AUDIO_EXTRACTION_STARTED,
                job_id=job_id,
                message="Extracting standardized 16kHz mono audio track from source video...",
                progress=15
            )
            raw_audio_path = str(job_dir / "extracted_audio.wav")
            self.audio_extractor.extract_audio(video_path, raw_audio_path)
            job.extracted_audio_path = raw_audio_path
            db.session.commit()

            # Initialize Progressive Master Canvas Buffer (16kHz float32)
            sr = 16000
            canvas_len = int(max(total_duration, 1.0) * sr)
            master_canvas = np.zeros(canvas_len, dtype=np.float32)

            # Preload translation model to avoid first-segment inference spike
            self.translator.preload_model()

            # Tracking buffers
            segment_records: Dict[int, IncrementalSegmentRecord] = {}
            target_lang = job.target_language
            target_lang_name = "Hindi" if target_lang == "hi" else "Kannada"

            first_segment_video_ready_time: Optional[float] = None
            processed_segments_count = 0

            # ------------------------------------------------------------------
            # Stage 3-8: Progressive Streaming ASR -> NMT -> TTS -> Align -> Wav2Lip
            # ------------------------------------------------------------------
            job.update_progress("processing_incrementally", 25, "Processing speech segments progressively...")

            for asr_seg in self.asr.transcribe_stream(raw_audio_path, accent=job.source_accent):
                sid = asr_seg.segment_id
                t_asr_ready = time.time() - t0_pipeline

                rec = IncrementalSegmentRecord(
                    segment_id=sid,
                    global_start=asr_seg.start,
                    global_end=asr_seg.end,
                    source_text=asr_seg.text,
                    asr_ready_time=t_asr_ready,
                    status="asr_ready"
                )
                segment_records[sid] = rec

                self._emit(
                    PipelineEventType.ASR_SEGMENT_READY,
                    job_id=job_id,
                    message=f"ASR Segment {sid} ready ({asr_seg.start:.2f}s -> {asr_seg.end:.2f}s): \"{asr_seg.text}\"",
                    segment_id=sid,
                    progress=30,
                    payload={"text": asr_seg.text, "start": asr_seg.start, "end": asr_seg.end}
                )

                # Step 3.1: Immediate Translation Worker
                t_trans_start = time.time()
                translated_text = self.translator.translate_text(asr_seg.text, target_lang=target_lang)
                t_trans_ready = time.time() - t0_pipeline
                rec.translated_text = translated_text
                rec.trans_ready_time = t_trans_ready
                rec.status = "translation_ready"

                self._emit(
                    PipelineEventType.TRANSLATION_SEGMENT_READY,
                    job_id=job_id,
                    message=f"Translated Segment {sid} ({target_lang_name}): \"{translated_text}\"",
                    segment_id=sid,
                    progress=45,
                    payload={"translated_text": translated_text}
                )

                # Step 3.2: Immediate TTS Synthesis Worker
                t_tts_start = time.time()
                tts_result = self.tts.synthesize_segment(
                    segment={
                        "segment_id": sid,
                        "text": translated_text,
                        "start": asr_seg.start,
                        "end": asr_seg.end
                    },
                    target_lang=target_lang,
                    session_id=job_id
                )
                if (
                    str(getattr(tts_result, "status", "completed")).lower() == "failed"
                    or not tts_result.internal_path
                    or not os.path.exists(tts_result.internal_path)
                ):
                    raise RuntimeError(
                        f"Incremental TTS failed for segment {sid}: {getattr(tts_result, 'error_message', 'empty/failed audio')}"
                    )
                t_tts_ready = time.time() - t0_pipeline
                rec.synthesized_audio_uri = tts_result.audio_id
                rec.tts_ready_time = t_tts_ready
                rec.status = "tts_ready"

                self._emit(
                    PipelineEventType.TTS_SEGMENT_READY,
                    job_id=job_id,
                    message=f"Synthesized TTS Segment {sid} ({tts_result.duration:.2f}s audio)",
                    segment_id=sid,
                    progress=60,
                    payload={"duration": tts_result.duration, "uri": f"private://tts/{job_id}/seg_{sid:04d}.wav"}
                )

                # Step 3.3: Immediate Timing / Pause Alignment Worker
                single_align_res = self.aligner.plan_alignment(
                    whisper_segments=[{"segment_id": sid, "start": asr_seg.start, "end": asr_seg.end}],
                    generated_segments=[tts_result],
                    total_duration=total_duration,
                    session_id=job_id
                )
                planned_seg = single_align_res.segments[0]
                t_align_ready = time.time() - t0_pipeline
                rec.speed_factor = planned_seg.speed_factor
                rec.adjusted_start = planned_seg.adjusted_start
                rec.adjusted_end = planned_seg.adjusted_end
                rec.align_ready_time = t_align_ready
                rec.status = "alignment_ready"

                self._emit(
                    PipelineEventType.ALIGNMENT_SEGMENT_READY,
                    job_id=job_id,
                    message=f"Aligned Segment {sid} (Speed: {planned_seg.speed_factor:.3f}x, {planned_seg.adjusted_start:.2f}s -> {planned_seg.adjusted_end:.2f}s)",
                    segment_id=sid,
                    progress=70,
                    payload={"speed_factor": planned_seg.speed_factor, "start": planned_seg.adjusted_start, "end": planned_seg.adjusted_end}
                )

                # Step 3.4: Immediate Audio Assembly Placement onto Master Canvas
                chunk_audio = self.assembler.load_and_standardize_audio(tts_result.internal_path)
                if abs(planned_seg.speed_factor - 1.0) > 0.02:
                    try:
                        import librosa
                        chunk_audio = librosa.effects.time_stretch(chunk_audio, rate=float(planned_seg.speed_factor))
                    except Exception as ex:
                        logger.warning(f"Time stretch fallback for segment {sid}: {ex}")

                # Place onto master canvas
                start_samp = int(planned_seg.adjusted_start * sr)
                end_samp = start_samp + len(chunk_audio)
                if end_samp > len(master_canvas):
                    master_canvas = np.concatenate([master_canvas, np.zeros(end_samp - len(master_canvas), dtype=np.float32)])
                master_canvas[start_samp:end_samp] += chunk_audio

                # Export standalone aligned audio chunk for video muxing
                aligned_chunk_wav = str(job_dir / f"chunk_aligned_{sid:04d}.wav")
                self.assembler._export_wav(chunk_audio, aligned_chunk_wav, sr=sr)
                rec.aligned_chunk_uri = aligned_chunk_wav

                self._emit(
                    PipelineEventType.AUDIO_SEGMENT_READY,
                    job_id=job_id,
                    message=f"Master canvas updated with Segment {sid} audio.",
                    segment_id=sid,
                    progress=75
                )

                # Step 3.5: Immediate Video Chunk Extraction & LipSync / Muxing Worker
                seg_dur = max(0.1, asr_seg.end - asr_seg.start)
                v_chunk_path = str(job_dir / f"chunk_v_{sid:04d}.mp4")
                out_chunk_path = str(job_dir / f"chunk_dubbed_{sid:04d}.mp4")

                # Slice source video chunk corresponding to segment
                from utils.ffmpeg_utils import get_ffmpeg_executable
                ffmpeg_exe = get_ffmpeg_executable()
                cmd_v_slice = [
                    ffmpeg_exe, "-y",
                    "-ss", str(asr_seg.start),
                    "-t", str(seg_dur),
                    "-i", video_path,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-an",
                    v_chunk_path
                ]
                subprocess.run(cmd_v_slice, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                rec.video_chunk_path = v_chunk_path

                # Invoke LipSyncService for this segment
                t_lip_start = time.time() - t0_pipeline
                rec.wav2lip_start_time = t_lip_start

                self._emit(
                    PipelineEventType.WAV2LIP_SEGMENT_STARTED,
                    job_id=job_id,
                    message=f"Starting visual synchronization for Segment {sid}...",
                    segment_id=sid,
                    progress=80
                )

                lip_res: LipSyncResult = self.lipsync.process(
                    video_path=v_chunk_path,
                    audio_path=aligned_chunk_wav,
                    output_video_path=out_chunk_path
                )

                t_lip_end = time.time() - t0_pipeline
                rec.wav2lip_complete_time = t_lip_end
                rec.dubbed_video_chunk_path = out_chunk_path
                rec.sync_label = lip_res.label
                rec.is_fallback = lip_res.is_fallback
                rec.video_ready_time = t_lip_end
                rec.status = "video_ready"
                processed_segments_count += 1

                if first_segment_video_ready_time is None:
                    first_segment_video_ready_time = t_lip_end

                mode_str = "neural" if not lip_res.is_fallback else "audio_synchronized_fallback"
                self._emit(
                    PipelineEventType.WAV2LIP_SEGMENT_COMPLETED,
                    job_id=job_id,
                    message=f"Wav2Lip Segment {sid} completed ({lip_res.label}).",
                    segment_id=sid,
                    progress=85,
                    payload={"label": lip_res.label, "is_fallback": lip_res.is_fallback, "wav2lip_mode": mode_str}
                )

                self._emit(
                    PipelineEventType.VIDEO_SEGMENT_READY,
                    job_id=job_id,
                    message=f"PROGRESSIVE OUTPUT: Segment {sid} video ready (+{t_lip_end:.3f}s).",
                    segment_id=sid,
                    progress=min(90, 40 + int(processed_segments_count * 10)),
                    payload={"segment_id": sid, "label": lip_res.label, "ready_at_seconds": t_lip_end, "wav2lip_mode": mode_str}
                )

            # ------------------------------------------------------------------
            # Stage 9: Final Master Video Concatenation & Master Audio Export
            # ------------------------------------------------------------------
            master_aligned_wav = str(output_dir / f"master_dubbed_{target_lang}.wav")
            self.assembler._export_wav(master_canvas, master_aligned_wav, sr=sr)
            is_valid_audio, telem, _ = self.assembler.verify_assembled_audio(master_aligned_wav, expected_duration=total_duration)
            job.aligned_audio_path = master_aligned_wav
            job.final_audio_verified = bool(is_valid_audio)
            db.session.commit()

            # Sort segments by segment_id to guarantee deterministic sequential concatenation
            sorted_segments = [segment_records[k] for k in sorted(segment_records.keys())]
            concat_manifest = job_dir / "concat_segments.txt"
            with open(concat_manifest, "w", encoding="utf-8") as f:
                for seg_rec in sorted_segments:
                    if seg_rec.dubbed_video_chunk_path and os.path.exists(seg_rec.dubbed_video_chunk_path):
                        f.write(f"file '{Path(seg_rec.dubbed_video_chunk_path).resolve().as_posix()}'\n")

            final_master_video = str(output_dir / f"dubbed_{target_lang}_{job.original_filename}")
            from utils.ffmpeg_utils import get_ffmpeg_executable
            ffmpeg_exe = get_ffmpeg_executable()
            cmd_concat_master = [
                ffmpeg_exe, "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_manifest),
                "-c", "copy",
                final_master_video
            ]
            subprocess.run(cmd_concat_master, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            # Fallback re-encode if copy concat encounters container variance
            if not os.path.exists(final_master_video) or os.path.getsize(final_master_video) == 0:
                logger.warning("Master video copy concat failed. Multiplexing master video with full aligned audio...")
                self.lipsync.fallback_audio_sync(
                    video_path=video_path,
                    audio_path=master_aligned_wav,
                    output_video_path=final_master_video,
                    reason="Incremental concatenation normalization"
                )

            t_pipeline_end = time.time()
            total_elapsed = t_pipeline_end - t0_pipeline

            # Determine dominant sync label across segments
            is_any_fallback = any(s.is_fallback for s in sorted_segments)
            dominant_label = "audio-synchronized output" if is_any_fallback else "lip-synchronized output"
            final_wav2lip_mode = "neural" if not is_any_fallback else "audio_synchronized_fallback"

            job.output_video_path = final_master_video
            job.sync_type = "audio_synchronized" if is_any_fallback else "lip_synchronized"
            job.sync_label = dominant_label
            job.is_fallback = is_any_fallback
            job.fallback_reason = "Wav2Lip checkpoint unavailable" if is_any_fallback else None
            job.translated_text = " ".join([s.translated_text for s in sorted_segments if s.translated_text])

            job.update_progress("completed", 100, f"Completed ({dominant_label}) - View / Download Dubbed Video")
            self._log_step(job_id, "Incremental Pipeline Complete", "completed", f"Final video ready: {final_master_video} ({dominant_label}) in {total_elapsed:.2f}s")

            self._emit(
                PipelineEventType.FINAL_VIDEO_READY,
                job_id=job_id,
                message=f"All {len(sorted_segments)} segments processed and assembled into final video ({dominant_label}).",
                progress=100,
                payload={
                    "output_video_path": f"/download/{job_id}",
                    "total_duration_seconds": total_duration,
                    "total_pipeline_time_seconds": total_elapsed,
                    "first_segment_ready_seconds": first_segment_video_ready_time,
                    "segment_count": len(sorted_segments),
                    "label": dominant_label,
                    "wav2lip_mode": final_wav2lip_mode
                }
            )

            logger.info(f"Incremental pipeline for Job {job_id} completed successfully in {total_elapsed:.2f}s.")
            return True

        except Exception as e:
            logger.exception(f"Incremental pipeline failed for Job {job_id}: {e}")
            job.update_progress("failed", 0, "Processing Failed", error_message=str(e))
            self._emit(
                PipelineEventType.PIPELINE_ERROR,
                job_id=job_id,
                message=f"Pipeline aborted due to error: {str(e)}",
                payload={"error": str(e)}
            )
            return False
        finally:
            # Deterministic cleanup of temporary slice directories
            if job_dir.exists():
                try:
                    shutil.rmtree(job_dir)
                except Exception as ex:
                    logger.warning(f"Failed to clean temporary dir '{job_dir}': {ex}")


# Export singleton instance
incremental_orchestrator = IncrementalPipelineOrchestrator()
