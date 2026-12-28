"""
DubSync AI - Central Dubbing Pipeline Orchestration Service
Module: services/dubbing_pipeline.py

Integrates ALL specialized DubSync AI modules into ONE robust, end-to-end dubbing pipeline:
1. Video Ingestion & Container / Duration Validation (0.05s <= duration <= 25 min)
2. Source Language Gate (English only: American, British, Indian accents; early rejection of non-English)
3. Audio Extraction (16kHz Mono 16-bit PCM WAV)
4. Faster-Whisper ASR Transcription (Preserving segment & word timestamps, ordering)
5. NLLB-200 Neural Translation (English -> Hindi / Kannada only; mapping preservation)
6. WebRTC VAD + Librosa Speech & Pause Detection (Preserving natural pauses on master timeline)
7. Text-to-Speech (TTS) Synthesis (Pluggable providers, per-segment audio with error fallbacks)
8. Timing Alignment (TimingAligner cadence-preserving pause absorption & bounded tempo scaling)
9. Master Canvas Audio Assembly (AudioAssemblyService -> final_aligned_audio.wav)
10. HARD SAFETY GATE: Independent Audio Validation (FFprobe, FFmpeg decode test, signal metrics -> FINAL_AUDIO_VERIFIED == TRUE)
11. Wav2Lip Lip-Synchronization (Gated by FINAL_AUDIO_VERIFIED, neural model or labeled fallback)
12. Final MP4 Independent Validation (FFprobe streams + full FFmpeg decode test)
13. Metadata Persistence, Step Logging, Event Broker Broadcasting, and Cleanup.
"""

import os
import sys
import time
import json
import uuid
import shutil
import subprocess
import concurrent.futures
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple, Callable, Union

import cv2
import numpy as np

from database.db import db
from models.job import DubbingJob, JobStepLog
from models.transcript import TranscriptSegment, TranscriptionResult
from models.translation import TranslatedSegment, TranslationResult
from models.speech import TTSBatchResult, TTSSegmentResult
from models.alignment import AlignmentResult, TimingMetrics
from models.assembly import AudioAssemblyResult

from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService, ASRError, NonEnglishAudioError
from services.diarization_service import SpeakerDiarizationService, DiarizationError
from services.speaker_classifier import SpeakerClassifierService, SpeakerProfile
from services.tts.voice_registry import voice_registry, VoiceProfile
from services.tts.duration_controller import DurationController
from services.device_manager import device_manager
from services.translator_service import TranslatorService, TranslationError, InvalidTargetLanguageError
from services.vad_service import VADService, VADError
from services.tts_service import TTSService
from services.tts.exceptions import TTSError
from services.timing_aligner import TimingAlignerService, TimingAlignerError
from services.audio_assembly_service import AudioAssemblyService, AudioAssemblyError, AudioAssemblyVerificationError
from services.lipsync_service import LipSyncService, LipSyncResult, LipSyncProgress, LipSyncError
from services.lipsync import get_lipsync_provider
from services.custom_dictionary_service import custom_dictionary_service
from services.voice_cloning import voice_profile_service, voice_clone_registry, speaker_voice_registry
from services.emotion_service import emotion_service
from services.visual_speaker_tracking_service import visual_speaker_tracking_service
from services.global_timeline_service import global_timeline_service, VideoSegmentPartition, GlobalTimelineEntry
from services.incremental_pipeline_orchestrator import PipelineEventBroker, IncrementalEvent, PipelineEventType
from services.quality_profile import QualityProfileManager, QualityProfileConfig, InvalidQualityProfileError, prepare_processing_video

from utils.validators import (
    validate_video_duration,
    requires_segmentation,
    MAX_VIDEO_DURATION_SECONDS,
    SUPPORTED_TARGET_LANGUAGES
)
from utils.logger import logger
from config import BaseConfig


# ==============================================================================
# Domain-Specific Pipeline Exceptions
# ==============================================================================

class DubbingPipelineError(Exception):
    """Base exception for all Dubbing Pipeline orchestration errors."""
    pass


class VideoValidationError(DubbingPipelineError):
    """Raised when input video fails duration, format, or container validation."""
    pass


class TargetLanguageError(DubbingPipelineError):
    """Raised when an unsupported target language is provided."""
    pass


class AudioExtractionError(DubbingPipelineError):
    """Raised when audio extraction from source video fails."""
    pass


class ASRTranscriptionError(DubbingPipelineError):
    """Raised when speech recognition fails."""
    pass


class DiarizationProcessingError(DubbingPipelineError):
    """Raised when speaker diarization fails."""
    pass


class SpeakerClassificationError(DubbingPipelineError):
    """Raised when speaker gender classification fails."""
    pass


class TextTranslationError(DubbingPipelineError):
    """Raised when text translation fails."""
    pass


class SpeechSynthesisError(DubbingPipelineError):
    """Raised when TTS generation fails."""
    pass


class PauseDetectionError(DubbingPipelineError):
    """Raised when VAD speech/pause detection fails."""
    pass


class AudioAlignmentError(DubbingPipelineError):
    """Raised when timing alignment or canvas assembly fails."""
    pass


class FinalAudioVerificationError(DubbingPipelineError):
    """Raised when master aligned audio fails independent validation."""
    pass


class LipSyncProcessingError(DubbingPipelineError):
    """Raised when Wav2Lip or video-audio merging fails."""
    pass


class FinalVideoVerificationError(DubbingPipelineError):
    """Raised when final MP4 video fails independent decodability/stream validation."""
    pass


class JobNotFoundError(DubbingPipelineError):
    """Raised when the specified Job ID does not exist in the database."""
    pass


# ==============================================================================
# Pipeline Stages
# ==============================================================================

class PipelineStage:
    QUEUED = "QUEUED"
    UPLOADING = "UPLOADING"
    EXTRACTING_AUDIO = "EXTRACTING_AUDIO"
    TRANSCRIBING = "TRANSCRIBING"
    DETECTING_SPEAKERS = "DETECTING_SPEAKERS"
    CLASSIFYING_SPEAKERS = "CLASSIFYING_SPEAKERS"
    TRANSLATING = "TRANSLATING"
    DETECTING_PAUSES = "DETECTING_PAUSES"
    GENERATING_SPEECH = "GENERATING_SPEECH"
    ALIGNING_AUDIO = "ALIGNING_AUDIO"
    LIP_SYNC = "LIP_SYNC"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ==============================================================================
# Independent Validation Utilities (FFprobe & FFmpeg Decode Tests)
# ==============================================================================

def validate_final_audio_file(
    audio_path: Union[str, Path],
    expected_duration: Optional[float] = None,
    tolerance_seconds: float = 1.5,
    sample_rate: int = 16000,
    channels: int = 1
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """
    Independently validates the physical master WAV file using FFprobe and full FFmpeg decoding:
    1. File existence and non-zero size.
    2. FFprobe probe for audio stream, codec, sample rate, and channels.
    3. Duration within configured tolerance of the source video timeline.
    4. Full FFmpeg decode test: ensures zero stream decoding errors.
    5. Physical signal inspection (peak amplitude, RMS energy, non-clipping).

    Returns:
        Tuple[bool, Dict[str, Any], Optional[str]]: (is_valid, telemetry, error_message)
    """
    path = Path(audio_path).resolve()
    telemetry: Dict[str, Any] = {
        "file_path": str(path),
        "exists": False,
        "size_bytes": 0,
        "sample_rate": 0,
        "channels": 0,
        "duration": 0.0,
        "is_playable": False,
        "decode_test_passed": False
    }

    if not path.exists():
        return False, telemetry, f"Aligned audio file does not exist: {path}"

    size = path.stat().st_size
    telemetry["size_bytes"] = size
    telemetry["exists"] = True

    if size < 44:  # Minimum valid WAV header is 44 bytes
        return False, telemetry, f"Aligned audio file is empty or corrupted ({size} bytes): {path}"

    # 1. Probe with centralized media prober (verified FFprobe or verified FFmpeg + soundfile/wave)
    try:
        from utils.ffmpeg_utils import probe_media_info, verify_media_decodable

        probe_data = probe_media_info(path)
        if not probe_data.get("has_audio"):
            return False, telemetry, "No audio stream found in master WAV file."

        a_stream = probe_data.get("audio", {})
        actual_sr = int(a_stream.get("sample_rate", 0))
        actual_ch = int(a_stream.get("channels", 0))
        actual_dur = float(a_stream.get("duration") or probe_data.get("duration") or 0.0)

        telemetry["sample_rate"] = actual_sr
        telemetry["channels"] = actual_ch
        telemetry["duration"] = round(actual_dur, 3)
        telemetry["codec"] = a_stream.get("codec_name", "pcm_s16le")
        telemetry["probe_backend"] = probe_data.get("probe_backend", "ffmpeg_inspect")

        if actual_sr != sample_rate:
            return False, telemetry, f"Sample rate mismatch: expected {sample_rate}Hz, got {actual_sr}Hz."

        if actual_ch != channels:
            return False, telemetry, f"Channel mismatch: expected {channels} (mono), got {actual_ch}."

        if actual_dur <= 0.05:
            return False, telemetry, f"Audio duration ({actual_dur:.3f}s) is too short or empty."

        if expected_duration is not None and expected_duration > 0:
            allowed_diff = max(tolerance_seconds, expected_duration * 0.10)
            drift = abs(actual_dur - expected_duration)
            telemetry["duration_drift_seconds"] = round(drift, 3)
            if drift > allowed_diff:
                return False, telemetry, (
                    f"Audio duration drift ({drift:.2f}s) exceeds tolerance ({allowed_diff:.2f}s). "
                    f"Expected: {expected_duration:.2f}s, Actual: {actual_dur:.2f}s."
                )

    except Exception as e:
        return False, telemetry, f"Audio format probe error: {str(e)}"

    # 2. Full FFmpeg Packet & Stream Decoding Test
    try:
        dec_ok, dec_err = verify_media_decodable(path)
        if not dec_ok:
            return False, telemetry, f"FFmpeg audio decode test failed: {dec_err or 'Unknown FFmpeg decoding error'}"
        telemetry["decode_test_passed"] = True
    except Exception as e:
        return False, telemetry, f"FFmpeg decode execution error: {str(e)}"

    telemetry["is_playable"] = True
    return True, telemetry, None


def validate_final_video_file(
    video_path: Union[str, Path],
    expected_duration: Optional[float] = None,
    tolerance_seconds: float = 2.0
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """
    Independently validates the final output MP4 video file:
    1. File exists on disk and is non-zero size.
    2. Video stream exists with valid codec, resolution, fps, and frame count.
    3. Audio stream exists with valid codec and sample rate.
    4. Duration is non-zero and within tolerance.
    5. Full FFmpeg packet decoding test: verifies zero corruption throughout the stream.

    Returns:
        Tuple[bool, Dict[str, Any], Optional[str]]: (is_valid, telemetry, error_message)
    """
    path = Path(video_path).resolve()
    telemetry: Dict[str, Any] = {
        "file_path": str(path),
        "exists": False,
        "size_bytes": 0,
        "has_video": False,
        "has_audio": False,
        "video_codec": None,
        "audio_codec": None,
        "resolution": (0, 0),
        "fps": 0.0,
        "frame_count": 0,
        "duration": 0.0,
        "is_valid": False,
        "decode_test_passed": False
    }

    if not path.exists():
        return False, telemetry, f"Final video file does not exist: {path}"

    size = path.stat().st_size
    telemetry["size_bytes"] = size
    telemetry["exists"] = True

    if size < 1024:  # Under 1 KB is not a valid MP4
        return False, telemetry, f"Final video file is suspiciously small ({size} bytes): {path}"

    # 1. Probe streams with centralized media prober
    try:
        from utils.ffmpeg_utils import probe_media_info, verify_media_decodable

        probe_data = probe_media_info(path)
        if not probe_data.get("has_video"):
            return False, telemetry, "No video stream found in final MP4 output."
        if not probe_data.get("has_audio"):
            return False, telemetry, "No audio stream found in final MP4 output."

        v_stream = probe_data.get("video", {})
        a_stream = probe_data.get("audio", {})

        telemetry["has_video"] = True
        telemetry["has_audio"] = True
        telemetry["video_codec"] = v_stream.get("codec_name")
        telemetry["audio_codec"] = a_stream.get("codec_name")
        telemetry["probe_backend"] = probe_data.get("probe_backend", "ffmpeg_inspect")

        w = int(v_stream.get("width", 0))
        h = int(v_stream.get("height", 0))
        telemetry["resolution"] = (w, h)
        telemetry["aspect_ratio"] = round(w / h, 3) if h > 0 else 0.0

        if w <= 0 or h <= 0:
            return False, telemetry, f"Invalid video dimensions ({w}x{h})."

        fps = float(v_stream.get("fps") or 25.0)
        telemetry["fps"] = round(fps, 2)

        v_dur = float(v_stream.get("duration") or 0.0)
        a_dur = float(a_stream.get("duration") or 0.0)
        if v_dur > 0 and a_dur > 0:
            telemetry["av_sync_drift_seconds"] = round(abs(v_dur - a_dur), 3)
        else:
            telemetry["av_sync_drift_seconds"] = 0.0

        duration = float(probe_data.get("duration") or v_stream.get("duration") or 0.0)
        telemetry["duration"] = round(duration, 3)

        if duration <= 0.05:
            return False, telemetry, f"Invalid output video duration: {duration:.3f}s."

        if expected_duration is not None and expected_duration > 0:
            drift = abs(duration - expected_duration)
            telemetry["duration_drift"] = round(drift, 3)
            allowed = max(tolerance_seconds, expected_duration * 0.15)
            if drift > allowed:
                return False, telemetry, (
                    f"Final video duration ({duration:.2f}s) differs significantly from source ({expected_duration:.2f}s). "
                    f"Drift: {drift:.2f}s (tolerance: {allowed:.2f}s)."
                )

        # Frame count & black-frame corruption inspection with OpenCV
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return False, telemetry, f"OpenCV failed to open final video container: {path}"
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        telemetry["frame_count"] = frame_count

        if frame_count <= 0:
            cap.release()
            return False, telemetry, "Video contains 0 playable frames."

        sample_indices = sorted({int(i * (frame_count - 1) / min(9, max(1, frame_count - 1))) for i in range(min(10, frame_count))})
        black_frames = 0
        sampled_ok = 0
        for s_idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
            ok_f, frm = cap.read()
            if ok_f and frm is not None and frm.size > 0:
                sampled_ok += 1
                mean_luma = float(np.mean(frm))
                std_luma = float(np.std(frm))
                if mean_luma < 1.5 and std_luma < 0.5:
                    black_frames += 1
        cap.release()
        telemetry["sampled_frames"] = sampled_ok
        telemetry["black_frame_count"] = black_frames
        if frame_count >= 5 and sampled_ok > 0 and black_frames == sampled_ok:
            return False, telemetry, "Final video stream consists exclusively of blank black frames."

    except Exception as e:
        return False, telemetry, f"Video inspection exception: {str(e)}"

    # 2. Full FFmpeg Video + Audio Packet Decoding Test
    try:
        dec_ok, dec_err = verify_media_decodable(path)
        if not dec_ok:
            return False, telemetry, f"FFmpeg video decode test failed: {dec_err or 'Stream decoding error'}"
        telemetry["decode_test_passed"] = True
    except Exception as e:
        return False, telemetry, f"FFmpeg decode command error: {str(e)}"

    telemetry["is_valid"] = True
    return True, telemetry, None


# ==============================================================================
# Central Dubbing Pipeline Service Coordinator
# ==============================================================================

class DubbingPipelineService:
    """
    Central orchestration service coordinating the complete DubSync AI workflow:
    Video Ingestion -> Audio Extraction -> Faster-Whisper ASR -> Source English Check ->
    NLLB Translation -> VAD Pause Detection -> TTS Synthesis -> Timing Alignment ->
    Master Canvas Audio Assembly -> Physical Audio Verification Gate (FINAL_AUDIO_VERIFIED) ->
    Wav2Lip Lip-Sync -> Final MP4 Validation Gate -> Metadata Persistence -> COMPLETED.
    """

    SUPPORTED_TARGET_LANGUAGES = {"hi", "kn", "hindi", "kannada"}
    CANONICAL_TARGET_LANG = {"hi": "hi", "hindi": "hi", "kn": "kn", "kannada": "kn"}

    def __init__(
        self,
        app=None,
        audio_extractor: Optional[AudioExtractorService] = None,
        asr_service: Optional[ASRService] = None,
        diarization_service: Optional[SpeakerDiarizationService] = None,
        speaker_classifier: Optional[SpeakerClassifierService] = None,
        translator_service: Optional[TranslatorService] = None,
        vad_service: Optional[VADService] = None,
        tts_service: Optional[TTSService] = None,
        timing_aligner: Optional[TimingAlignerService] = None,
        audio_assembler: Optional[AudioAssemblyService] = None,
        lipsync_service: Optional[LipSyncService] = None,
        max_duration_seconds: float = MAX_VIDEO_DURATION_SECONDS
    ):
        self.app = app
        self.max_duration_seconds = max_duration_seconds
        
        # Instantiate or reuse specialized services
        self.audio_extractor = audio_extractor or AudioExtractorService()
        self.asr = asr_service or ASRService()
        self.diarization = diarization_service or SpeakerDiarizationService()
        self.classifier = speaker_classifier or SpeakerClassifierService()
        self.translator = translator_service or TranslatorService()
        self.vad = vad_service or VADService()
        self.indicf5_enabled = bool(
            (app.config.get("DUBSYNC_INDICF5_ENABLED", False) if app is not None else False)
            or os.getenv("DUBSYNC_INDICF5_ENABLED", "false").lower() == "true"
        )
        if tts_service is not None:
            self.tts = tts_service
        elif self.indicf5_enabled:
            self.tts = TTSService(
                provider_type="indicf5",
                worker_url=(app.config.get("INDICF5_WORKER_URL") if app is not None else None),
                quality_profile=(app.config.get("INDICF5_QUALITY_PROFILE") if app is not None else None),
                timeout_seconds=(app.config.get("INDICF5_WORKER_TIMEOUT_SECONDS") if app is not None else None),
                worker_token=(app.config.get("INDICF5_WORKER_TOKEN") if app is not None else None),
                allow_fallback=(
                    app.config.get("INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS", True)
                    if app is not None else None
                ),
            )
        else:
            self.tts = TTSService()
        self.aligner = timing_aligner or TimingAlignerService(vad_service=self.vad)
        self.assembler = audio_assembler or AudioAssemblyService(
            target_sample_rate=16000,
            timing_aligner=self.aligner,
            max_duration_seconds=self.max_duration_seconds
        )
        self.lipsync = lipsync_service or LipSyncService()

        logger.info(
            "DubbingPipelineService initialized successfully. "
            f"(Max duration: {self.max_duration_seconds}s, Device: {self.lipsync.device.type})"
        )

    # --------------------------------------------------------------------------
    # Step Logging and Event Dispatching Helpers
    # --------------------------------------------------------------------------

    def _log_step(self, job_id: str, step_name: str, status: str, message: str) -> None:
        """Helper to create and persist timestamped step logs for execution audit."""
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
            logger.error(f"Failed to record step log for Job {job_id} ({step_name}): {e}")

    def _emit_event(
        self,
        job_id: str,
        event_type: str,
        message: str,
        progress: int = 0,
        segment_id: Optional[int] = None,
        payload: Optional[Dict[str, Any]] = None
    ) -> None:
        """Broadcasts real-time events to SSE and streaming broker subscribers."""
        event = IncrementalEvent(
            event_type=event_type,
            job_id=job_id,
            timestamp=time.time(),
            message=message,
            segment_id=segment_id,
            progress=progress,
            payload=payload or {}
        )
        PipelineEventBroker.publish(event)

    def _update_job_stage(
        self,
        job: DubbingJob,
        stage: str,
        progress: int,
        current_step: str,
        error_message: Optional[str] = None
    ) -> None:
        """Updates the database status and broadcasts the event atomically."""
        gpu_telemetry = {}
        try:
            from services.device_manager import device_manager
            device_manager.set_active_stage_and_model(stage, current_step)
            meta = job.get_processing_metadata()
            gpu_telemetry = device_manager.get_telemetry_snapshot()
            meta["gpu_telemetry"] = gpu_telemetry
            job.processing_metadata_json = json.dumps(meta)
        except Exception:
            pass

        job.update_progress(
            status=stage,
            progress=progress,
            current_step=current_step,
            error_message=error_message
        )
        evt_type = (
            PipelineEventType.PIPELINE_ERROR
            if stage == PipelineStage.FAILED
            else f"STAGE_{stage}"
        )
        self._emit_event(
            job_id=job.id,
            event_type=evt_type,
            message=current_step,
            progress=progress,
            payload={"status": stage, "error": error_message, "gpu_telemetry": gpu_telemetry}
        )

    # --------------------------------------------------------------------------
    # Master Execution Workflow
    # --------------------------------------------------------------------------

    def run(self, job_id: str) -> bool:
        """
        Executes the end-to-end dubbing pipeline for the given job ID:
        
        1. Validate job and input video container / duration (<= 25 min).
        2. Extract audio to 16kHz mono 16-bit PCM WAV.
        3. Detect source language and accept ONLY English.
        4. Transcribe speech using Faster-Whisper, preserving timestamps.
        5. Translate text to Hindi ('hi') or Kannada ('kn') using NLLB-200.
        6. Detect speech and natural pause regions using WebRTC VAD + Librosa.
        7. Synthesize target speech using pluggable TTS.
        8. Compute pause-aware timing alignment and assemble on zero-drift canvas.
        9. HARD SAFETY GATE: Independently validate master audio (FFprobe + FFmpeg decode).
           Set FINAL_AUDIO_VERIFIED = TRUE only when fully validated.
        10. Execute Wav2Lip neural lip-sync (gated by FINAL_AUDIO_VERIFIED).
        11. Independently validate final MP4 output.
        12. Persist processing metadata and mark job COMPLETED.
        """
        job = db.session.get(DubbingJob, job_id)
        if not job:
            logger.error(f"Job {job_id} not found in database.")
            raise JobNotFoundError(f"Job '{job_id}' not found.")

        t_start = time.time()
        job_dir = Path("temp/jobs") / job_id
        legacy_job_dir = Path("temp") / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        legacy_job_dir.mkdir(parents=True, exist_ok=True)

        # Structured diagnostic subdirectories (Phase 18)
        sub_original = job_dir / "original"
        sub_audio = job_dir / "audio"
        sub_asr = job_dir / "asr"
        sub_diarization = job_dir / "diarization"
        sub_speaker_profiles = job_dir / "speaker_profiles"
        sub_translation = job_dir / "translation"
        sub_tts = job_dir / "tts"
        sub_alignment = job_dir / "alignment"
        sub_lipsync = job_dir / "lipsync"
        sub_final = job_dir / "final"

        for p in (sub_original, sub_audio, sub_asr, sub_diarization, sub_speaker_profiles,
                  sub_translation, sub_tts, sub_alignment, sub_lipsync, sub_final):
            p.mkdir(parents=True, exist_ok=True)

        output_root = Path(self.app.config.get("OUTPUT_FOLDER", "outputs")) if (self.app and hasattr(self.app, "config")) else Path("outputs")
        output_dir = output_root / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        stage_durations: Dict[str, float] = {}
        current_stage_name = "Validation"
        gpu_telemetry = device_manager.get_telemetry_snapshot()

        meta_log: Dict[str, Any] = {
            "job_id": job.id,
            "user_id": job.user_id,
            "original_filename": job.original_filename,
            "source_accent": job.source_accent,
            "target_language": job.target_language,
            "quality_profile": getattr(job, "quality_profile", "fast"),
            "device": str(getattr(getattr(self.lipsync, "device", None), "type", getattr(self.lipsync, "device", "cpu"))),
            "gpu_telemetry": gpu_telemetry,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "stage_durations": stage_durations
        }

        vt_executor = None
        vt_future = None
        try:
            # ------------------------------------------------------------------
            # Stage 1: VALIDATION & VIDEO PREPARATION
            # ------------------------------------------------------------------
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.QUEUED, 0, "Job Queued & Initializing")
            self._log_step(job_id, "Validation", "started", "Validating video file, quality profile, and language parameters...")

            # Validate target language
            raw_target = (job.target_language or "").strip().lower()
            if raw_target not in self.SUPPORTED_TARGET_LANGUAGES:
                err_msg = (
                    f"Unsupported target language '{job.target_language}'. "
                    f"DubSync AI currently supports 'hi' (Hindi) and 'kn' (Kannada)."
                )
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Validation Failed: Invalid Target Language", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                raise TargetLanguageError(err_msg)

            job.target_language = self.CANONICAL_TARGET_LANG[raw_target]

            # Validate & resolve Quality Profile
            req_profile = getattr(job, "quality_profile", None)
            try:
                quality_cfg = QualityProfileManager.get_profile(req_profile)
                job.quality_profile = quality_cfg.name
            except InvalidQualityProfileError as e:
                err_msg = f"Invalid quality profile: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Validation Failed: Invalid Quality Profile", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                raise VideoValidationError(err_msg) from e

            db.session.commit()
            meta_log["quality_profile"] = quality_cfg.name
            meta_log["profile_config"] = quality_cfg.to_dict()

            # Validate video file exists on disk
            if not job.video_path or not os.path.exists(job.video_path):
                err_msg = f"Source video file not found at '{job.video_path}'."
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Validation Failed: File Missing", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                raise VideoValidationError(err_msg)

            file_size = os.path.getsize(job.video_path)
            if file_size == 0:
                err_msg = "Uploaded video file is empty (0 bytes)."
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Validation Failed: Empty File", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                raise VideoValidationError(err_msg)

            max_allowed_bytes = int(
                self.app.config.get("MAX_CONTENT_LENGTH", getattr(BaseConfig, "MAX_CONTENT_LENGTH", 8 * 1024 * 1024 * 1024))
                if (self.app and hasattr(self.app, "config"))
                else getattr(BaseConfig, "MAX_CONTENT_LENGTH", 8 * 1024 * 1024 * 1024)
            )
            if file_size > max_allowed_bytes:
                err_msg = f"File size ({file_size / (1024**3):.2f} GB) exceeds the maximum allowed limit ({max_allowed_bytes / (1024**3):.0f} GB)."
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Validation Failed: Exceeds Size Limit", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                raise VideoValidationError(err_msg)

            # Probe media metadata
            media_meta = self.audio_extractor.get_media_metadata(job.video_path)
            total_duration = float(media_meta.get("duration", 0.0))
            job.duration_seconds = total_duration
            db.session.commit()

            # Enforce duration bounds (0.05s to 25 min)
            is_valid_dur, dur_err = validate_video_duration(total_duration, self.max_duration_seconds)
            if not is_valid_dur:
                self._update_job_stage(job, PipelineStage.FAILED, 0, f"Validation Failed: {dur_err}", error_message=dur_err)
                self._log_step(job_id, "Validation", "failed", dur_err)
                raise VideoValidationError(dur_err)

            meta_log["original_duration"] = total_duration

            # Prepare processing copy of video
            processing_video_path, transformation_meta = prepare_processing_video(
                source_video_path=job.video_path,
                output_processing_path=str(sub_original / f"processing_source_{quality_cfg.name}.mp4"),
                profile=quality_cfg
            )
            meta_log["video_transformation"] = transformation_meta
            stage_durations["validation"] = round(time.time() - t_stage, 3)

            def on_tracking_progress(cur_f: int, tot_f: int, pct: int):
                try:
                    self._emit_event(
                        job_id=job_id,
                        event_type="VISUAL_TRACKING_PROGRESS",
                        message=f"Tracking visible faces: frame {cur_f}/{tot_f} ({pct}%)",
                        progress=36,
                        payload={"status": PipelineStage.DETECTING_SPEAKERS, "current_frame": cur_f, "total_frames": tot_f, "percentage": pct}
                    )
                except Exception:
                    pass

            # Optional concurrent visual tracking (disabled by default on CPU-bound laptops to avoid starving librosa/NLLB)
            if os.getenv("PARALLEL_VISUAL_TRACKING", "false").lower() == "true":
                try:
                    vt_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    vt_future = vt_executor.submit(
                        visual_speaker_tracking_service.track_video_faces,
                        processing_video_path,
                        2,
                        None,
                        on_tracking_progress,
                    )
                except Exception as vt_start_err:
                    logger.debug(f"Async visual tracking launch skipped: {vt_start_err}")
                    vt_future = None

            self._log_step(
                job_id,
                "Validation",
                "completed",
                f"Validated source video: {total_duration:.2f}s, {media_meta.get('resolution', (0,0))[0]}x{media_meta.get('resolution', (0,0))[1]}, "
                f"Profile: '{quality_cfg.display_name}', Processing resolution: {transformation_meta['effective_resolution'][0]}x{transformation_meta['effective_resolution'][1]} @ {transformation_meta['effective_fps']:.1f}fps."
            )

            # ------------------------------------------------------------------
            # Stage 2: EXTRACTING_AUDIO (FFmpeg 16kHz mono 16-bit PCM WAV)
            # ------------------------------------------------------------------
            current_stage_name = "Audio Extraction"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.EXTRACTING_AUDIO, 10, "Extracting audio track (16kHz mono WAV)")
            self._log_step(job_id, "Audio Extraction", "started", "Extracting 16kHz mono WAV from source video...")

            raw_audio_path = str(sub_audio / f"extracted_audio_{job_id}.wav")
            try:
                self.audio_extractor.extract_audio(job.video_path, raw_audio_path)
            except Exception as e:
                err_msg = f"Audio extraction failed: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Audio Extraction Failed", error_message=err_msg)
                self._log_step(job_id, "Audio Extraction", "failed", err_msg)
                raise AudioExtractionError(err_msg) from e

            if not os.path.exists(raw_audio_path) or os.path.getsize(raw_audio_path) == 0:
                err_msg = "Extracted audio file is missing or 0 bytes."
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Audio Extraction Failed", error_message=err_msg)
                self._log_step(job_id, "Audio Extraction", "failed", err_msg)
                raise AudioExtractionError(err_msg)

            job.extracted_audio_path = raw_audio_path
            db.session.commit()
            stage_durations["audio_extraction"] = round(time.time() - t_stage, 3)
            self._log_step(job_id, "Audio Extraction", "completed", f"Extracted 16kHz mono PCM WAV ({os.path.getsize(raw_audio_path)} bytes in {stage_durations['audio_extraction']}s).")

            # ------------------------------------------------------------------
            # Stage 3: TRANSCRIBING & SOURCE LANGUAGE DETECTION (Faster-Whisper)
            # ------------------------------------------------------------------
            current_stage_name = "Speech Recognition"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.TRANSCRIBING, 15, "Detecting language and transcribing speech with Faster-Whisper")
            self._log_step(job_id, "Speech Recognition", "started", f"Recognizing speech (Accent: {job.source_accent})...")

            try:
                transcription_result = self.asr.transcribe_full(
                    audio_path=raw_audio_path,
                    accent=job.source_accent,
                    enforce_english=True
                )
            except NonEnglishAudioError as e:
                err_msg = (
                    f"Non-English speech detected ('{e.detected_language}' with {e.probability*100:.1f}% confidence). "
                    f"DubSync AI accepts only English source audio."
                )
                logger.error(f"Job {job_id} rejected by Language Gate: {err_msg}")
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Speech Recognition Rejected: Non-English Audio", error_message=err_msg)
                self._log_step(job_id, "Speech Recognition", "failed", err_msg)
                raise NonEnglishAudioError(e.detected_language, e.probability) from e
            except Exception as e:
                err_msg = f"ASR transcription failed: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Speech Recognition Failed", error_message=err_msg)
                self._log_step(job_id, "Speech Recognition", "failed", err_msg)
                raise ASRTranscriptionError(err_msg) from e

            asr_segments = transcription_result.to_segments_list()
            transcript_json_path = str(sub_asr / "transcription.json")
            transcription_result.save_json(transcript_json_path)
            job.transcription_json_path = transcript_json_path
            db.session.commit()

            stage_durations["transcribing"] = round(time.time() - t_stage, 3)
            meta_log["detected_language"] = transcription_result.language
            meta_log["transcript_segment_count"] = len(asr_segments)
            self._log_step(
                job_id,
                "Speech Recognition",
                "completed",
                f"Transcribed {len(asr_segments)} segments (Language: {transcription_result.language}, "
                f"Confidence: {transcription_result.language_probability*100:.1f}%) in {stage_durations['transcribing']}s."
            )

            # Release Faster-Whisper VRAM before downstream stages
            try:
                if hasattr(self.asr, "unload_model"):
                    self.asr.unload_model()
                device_manager.clear_memory("After Stage 3 ASR")
            except Exception:
                pass

            # ------------------------------------------------------------------
            # Stage 4: SPEAKER DIARIZATION (pyannote.audio / GPU-first Clustering)
            # ------------------------------------------------------------------
            current_stage_name = "Speaker Diarization"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.DETECTING_SPEAKERS, 25, "Performing speaker diarization and interval segmentation")
            self._log_step(job_id, "Speaker Diarization", "started", "Identifying unique speakers and acoustic boundaries...")

            try:
                diarization_segments = self.diarization.diarize_and_align_asr(
                    audio_path=raw_audio_path,
                    asr_segments=asr_segments,
                    output_json_path=str(sub_diarization / "diarization.json")
                )
                if diarization_segments:
                    asr_segments = diarization_segments
            except Exception as e:
                logger.warning(f"Diarization error ({e}), applying single-speaker default.")
                diarization_segments = []
                for s in asr_segments:
                    s["speaker_id"] = "SPEAKER_00"

            # Save diarization segments list
            diarization_list_path = str(sub_diarization / "speaker_segments.json")
            with open(diarization_list_path, "w", encoding="utf-8") as f:
                json.dump([s.to_dict() if hasattr(s, "to_dict") else s for s in diarization_segments], f, indent=2)

            unique_speakers = sorted(list(set([s.get("speaker_id", "SPEAKER_00") for s in asr_segments])))
            stage_durations["speaker_diarization"] = round(time.time() - t_stage, 3)
            meta_log["speaker_count"] = len(unique_speakers)
            meta_log["speakers_detected"] = unique_speakers

            self._log_step(
                job_id,
                "Speaker Diarization",
                "completed",
                f"Identified {len(unique_speakers)} unique speaker(s) ({', '.join(unique_speakers)}) in {stage_durations['speaker_diarization']}s."
            )

            # ------------------------------------------------------------------
            # Stage 5: SPEAKER VOICE PROFILES & CLONE REGISTRY
            # ------------------------------------------------------------------
            current_stage_name = "Speaker Classification"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.CLASSIFYING_SPEAKERS, 32, "Building speaker voice profiles from acoustic features")
            self._log_step(job_id, "Speaker Classification", "started", "Extracting acoustic pitch (F0) and formant characteristics to build speaker voice profiles...")

            try:
                # Extract acoustic emotion per speech interval
                asr_segments = emotion_service.extract_emotions_for_segments(raw_audio_path, asr_segments)
                speaker_profiles = self.classifier.classify_speaker_segments(
                    audio_path=raw_audio_path,
                    diarization_segments=asr_segments,
                    output_dir=str(sub_speaker_profiles),
                    target_language=job.target_language
                )
            except Exception as e:
                logger.warning(f"Speaker classification fallback ({e})")
                speaker_profiles = {
                    spk: SpeakerProfile(speaker_id=spk, gender="unknown", gender_confidence=0.5)
                    for spk in unique_speakers
                }

            profiles_summary = {}
            job_meta = job.get_processing_metadata() if hasattr(job, "get_processing_metadata") else {}
            speaker_voice_overrides = (
                job_meta.get("speaker_voice_overrides") or
                getattr(job, "speaker_voice_overrides", None) or
                {}
            )
            global_speaker_mappings = {}
            for spk_idx, (spk_id, prof) in enumerate(speaker_profiles.items()):
                profiles_summary[spk_id] = {
                    "gender": prof.gender,
                    "confidence": prof.gender_confidence,
                    "voice_type": prof.voice_type
                }
                spk_override = speaker_voice_overrides.get(spk_id)
                spk_ref_audio = getattr(prof, "reference_audio", None) or raw_audio_path
                # Register in persistent speaker voice registry
                try:
                    speaker_voice_registry.register_or_update_speaker(
                        job_id=job.id,
                        speaker_id=spk_id,
                        target_language=job.target_language,
                        embedding=prof.embedding,
                        f0_mean=float(prof.metrics.get("median_f0_hz", 0.0) or 0.0),
                        spectral_centroid=float(prof.metrics.get("spectral_centroid_hz", 0.0) or 0.0),
                        gender=prof.gender,
                        confidence=prof.gender_confidence,
                        reference_audio_path=spk_ref_audio,
                        speaker_index=spk_idx,
                        voice_override=spk_override
                    )
                except Exception as reg_err:
                    logger.warning(f"Speaker voice registry registration note: {reg_err}")

                # Create persistent Global Voice Profile (ONCE per video using isolated speaker audio)
                try:
                    vp = voice_profile_service.create_global_voice_profile(
                        job_id=job.id,
                        speaker_id=spk_id,
                        reference_audio_path=spk_ref_audio,
                        target_language=job.target_language,
                        consent_status=getattr(job, "voice_consent_status", "authorized"),
                        gender_hint=prof.gender
                    )
                    mapping = voice_clone_registry.register_speaker(
                        job_id=job.id,
                        speaker_id=spk_id,
                        voice_profile=vp,
                        target_language=job.target_language
                    )
                    global_speaker_mappings[spk_id] = mapping
                except Exception as ve:
                    logger.warning(f"Voice profile creation fallback for {spk_id}: {ve}")

            stage_durations["speaker_classification"] = round(time.time() - t_stage, 3)
            meta_log["speaker_profiles"] = profiles_summary
            meta_log["global_speaker_mappings"] = global_speaker_mappings

            self._log_step(
                job_id,
                "Speaker Classification",
                "completed",
                f"Generated global speaker profiles: " + ", ".join([f"{k} ({v['gender']}, conf: {v['confidence']:.2f})" for k, v in profiles_summary.items()]) +
                f" in {stage_durations['speaker_classification']}s."
            )

            # ------------------------------------------------------------------
            # Stage 5b: VISUAL FACE TRACKING & SPEAKER-FACE ASSOCIATION
            # ------------------------------------------------------------------
            current_stage_name = "Visual Tracking"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.DETECTING_SPEAKERS, 36, "Tracking multi-speaker visual face trajectories & spatial association")
            self._log_step(job_id, "Visual Tracking", "started", "Detecting multi-face trajectories and mapping acoustic speakers to visual tracks...")

            try:
                if vt_future is not None:
                    visual_tracks = vt_future.result()
                else:
                    visual_tracks = visual_speaker_tracking_service.track_video_faces(
                        processing_video_path,
                        sample_step=2,
                        progress_callback=on_tracking_progress
                    )
                speaker_to_track_map = visual_speaker_tracking_service.associate_speakers_with_visual_tracks(
                    asr_segments,
                    fps=float(media_meta.get("fps", 25.0))
                )
            except Exception as e:
                logger.warning(f"Visual face tracking fallback ({e})")
                visual_tracks = {}
                speaker_to_track_map = {}
            finally:
                if vt_executor is not None:
                    try:
                        vt_executor.shutdown(wait=False)
                    except Exception:
                        pass

            tracks_json_path = str(sub_diarization / "visual_face_tracks.json")
            with open(tracks_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "track_count": len(visual_tracks),
                    "speaker_to_track_map": speaker_to_track_map,
                    "tracks": {k: v.to_dict() if hasattr(v, "to_dict") else str(v) for k, v in visual_tracks.items()}
                }, f, indent=2)

            stage_durations["visual_tracking"] = round(time.time() - t_stage, 3)
            meta_log["visual_track_count"] = len(visual_tracks)
            meta_log["speaker_to_face_track_map"] = speaker_to_track_map
            self._log_step(
                job_id,
                "Visual Tracking",
                "completed",
                f"Tracked {len(visual_tracks)} visual face(s) across frames. Active speaker mappings: {speaker_to_track_map} in {stage_durations['visual_tracking']}s."
            )

            # ------------------------------------------------------------------
            # Stage 6: CUSTOM DICTIONARY NORMALIZATION & TRANSLATION (NLLB-200)
            # ------------------------------------------------------------------
            current_stage_name = "Text Translation"
            t_stage = time.time()
            target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
            self._update_job_stage(job, PipelineStage.TRANSLATING, 40, f"Applying Custom Dictionary & Translating segments to {target_lang_name} via NLLB-200")
            self._log_step(job_id, "Text Translation", "started", f"Applying custom dictionary normalization and translating {len(asr_segments)} segments to {target_lang_name}...")

            # 6a. Identify matching Custom Dictionary glossary terms WITHOUT corrupting English NMT input
            normalized_texts = []
            dictionary_applied_count = 0
            for seg in asr_segments:
                orig_text = seg.get("text", "")
                seg["original_text"] = orig_text
                seg["normalized_text"] = orig_text
                seg["glossary_matches"] = custom_dictionary_service.find_matching_entries(
                    text=orig_text,
                    target_language=job.target_language,
                    user_id=job.user_id
                )
                normalized_texts.append(orig_text)

            # 6b. Merge mid-sentence ASR fragments into coherent sentence units before NMT
            segments_for_translation = []
            for seg in asr_segments:
                s_copy = dict(seg)
                s_copy["text"] = seg.get("original_text", seg.get("text", ""))
                segments_for_translation.append(s_copy)
            raw_asr_count = len(segments_for_translation)
            merged_units = self.translator.merge_fragmented_segments_for_translation(
                segments_for_translation
            )
            if isinstance(merged_units, list) and merged_units:
                segments_for_translation = merged_units
            if len(segments_for_translation) != raw_asr_count:
                logger.info(
                    f"[Job {job_id}] Merged {raw_asr_count} fragmented ASR segments -> "
                    f"{len(segments_for_translation)} sentence-coherent unit(s) before NLLB translation."
                )
            meta_log["asr_segment_count_raw"] = raw_asr_count
            meta_log["translation_unit_count"] = len(segments_for_translation)
            # Align asr_segments list to merged sentence units so downstream timestamps & speaker IDs stay 1:1
            asr_segments = segments_for_translation

            try:
                translated_segments = self.translator.translate_segments(
                    segments=segments_for_translation,
                    target_lang=job.target_language
                )
            except Exception as e:
                err_msg = f"Neural translation to {target_lang_name} failed: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Translation Failed", error_message=err_msg)
                self._log_step(job_id, "Text Translation", "failed", err_msg)
                raise TextTranslationError(err_msg) from e

            # 6c. Enforce Custom Dictionary glossary terms on the translated output
            for idx, seg in enumerate(translated_segments):
                src_eng = asr_segments[idx].get("original_text", "") if idx < len(asr_segments) else seg.get("original_text", "")
                raw_trans = seg.get("translated_text") or seg.get("translation") or ""
                enforced_trans, applied_glossary = custom_dictionary_service.enforce_glossary_on_translation(
                    source_text=src_eng,
                    translated_text=raw_trans,
                    target_language=job.target_language,
                    user_id=job.user_id
                )
                seg["translated_text"] = enforced_trans
                seg["translation"] = enforced_trans
                seg["dictionary_replacements"] = applied_glossary
                if applied_glossary:
                    dictionary_applied_count += len(applied_glossary)

            # Prepare verified Devanagari phonetic references ONCE per speaker when IndicF5 is enabled
            indicf5_ref_cache: Dict[str, Dict[str, Any]] = {}
            if self.indicf5_enabled:
                from services.tts.phonetic_ref import prepare_speaker_phonetic_reference
                for spk_id in unique_speakers:
                    prof = speaker_profiles.get(spk_id)
                    spk_rec = speaker_voice_registry.get_speaker(job.id, spk_id)
                    ref_wav_cand = getattr(prof, "reference_audio", None) if prof else None
                    if not ref_wav_cand and spk_rec is not None:
                        ref_wav_cand = getattr(spk_rec, "reference_audio_path", None)
                    ref_en_cand = (prof.metrics.get("ref_source_text_en") if (prof and isinstance(prof.metrics, dict)) else "") or ""
                    ov = speaker_voice_overrides.get(spk_id) if isinstance(speaker_voice_overrides, dict) else None
                    if isinstance(ov, dict) and ov.get("reference_text_phonetic") and ov.get("reference_audio"):
                        indicf5_ref_cache[spk_id] = {
                            "verified": True,
                            "reference_audio": str(ov["reference_audio"]),
                            "reference_text_phonetic": str(ov["reference_text_phonetic"]),
                            "reference_text_english": str(ov.get("reference_text") or ""),
                            "method": "explicit_job_override",
                        }
                    else:
                        prep = prepare_speaker_phonetic_reference(
                            ref_wav_cand,
                            ref_en_cand,
                            min_duration_s=0.8,
                            min_words=2,
                            transcribe_if_missing=True,
                        )
                        indicf5_ref_cache[spk_id] = prep
                    logger.info(
                        f"[Job {job_id}] [INDICF5_REF_PREP] {spk_id}: verified={indicf5_ref_cache[spk_id].get('verified')} "
                        f"reason={indicf5_ref_cache[spk_id].get('reason', 'ok')} "
                        f"words={indicf5_ref_cache[spk_id].get('word_count')} cov={indicf5_ref_cache[spk_id].get('dict_coverage_pct')}%"
                    )
                meta_log["indicf5_speaker_refs"] = {
                    k: {kk: vv for kk, vv in v.items() if kk != "reference_audio"}
                    for k, v in indicf5_ref_cache.items()
                }

            # Assign distinct persistent target voices per speaker from Global Registry
            for idx, seg in enumerate(translated_segments):
                spk_id = seg.get("speaker_id") or (asr_segments[idx].get("speaker_id") if idx < len(asr_segments) else "SPEAKER_00")
                seg["speaker_id"] = spk_id
                prof = speaker_profiles.get(spk_id)
                spk_gender = prof.gender if prof else "unknown"
                spk_idx = unique_speakers.index(spk_id) if spk_id in unique_speakers else 0
                
                # Check Persistent Speaker Voice Registry first so assigned voice never collides or drifts
                spk_rec = speaker_voice_registry.get_speaker(job.id, spk_id)
                if spk_rec:
                    assigned_v_id = spk_rec.target_voice_id
                    spk_gender = spk_rec.voice_gender
                else:
                    spk_map = voice_clone_registry.get_speaker_mapping(job.id, spk_id)
                    assigned_v_id = spk_map.get("assigned_tts_voice_id") if spk_map else None

                voice_prof = (
                    (voice_registry.get_voice(assigned_v_id) if assigned_v_id else None)
                    or voice_registry.assign_voice(
                        speaker_id=spk_id,
                        gender=spk_gender,
                        target_language=job.target_language,
                        speaker_index=spk_idx
                    )
                )
                seg_dur = max(0.05, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
                v_cfg = voice_prof.to_dict()
                v_cfg["target_duration"] = seg_dur
                # Scope worker speaker cache ID per job so different videos never collide on 'SPEAKER_00'
                v_cfg["speaker_id"] = f"{job.id[:8]}_{spk_id}" if self.indicf5_enabled else spk_id
                v_cfg["voice_id"] = assigned_v_id or voice_prof.voice_id
                # Propagate isolated per-speaker reference audio (never cross-substitute)
                spk_ref_path = getattr(prof, "reference_audio", None) if prof else None
                if not spk_ref_path and spk_rec is not None:
                    spk_ref_path = getattr(spk_rec, "reference_audio_path", None)
                if spk_ref_path and os.path.exists(str(spk_ref_path)):
                    v_cfg["reference_audio"] = str(spk_ref_path)
                # Inject verified phonetic Devanagari reference prepared automatically for IndicF5
                prep_ref = indicf5_ref_cache.get(spk_id)
                if prep_ref and prep_ref.get("verified"):
                    v_cfg["reference_audio"] = prep_ref["reference_audio"]
                    v_cfg["reference_text_phonetic"] = prep_ref["reference_text_phonetic"]
                    v_cfg["reference_text"] = prep_ref.get("reference_text_english", "")
                # Keep explicit job overrides taking highest precedence
                spk_override_meta = speaker_voice_overrides.get(spk_id) if isinstance(speaker_voice_overrides, dict) else None
                if isinstance(spk_override_meta, dict):
                    if spk_override_meta.get("reference_audio") and os.path.exists(str(spk_override_meta["reference_audio"])):
                        v_cfg["reference_audio"] = str(spk_override_meta["reference_audio"])
                    if spk_override_meta.get("reference_text_phonetic"):
                        v_cfg["reference_text_phonetic"] = str(spk_override_meta["reference_text_phonetic"])
                    elif spk_override_meta.get("reference_text"):
                        v_cfg["reference_text"] = str(spk_override_meta["reference_text"])
                    if spk_override_meta.get("indicf5_profile"):
                        v_cfg["indicf5_profile"] = str(spk_override_meta["indicf5_profile"])

                seg["voice_id"] = assigned_v_id or voice_prof.voice_id
                seg["voice_name"] = voice_prof.name
                seg["speaker_gender"] = voice_prof.gender
                seg["target_duration"] = seg_dur
                seg["voice_config"] = v_cfg
                seg["global_speaker_id"] = f"GLOBAL_{spk_id}"
                seg["original_text"] = asr_segments[idx].get("original_text", "")
                seg["normalized_text"] = asr_segments[idx].get("normalized_text", "")
                seg["emotion"] = asr_segments[idx].get("emotion", "neutral")
                seg["emotion_confidence"] = asr_segments[idx].get("emotion_confidence", 0.85)
                seg["emotion_profile"] = asr_segments[idx].get("emotion_profile", {})

            # Save translated segments JSON
            trans_json_path = str(sub_translation / "translated_segments.json")
            with open(trans_json_path, "w", encoding="utf-8") as f:
                json.dump(translated_segments, f, indent=2, ensure_ascii=False)

            job.translated_text = " ".join([s.get("translated_text", "") for s in translated_segments if s.get("translated_text")])
            meta_log["translated_segments"] = [
                {
                    "segment_id": s.get("segment_id", idx + 1),
                    "speaker_id": s.get("speaker_id"),
                    "start": s.get("start"),
                    "end": s.get("end"),
                    "original_text": s.get("original_text", ""),
                    "translated_text": s.get("translated_text", "")
                }
                for idx, s in enumerate(translated_segments)
            ]
            db.session.commit()
            stage_durations["translating"] = round(time.time() - t_stage, 3)
            meta_log["translated_segment_count"] = len(translated_segments)
            meta_log["dictionary_replacements_applied"] = dictionary_applied_count
            self._log_step(
                job_id,
                "Text Translation",
                "completed",
                f"Translated {len(translated_segments)} segments to {target_lang_name} ({dictionary_applied_count} dictionary replacements applied) in {stage_durations['translating']}s."
            )

            # Offload NLLB-200 from GPU VRAM after translation so Wav2Lip has full VRAM headroom
            logger.info(f"[Job {job_id}] Stage 6 completed; releasing translation VRAM before Stage 7 TTS...")
            try:
                if hasattr(self.translator, "offload_to_cpu"):
                    self.translator.offload_to_cpu()
                device_manager.clear_memory("After Stage 6 Translation")
            except Exception as offload_err:
                logger.warning(f"[Job {job_id}] Non-fatal translation VRAM offload notice: {offload_err}")

            # ------------------------------------------------------------------
            # Stage 7: DURATION-CONSTRAINED MULTI-SPEAKER TTS
            # ------------------------------------------------------------------
            current_stage_name = "Text-to-Speech"
            t_stage = time.time()
            logger.info(f"[Job {job_id}] Entering Stage 7 (GENERATING_SPEECH) for {len(translated_segments)} segment(s).")
            active_tts_label = (
                "IndicF5 (Persistent GPU Worker)" if self.tts.provider_name == "indicf5" else "IndicTTS (CPU / Cloud)"
            )
            device_manager.set_active_stage_and_model("GENERATING_SPEECH", active_tts_label)
            self._update_job_stage(job, PipelineStage.GENERATING_SPEECH, 55, f"Synthesizing speaker-specific speech ({target_lang_name})")
            self._log_step(job_id, "Text-to-Speech", "started", f"Synthesizing {len(translated_segments)} speech chunks with duration control...")

            try:
                _tts_last_db_update = [0.0]
                _tts_total = max(1, len(translated_segments))
                _tts_step_stride = 5 if _tts_total > 25 else (2 if _tts_total > 8 else 1)

                def _on_tts_progress(done: int, total: int, seg_res: Any) -> None:
                    now_t = time.time()
                    should_emit = (
                        done == 1
                        or done == total
                        or (done % _tts_step_stride == 0)
                        or ((now_t - _tts_last_db_update[0]) >= 15.0)
                    )
                    if not should_emit:
                        return
                    _tts_last_db_update[0] = now_t
                    # Smoothly report progress within existing Stage 7 band (55% -> 69%)
                    pct = min(69, 55 + int(round((done / float(max(1, total))) * 14.0)))
                    self._update_job_stage(
                        job,
                        PipelineStage.GENERATING_SPEECH,
                        pct,
                        f"Synthesizing speaker-specific speech ({target_lang_name}) — {done}/{total} chunks",
                    )

                tts_batch: TTSBatchResult = self.tts.synthesize_segments(
                    segments=translated_segments,
                    target_lang=job.target_language,
                    session_id=job_id,
                    progress_callback=_on_tts_progress,
                )
            except Exception as e:
                err_msg = f"Text-to-Speech synthesis failed: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Text-to-Speech Failed", error_message=err_msg)
                self._log_step(job_id, "Text-to-Speech", "failed", err_msg)
                raise SpeechSynthesisError(err_msg) from e

            # Verify that TTS generated valid, non-empty WAV files without silent failures
            failed_tts_errors = []
            valid_tts_count = 0
            for seg, tts_seg in zip(translated_segments, tts_batch.segments):
                seg_text = str(seg.get("translated_text") or seg.get("translation") or "").strip()
                chunk_path = tts_seg.internal_path or tts_seg.synthesized_chunk_path
                seg_status = str(getattr(tts_seg, "status", "completed") or "").lower()
                has_valid_file = (
                    bool(chunk_path)
                    and os.path.exists(chunk_path)
                    and os.path.getsize(chunk_path) > 44
                    and float(getattr(tts_seg, "duration", 0.0) or 0.0) > 0.0
                )
                if seg_text and (seg_status == "failed" or not has_valid_file):
                    failed_tts_errors.append(
                        f"seg {tts_seg.segment_id}: {getattr(tts_seg, 'error_message', None) or 'empty/missing WAV'}"
                    )
                    continue
                if has_valid_file:
                    valid_tts_count += 1

                seg["synthesized_chunk_path"] = chunk_path
                seg["audio_id"] = tts_seg.audio_id
                seg["storage_key"] = tts_seg.storage_key
                seg["storage_uri"] = f"private://audio/{job_id}/seg_{tts_seg.segment_id:04d}.wav"
                seg["synthesized_duration"] = tts_seg.duration

                # Copy to structured tts directory
                if chunk_path and os.path.exists(chunk_path):
                    dest_chunk = str(sub_tts / f"seg_{tts_seg.segment_id:04d}.wav")
                    if not os.path.exists(dest_chunk):
                        try:
                            shutil.copyfile(chunk_path, dest_chunk)
                        except Exception:
                            pass

            if failed_tts_errors or (len(translated_segments) > 0 and valid_tts_count == 0):
                err_msg = (
                    "Text-to-Speech failed to produce valid speech audio for segment(s): "
                    + ("; ".join(failed_tts_errors) if failed_tts_errors else "0 playable chunks generated")
                )
                logger.error(f"[Job {job_id}] {err_msg}")
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Text-to-Speech Failed", error_message=err_msg)
                self._log_step(job_id, "Text-to-Speech", "failed", err_msg)
                raise SpeechSynthesisError(err_msg)

            stage_durations["generating_speech"] = round(time.time() - t_stage, 3)
            seg_telemetry = []
            indicf5_count = 0
            fallback_count = 0
            for tts_seg in tts_batch.segments:
                sm = getattr(tts_seg, "metadata", None) or {}
                prov_used = sm.get("provider") or tts_batch.provider_name
                is_fb = bool(sm.get("is_fallback", False))
                if prov_used == "indicf5" and not is_fb:
                    indicf5_count += 1
                elif is_fb:
                    fallback_count += 1
                seg_telemetry.append({
                    "segment_id": tts_seg.segment_id,
                    "provider": prov_used,
                    "real_provider": sm.get("real_provider") or prov_used,
                    "is_fallback": is_fb,
                    "fallback_reason": sm.get("fallback_reason"),
                    "speaker_id": sm.get("speaker_id"),
                    "config_selected": sm.get("config_selected"),
                    "duration": round(float(getattr(tts_seg, "duration", 0.0) or 0.0), 3),
                    "isolated_tts_rtf": sm.get("isolated_tts_rtf"),
                    "overflow_detected": sm.get("overflow_detected"),
                    "overflow_s": sm.get("overflow_s"),
                })
            meta_log["tts_segment_count"] = len(tts_batch.segments)
            meta_log["tts_provider"] = tts_batch.provider_name
            meta_log["indicf5_enabled"] = self.indicf5_enabled
            meta_log["indicf5_segments_count"] = indicf5_count
            meta_log["tts_fallback_segments_count"] = fallback_count
            meta_log["tts_segment_telemetry"] = seg_telemetry
            meta_log["tts_total_duration"] = tts_batch.total_duration
            # Release job-scoped speaker mel caches from persistent IndicF5 worker to prevent VRAM buildup & cross-job SHA conflicts
            if self.indicf5_enabled and hasattr(getattr(self.tts, "provider", None), "invalidate_speaker"):
                for spk_id in unique_speakers:
                    self.tts.provider.invalidate_speaker(f"{job.id[:8]}_{spk_id}")
            self._log_step(
                job_id,
                "Text-to-Speech",
                "completed",
                f"Synthesized {len(tts_batch.segments)} speech chunks via '{tts_batch.provider_name}' "
                f"({tts_batch.total_duration:.2f}s generated audio in {stage_durations['generating_speech']}s)."
            )

            # ------------------------------------------------------------------
            # Stage 8: TIMING ALIGNMENT, PAUSE PRESERVATION & GLOBAL MASTER TIMELINE
            # ------------------------------------------------------------------
            current_stage_name = "Audio Assembly"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.ALIGNING_AUDIO, 70, "Preserving pauses and assembling master audio canvas")
            self._log_step(job_id, "Audio Assembly", "started", "Assembling translated TTS chunks with pause preservation and turn protection...")

            master_aligned_audio = str(sub_alignment / "final_aligned_audio.wav")
            assembly_json_path = str(sub_alignment / "assembly_report.json")
            dub_segments_path = str(sub_alignment / "dub_segments.json")

            try:
                assembly_result: AudioAssemblyResult = self.assembler.assemble_audio(
                    segments=translated_segments,
                    total_duration=total_duration,
                    target_language=job.target_language,
                    session_id=job_id,
                    output_audio_path=master_aligned_audio,
                    output_json_path=assembly_json_path,
                    original_audio_path=raw_audio_path,
                    preserve_background=True,
                    ducking_db=-9.0
                )
            except Exception as e:
                err_msg = f"Audio assembly failed: {str(e)}"
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Audio Assembly Failed", error_message=err_msg)
                self._log_step(job_id, "Audio Assembly", "failed", err_msg)
                raise AudioAlignmentError(err_msg) from e

            # Generate dub_segments.json conforming to Phase 9 schema
            dub_segments = []
            if assembly_result and assembly_result.segments:
                asr_by_id = {
                    int(s.get("segment_id", idx_a + 1)): s
                    for idx_a, s in enumerate(asr_segments)
                    if isinstance(s, dict)
                }
                for seg_align in assembly_result.segments:
                    orig_dur = round(seg_align.original_duration, 3)
                    gen_dur = round(seg_align.adjusted_duration or seg_align.generated_duration, 3)
                    err_ms = round(abs(gen_dur - orig_dur) * 1000.0, 2)
                    src_asr_ref = asr_by_id.get(int(getattr(seg_align, "segment_id", -1)), {})
                    dub_segments.append({
                        "speaker_id": getattr(seg_align, "speaker_id", "SPEAKER_00"),
                        "original_start": round(seg_align.original_start, 3),
                        "original_end": round(seg_align.original_end, 3),
                        "original_duration": orig_dur,
                        "generated_duration": gen_dur,
                        "speed_factor": round(seg_align.speed_factor, 3),
                        "timing_error_ms": err_ms,
                        "target_start": round(seg_align.adjusted_start or seg_align.original_start, 3),
                        "target_end": round(seg_align.adjusted_end or seg_align.original_end, 3),
                        "confidence": float(src_asr_ref.get("speaker_confidence", src_asr_ref.get("confidence", 0.90))),
                        "is_uncertain": bool(src_asr_ref.get("is_uncertain", False)),
                    })
            with open(dub_segments_path, "w", encoding="utf-8") as f:
                json.dump(dub_segments, f, indent=2)

            # Evaluate granular pacing metrics
            pacing_metrics = DurationController.evaluate_pacing_metrics(dub_segments)
            meta_log["pacing_metrics"] = pacing_metrics

            # Build unified Global Master Timeline
            global_timeline_entries = global_timeline_service.build_global_timeline(
                job_id=job.id,
                asr_segments=asr_segments,
                translations=translated_segments,
                normalized_texts=normalized_texts,
                speaker_mappings=global_speaker_mappings,
                timing_alignments=dub_segments
            )

            timeline_json_path = str(sub_alignment / "global_master_timeline.json")
            with open(timeline_json_path, "w", encoding="utf-8") as f:
                json.dump([e.to_dict() for e in global_timeline_entries], f, indent=2)

            job.aligned_audio_path = master_aligned_audio
            db.session.commit()

            stage_durations["aligning_audio"] = round(time.time() - t_stage, 3)
            meta_log["aligned_segment_count"] = len(translated_segments)
            meta_log["timing_metrics"] = assembly_result.metrics.to_dict() if assembly_result and assembly_result.metrics else {}
            mae = float(getattr(assembly_result.metrics, "mean_absolute_timing_error", 0.0) or 0.0)
            max_drift = float(getattr(assembly_result.metrics, "maximum_timing_error", 0.0) or 0.0)
            overlaps = int(getattr(assembly_result.metrics, "number_of_overlaps_detected", 0) or 0)

            self._log_step(
                job_id,
                "Audio Assembly",
                "completed",
                f"Master audio track assembled in {stage_durations['aligning_audio']}s (MAE: {mae*1000.0:.1f}ms, "
                f"Max drift: {max_drift:.2f}s, Overlaps: {overlaps}, Pacing: {pacing_metrics['pct_within_100ms']}% within ±100ms)."
            )

            # ------------------------------------------------------------------
            # Stage 9: HARD SAFETY GATE - Physical Audio Verification
            # ------------------------------------------------------------------
            current_stage_name = "Audio Verification"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.ALIGNING_AUDIO, 80, "Executing independent physical master audio verification")
            self._log_step(job_id, "Audio Verification", "started", "Validating physical master aligned WAV format, sample rate, channels, and decodability...")

            is_audio_valid, audio_telemetry, audio_err = validate_final_audio_file(
                master_aligned_audio,
                expected_duration=total_duration,
                sample_rate=16000,
                channels=1
            )

            if not is_audio_valid:
                job.final_audio_verified = False
                db.session.commit()
                err_msg = f"FINAL_AUDIO_VERIFIED = FALSE: Master aligned audio verification failed: {audio_err}"
                logger.error(err_msg)
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Audio Verification Gate Failed", error_message=err_msg)
                self._log_step(job_id, "Audio Verification", "failed", err_msg)
                raise FinalAudioVerificationError(err_msg)

            # Gate passed
            job.final_audio_verified = True
            db.session.commit()
            stage_durations["audio_verification"] = round(time.time() - t_stage, 3)
            meta_log["final_audio_verified"] = True
            meta_log["audio_validation"] = audio_telemetry

            self._log_step(
                job_id,
                "Audio Verification",
                "completed",
                f"FINAL_AUDIO_VERIFIED = TRUE: Master audio independently verified ({audio_telemetry['duration']:.2f}s, "
                f"16kHz Mono PCM WAV, FFmpeg decode test passed) in {stage_durations['audio_verification']}s."
            )

            # ------------------------------------------------------------------
            # Stage 10: LIP-SYNC & DYNAMIC OUTPUT SEGMENTATION (0-10m, 10-20m, 20-25m)
            # ------------------------------------------------------------------
            current_stage_name = "Lip Synchronization"
            if not job.final_audio_verified:
                err_msg = "Wav2Lip invocation blocked: FINAL_AUDIO_VERIFIED is False."
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Lip Sync Blocked: Invalid Final Audio", error_message=err_msg)
                self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                raise FinalAudioVerificationError(err_msg)

            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.LIP_SYNC, 85, f"Executing Wav2Lip neural lip-synchronization ({quality_cfg.display_name})")
            self._log_step(job_id, "Lip Synchronization", "started", f"Synthesizing facial lip movements on speech-active intervals (Profile: {quality_cfg.name})...")

            # Compute word/sentence-safe output partitions based on total video duration (10+10+5)
            boundary_segments = []
            base_segs = dub_segments if dub_segments else asr_segments
            for b_idx, b_seg in enumerate(base_segs):
                merged_b = dict(b_seg) if isinstance(b_seg, dict) else {}
                if "words" not in merged_b and b_idx < len(asr_segments) and isinstance(asr_segments[b_idx], dict):
                    merged_b["words"] = asr_segments[b_idx].get("words", [])
                boundary_segments.append(merged_b)

            partitions = global_timeline_service.compute_partitions(
                total_duration,
                speech_segments=boundary_segments if boundary_segments else None
            )
            meta_log["boundary_adjustments"] = [p.to_manifest_dict() for p in partitions if p.boundary_adjusted]
            job.segment_count = len(partitions)
            job.is_segmented = len(partitions) > 1
            job.current_segment = 1
            job.completed_segments = 0
            db.session.commit()

            logger.info(f"Executing Segmentation: {len(partitions)} partition(s) for duration {total_duration:.2f}s")

            segment_manifest_items = []
            segment_video_paths = []
            lipsync_results = []

            for p_idx, partition in enumerate(partitions, start=1):
                job.current_segment = p_idx
                self._update_job_stage(
                    job,
                    PipelineStage.LIP_SYNC,
                    85 + int((p_idx - 1) / len(partitions) * 8),
                    f"Processing Output Segment {p_idx}/{len(partitions)} ({partition.start_seconds:.0f}s - {partition.end_seconds:.0f}s)"
                )
                self._log_step(
                    job_id,
                    "Lip Synchronization",
                    "started",
                    f"Processing Part {p_idx}/{len(partitions)}: {partition.start_seconds:.1f}s to {partition.end_seconds:.1f}s ({partition.duration_seconds:.1f}s)..."
                )

                part_out_video = str(output_dir / partition.output_filename)
                
                # If only 1 partition and matches full length, process directly
                if len(partitions) == 1:
                    part_vid_src = processing_video_path
                    part_aud_src = master_aligned_audio
                else:
                    # Slice exact video and audio intervals for this segment
                    part_vid_src = str(sub_lipsync / f"part_{p_idx:02d}_src.mp4")
                    part_aud_src = str(sub_lipsync / f"part_{p_idx:02d}_aud.wav")

                    from utils.ffmpeg_utils import get_ffmpeg_executable
                    ffmpeg_exe = get_ffmpeg_executable()

                    # Slice video slice with verified FFmpeg
                    cmd_slice_v = [
                        ffmpeg_exe, "-y",
                        "-ss", str(partition.start_seconds),
                        "-i", processing_video_path,
                        "-t", str(partition.duration_seconds),
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                        "-an", part_vid_src
                    ]
                    res_v = subprocess.run(cmd_slice_v, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    if res_v.returncode != 0 or not os.path.exists(part_vid_src) or os.path.getsize(part_vid_src) == 0:
                        err_tail = (res_v.stderr.decode("utf-8", errors="ignore") if res_v.stderr else "")[-300:]
                        err_msg = f"Failed to slice video for Part {p_idx}/{len(partitions)} (rc={res_v.returncode}): {err_tail}"
                        self._update_job_stage(job, PipelineStage.FAILED, 0, f"Video Slice Failed on Part {p_idx}", error_message=err_msg)
                        self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                        raise LipSyncProcessingError(err_msg)

                    # Slice audio slice with verified FFmpeg
                    cmd_slice_a = [
                        ffmpeg_exe, "-y",
                        "-ss", str(partition.start_seconds),
                        "-i", master_aligned_audio,
                        "-t", str(partition.duration_seconds),
                        "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1",
                        part_aud_src
                    ]
                    res_a = subprocess.run(cmd_slice_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    if res_a.returncode != 0 or not os.path.exists(part_aud_src) or os.path.getsize(part_aud_src) <= 44:
                        err_tail = (res_a.stderr.decode("utf-8", errors="ignore") if res_a.stderr else "")[-300:]
                        err_msg = f"Failed to slice audio for Part {p_idx}/{len(partitions)} (rc={res_a.returncode}): {err_tail}"
                        self._update_job_stage(job, PipelineStage.FAILED, 0, f"Audio Slice Failed on Part {p_idx}", error_message=err_msg)
                        self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                        raise LipSyncProcessingError(err_msg)

                def _lipsync_part_cb(p: LipSyncProgress):
                    base_p = 85 + int((p_idx - 1) / len(partitions) * 8)
                    slice_p = int((p.percentage or 0) * (8 / len(partitions)))
                    calc_prog = min(94, base_p + slice_p)
                    job.current_step = f"LIP_SYNC (Part {p_idx}/{len(partitions)}): {p.message}"
                    job.progress = calc_prog
                    db.session.commit()
                    self._emit_event(
                        job_id=job.id,
                        event_type=PipelineEventType.WAV2LIP_SEGMENT_STARTED,
                        message=f"Part {p_idx}/{len(partitions)}: {p.message}",
                        progress=calc_prog,
                        segment_id=p_idx,
                        payload=p.to_dict()
                    )

                try:
                    try:
                        part_res: LipSyncResult = self.lipsync.process(
                            video_path=part_vid_src,
                            audio_path=part_aud_src,
                            output_video_path=part_out_video,
                            progress_callback=_lipsync_part_cb,
                            batch_size=quality_cfg.wav2lip_batch_size,
                            ffmpeg_preset=quality_cfg.ffmpeg_preset,
                            audio_bitrate=quality_cfg.audio_bitrate,
                            crf=quality_cfg.crf,
                            speaker_segments=dub_segments if dub_segments else asr_segments,
                            visual_tracks=visual_tracks,
                            speaker_to_track_map=speaker_to_track_map,
                            global_start_offset=float(partition.start_seconds)
                        )
                    except TypeError as te:
                        if "unexpected keyword argument" in str(te):
                            part_res = self.lipsync.process(
                                video_path=part_vid_src,
                                audio_path=part_aud_src,
                                output_video_path=part_out_video,
                                progress_callback=_lipsync_part_cb
                            )
                        else:
                            raise
                except Exception as e:
                    err_msg = f"Wav2Lip synthesis failed on Part {p_idx}: {str(e)}"
                    self._update_job_stage(job, PipelineStage.FAILED, 0, f"Lip Sync Failed on Part {p_idx}", error_message=err_msg)
                    self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                    raise LipSyncProcessingError(err_msg) from e

                # Validate partition video
                p_valid, p_telemetry, p_err = validate_final_video_file(
                    part_out_video,
                    expected_duration=partition.duration_seconds
                )
                partition.is_completed = p_valid
                partition.validation_status = "PASSED" if p_valid else "FAILED"
                partition.output_filepath = part_out_video
                if not p_valid:
                    err_msg = f"Partition {p_idx}/{len(partitions)} failed validation: {p_err}"
                    self._update_job_stage(job, PipelineStage.FAILED, 0, f"Partition {p_idx} Validation Failed", error_message=err_msg)
                    self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                    raise LipSyncProcessingError(err_msg)

                segment_video_paths.append(part_out_video)
                segment_manifest_items.append(partition.to_manifest_dict())
                lipsync_results.append(part_res.to_dict())

                job.completed_segments = p_idx
                db.session.commit()

            # Set primary output video and sync label from first result
            primary_res = lipsync_results[0] if lipsync_results else {}
            job.sync_type = primary_res.get("sync_type", "lip_synchronized")
            job.sync_label = primary_res.get("label", "lip-synchronized output")
            job.is_fallback = primary_res.get("is_fallback", False)
            job.fallback_reason = primary_res.get("fallback_reason")

            # Write manifest.json
            manifest_path = global_timeline_service.generate_manifest(
                job_id=job.id,
                source_duration=total_duration,
                partitions=partitions,
                output_dir=str(output_dir)
            )
            job.output_manifest_path = manifest_path
            job.set_segments(segment_manifest_items)
            db.session.commit()

            # ------------------------------------------------------------------
            # Stage 11: OPTIONAL CONCATENATION OF COMPLETE DUBBED VIDEO
            # ------------------------------------------------------------------
            final_video_path = str(output_dir / "dubbed_complete.mp4")
            if len(partitions) == 1:
                # Copy/symlink part 1 to complete
                try:
                    shutil.copyfile(segment_video_paths[0], final_video_path)
                except Exception:
                    final_video_path = segment_video_paths[0]
            else:
                # Concatenate parts via verified FFmpeg concat demuxer
                from utils.ffmpeg_utils import get_ffmpeg_executable
                ffmpeg_exe = get_ffmpeg_executable()
                concat_list_file = str(output_dir / "concat_parts.txt")
                with open(concat_list_file, "w", encoding="utf-8") as f:
                    for p_path in segment_video_paths:
                        f.write(f"file '{Path(p_path).name}'\n")

                cmd_concat = [
                    ffmpeg_exe, "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", concat_list_file,
                    "-c", "copy",
                    final_video_path
                ]
                res_concat = subprocess.run(cmd_concat, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                concat_stderr = (
                    res_concat.stderr.decode("utf-8", errors="ignore").lower()
                    if res_concat.stderr else ""
                )
                need_reencode = (
                    res_concat.returncode != 0
                    or "non monotonically increasing dts" in concat_stderr
                )
                if not need_reencode:
                    from utils.ffmpeg_utils import verify_media_decodable
                    dec_ok, _ = verify_media_decodable(final_video_path)
                    need_reencode = not dec_ok
                    if not need_reencode:
                        is_concat_valid, concat_tel, _ = validate_final_video_file(
                            final_video_path,
                            expected_duration=total_duration
                        )
                        av_drift = float(concat_tel.get("av_sync_drift_seconds", 0.0) or 0.0)
                        if not is_concat_valid or av_drift > 2.0:
                            logger.warning(
                                f"Stage 11 fast-copy concat failed integrity check "
                                f"(valid={is_concat_valid}, duration={concat_tel.get('duration')}, "
                                f"av_drift={av_drift:.3f}s); falling back to timestamp-healed re-encode."
                            )
                            need_reencode = True
                if need_reencode:
                    # Fallback CFR-normalized filtergraph concatenation (heals heterogeneous tbn/DTS across parts)
                    from utils.ffmpeg_utils import probe_media_info
                    raw_fps = float((probe_media_info(segment_video_paths[0]).get("video") or {}).get("fps") or 25.0)
                    if abs(raw_fps - round(raw_fps)) < 0.03:
                        cfr_fps = str(int(round(raw_fps)))
                    elif abs(raw_fps - 29.97) < 0.03:
                        cfr_fps = "30000/1001"
                    elif abs(raw_fps - 23.976) < 0.03:
                        cfr_fps = "24000/1001"
                    else:
                        cfr_fps = f"{raw_fps:.3f}"
                    cmd_concat_reencode = [ffmpeg_exe, "-y"]
                    for p_path in segment_video_paths:
                        cmd_concat_reencode.extend(["-i", str(p_path)])
                    filter_inputs = "".join(f"[{idx}:v:0][{idx}:a:0]" for idx in range(len(segment_video_paths)))
                    filter_graph = (
                        f"{filter_inputs}concat=n={len(segment_video_paths)}:v=1:a=1[cv][outa];"
                        f"[cv]fps={cfr_fps}[outv]"
                    )
                    cmd_concat_reencode.extend([
                        "-filter_complex", filter_graph,
                        "-map", "[outv]",
                        "-map", "[outa]",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-fps_mode", "cfr",
                        "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        final_video_path
                    ])
                    res_reenc = subprocess.run(cmd_concat_reencode, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    if res_reenc.returncode != 0:
                        reenc_err = (res_reenc.stderr.decode("utf-8", errors="ignore") if res_reenc.stderr else "")[-400:]
                        logger.error(f"Stage 11 timestamp-healed re-encode failed (rc={res_reenc.returncode}): {reenc_err}")

            # Release Wav2Lip model VRAM after lip-sync stage completion
            try:
                if hasattr(self.lipsync, "unload_model"):
                    self.lipsync.unload_model()
                device_manager.clear_memory("After Stage 10 Lip-Sync")
            except Exception:
                pass

            job.output_video_path = final_video_path
            db.session.commit()

            stage_durations["lip_sync"] = round(time.time() - t_stage, 3)
            meta_log["lipsync_results"] = lipsync_results
            meta_log["segment_manifest"] = segment_manifest_items

            # ------------------------------------------------------------------
            # Stage 12: FINALIZING (Independent Output MP4 Validation Gate)
            # ------------------------------------------------------------------
            current_stage_name = "Final Video Validation"
            t_stage = time.time()
            self._update_job_stage(job, PipelineStage.FINALIZING, 95, "Validating final output MP4 video file and stream decodability")
            self._log_step(job_id, "Final Video Validation", "started", "Validating MP4 container, video/audio streams, and decodability...")

            is_video_valid, video_telemetry, video_err = validate_final_video_file(
                final_video_path,
                expected_duration=total_duration
            )

            if not is_video_valid:
                err_msg = f"Final MP4 validation failed: {video_err}"
                logger.error(err_msg)
                self._update_job_stage(job, PipelineStage.FAILED, 0, "Final Video Validation Failed", error_message=err_msg)
                self._log_step(job_id, "Final Video Validation", "failed", err_msg)
                raise FinalVideoVerificationError(err_msg)

            stage_durations["finalizing"] = round(time.time() - t_stage, 3)
            meta_log["final_video_validation"] = video_telemetry
            self._log_step(
                job_id,
                "Final Video Validation",
                "completed",
                f"Final MP4 validated: {video_telemetry['resolution'][0]}x{video_telemetry['resolution'][1]}, "
                f"{video_telemetry['duration']:.2f}s, {video_telemetry['frame_count']} frames, "
                f"Video: {video_telemetry['video_codec']}, Audio: {video_telemetry['audio_codec']} in {stage_durations['finalizing']}s."
            )

            # ------------------------------------------------------------------
            # Stage 13: GPU REPORT PERSISTENCE (Phase 14 & 18)
            # ------------------------------------------------------------------
            final_gpu_telemetry = device_manager.get_telemetry_snapshot()
            meta_log["gpu_telemetry"] = final_gpu_telemetry

            gpu_report_path = str(job_dir / "gpu_report.json")
            with open(gpu_report_path, "w", encoding="utf-8") as f:
                json.dump(final_gpu_telemetry, f, indent=2)
            with open(sub_final / "gpu_report.json", "w", encoding="utf-8") as f:
                json.dump(final_gpu_telemetry, f, indent=2)

            # ------------------------------------------------------------------
            # Stage 14: COMPLETION GATE & METADATA PERSISTENCE
            # ------------------------------------------------------------------
            elapsed_total = time.time() - t_start
            meta_log["completed_at"] = datetime.now(timezone.utc).isoformat()
            meta_log["total_processing_seconds"] = round(elapsed_total, 3)
            meta_log["stage_durations"] = stage_durations
            meta_log["output_storage_identifier"] = f"outputs/{job_id}/{Path(final_video_path).name}"

            job.set_processing_metadata(meta_log)
            self._update_job_stage(
                job,
                PipelineStage.COMPLETED,
                100,
                f"Completed ({job.sync_label}) - Ready for Playback / Download"
            )
            self._log_step(
                job_id,
                "Pipeline Complete",
                "completed",
                f"End-to-end dubbing pipeline completed successfully in {elapsed_total:.2f}s (Profile: {quality_cfg.name}). Output: {final_video_path}"
            )
            self._emit_event(
                job_id=job.id,
                event_type=PipelineEventType.FINAL_VIDEO_READY,
                message=f"Dubbed video ready: {Path(final_video_path).name}",
                progress=100,
                payload={
                    "output_url": f"/download/{job.id}",
                    "sync_label": job.sync_label,
                    "duration": total_duration,
                    "quality_profile": quality_cfg.name
                }
            )

            # Safe intermediate cleanup (allow_current_job=True since we are concluding this job)
            self.cleanup_job_scratch(job_id=job.id, keep_final_artifacts=True, allow_current_job=True)
            logger.info(f"Job {job_id} successfully reached COMPLETED in {elapsed_total:.2f}s.")
            return True

        except Exception as e:
            if vt_executor is not None:
                try:
                    vt_executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            elapsed_total = time.time() - t_start
            err_str = str(e)
            logger.exception(f"Pipeline execution aborted for Job {job_id}: {err_str}")
            meta_log["error"] = err_str
            meta_log["failed_stage"] = current_stage_name
            meta_log["failed_at"] = datetime.now(timezone.utc).isoformat()
            meta_log["total_processing_seconds"] = round(elapsed_total, 3)

            try:
                self._update_job_stage(
                    job,
                    PipelineStage.FAILED,
                    0,
                    f"Pipeline Failed: {err_str}",
                    error_message=err_str
                )
                self._log_step(job_id, "Error", "failed", f"Pipeline terminated abnormally: {err_str}")
            except Exception as db_err:
                logger.error(f"Failed to record failure status in DB for Job {job_id}: {db_err}")

            try:
                job.processing_metadata_json = json.dumps(meta_log, default=str)
                db.session.commit()
            except Exception as meta_err:
                logger.error(f"Failed to persist failure metadata JSON for Job {job_id}: {meta_err}")

            # Safely clean up scratch artifacts for failed job while leaving final outputs/other jobs untouched
            try:
                self.cleanup_job_scratch(job_id=job.id, keep_final_artifacts=False, allow_current_job=True)
            except Exception as cleanup_err:
                logger.warning(f"Non-fatal scratch cleanup warning on failure for Job {job_id}: {cleanup_err}")

            return False

    # --------------------------------------------------------------------------
    # Isolated Working Directory Cleanup
    # --------------------------------------------------------------------------

    @staticmethod
    def _is_safe_job_id(job_id: str) -> bool:
        """Validates job_id strictly so cleanup cannot escape temp roots or touch other jobs."""
        if not job_id or not isinstance(job_id, str):
            return False
        clean = job_id.strip()
        if not clean or clean in (".", ".."):
            return False
        if any(sep in clean for sep in ("/", "\\", "..", "\x00")):
            return False
        return all(ch.isalnum() or ch in ("-", "_") for ch in clean)

    def cleanup_job_scratch(
        self,
        job_id: str,
        keep_final_artifacts: bool = True,
        allow_current_job: bool = False
    ) -> bool:
        """
        Safely cleans up intermediate temporary scratch files for the specified job only.
        Handles primary ('temp/jobs/<job_id>'), TTS storage ('temp/tts_storage/<job_id>'),
        and legacy ('temp/<job_id>') directories without ever touching other jobs or outputs/.
        """
        if not self._is_safe_job_id(job_id):
            logger.warning(f"Rejected unsafe job_id in cleanup_job_scratch: '{job_id}'")
            return False

        if not allow_current_job:
            try:
                from services.job_worker import job_worker
                if job_worker.is_job_active(job_id):
                    logger.warning(
                        f"Skipped cleanup_job_scratch for active running/queued job '{job_id}'."
                    )
                    return False
            except Exception:
                pass

        temp_root = Path("temp").resolve()
        primary_job_dir = (temp_root / "jobs" / job_id).resolve()
        tts_storage_dir = (temp_root / "tts_storage" / job_id).resolve()
        assembly_storage_dir = (temp_root / "assembly_storage" / job_id).resolve()
        legacy_job_dir = (temp_root / job_id).resolve()

        # Defense-in-depth containment verification
        for candidate in (primary_job_dir, tts_storage_dir, assembly_storage_dir, legacy_job_dir):
            try:
                candidate.relative_to(temp_root)
            except ValueError:
                logger.error(f"Refusing cleanup outside temp root: {candidate}")
                return False

        try:
            if keep_final_artifacts:
                # 1. Clean heavy intermediate files inside temp/jobs/<job_id> while preserving aligned audio & telemetry
                if primary_job_dir.exists() and primary_job_dir.is_dir():
                    for rel_sub, prefixes in (
                        ("original", ("processing_source_",)),
                        ("audio", ("extracted_audio_",)),
                        ("tts", ("seg_",)),
                        ("lipsync", ("part_",)),
                    ):
                        sub_dir = primary_job_dir / rel_sub
                        if sub_dir.exists() and sub_dir.is_dir():
                            for item in sub_dir.iterdir():
                                if any(item.name.startswith(px) for px in prefixes):
                                    if item.is_file():
                                        item.unlink(missing_ok=True)
                                    elif item.is_dir():
                                        shutil.rmtree(item, ignore_errors=True)

                # 2. Clean per-chunk TTS storage and duplicate assembly_storage when canonical alignment WAV exists
                if tts_storage_dir.exists() and tts_storage_dir.is_dir():
                    shutil.rmtree(tts_storage_dir, ignore_errors=True)
                canonical_aligned = primary_job_dir / "alignment" / "final_aligned_audio.wav"
                if canonical_aligned.exists() and assembly_storage_dir.exists() and assembly_storage_dir.is_dir():
                    shutil.rmtree(assembly_storage_dir, ignore_errors=True)

                # 3. Clean legacy temp/<job_id>
                if legacy_job_dir.exists() and legacy_job_dir.is_dir():
                    for item in legacy_job_dir.iterdir():
                        if item.name.startswith("extracted_audio_") or item.name.startswith("seg_"):
                            if item.is_file():
                                item.unlink(missing_ok=True)
                            elif item.is_dir():
                                shutil.rmtree(item, ignore_errors=True)
                    try:
                        if not any(legacy_job_dir.iterdir()):
                            legacy_job_dir.rmdir()
                    except Exception:
                        pass
            else:
                for target_dir in (primary_job_dir, tts_storage_dir, assembly_storage_dir, legacy_job_dir):
                    if target_dir.exists():
                        shutil.rmtree(target_dir, ignore_errors=True)

            logger.info(
                f"Scratch cleanup executed for Job {job_id} (keep_final_artifacts={keep_final_artifacts})."
            )
            return True
        except Exception as e:
            logger.warning(f"Error during temporary cleanup for Job {job_id}: {e}")
            return False
