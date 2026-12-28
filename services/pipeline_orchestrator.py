import os
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.url_downloader import URLDownloaderService
from services.audio_extractor import AudioExtractorService
from services.video_splitter import VideoSplitterService
from services.asr_service import ASRService
from services.vad_service import VADService
from services.translator_service import TranslatorService
from services.tts_service import TTSService
from services.timing_aligner import TimingAlignerService, AudioVerificationError
from services.audio_assembly_service import AudioAssemblyService, AudioAssemblyVerificationError
from services.lipsync_service import LipSyncService
from utils.logger import logger
from config import BaseConfig


class PipelineOrchestrator:
    """
    Coordinates the real-time AI Video Dubbing Pipeline following the progressive lifecycle:
    Stage 1: VALIDATING - Duration limit check (<= 25 min / 1500s) & video container inspection
    Stage 2: EXTRACTING_AUDIO - Extract 16kHz mono WAV via FFmpeg
    Stage 3: TRANSCRIBING - Speech Recognition (Faster-Whisper) with timestamps
    Stage 4: TRANSLATING - Neural Machine Translation (NLLB-200) per segment
    Stage 5: GENERATING_TTS - Text-to-Speech synthesis per segment
    Stage 6: ANALYZING_PAUSES - Voice Activity & Pause Analysis (WebRTC VAD + Librosa)
    Stage 7: ALIGNING_AUDIO - Pause-Aware Alignment & Zero-Drift Master Audio Canvas Assembly
    Stage 8: VERIFYING_AUDIO - Physical WAV validation (Sample rate, channels, RMS, no clipping)
    Stage 9: READY_FOR_WAV2LIP - Validated dubbed audio ready for downstream visual sync
    """

    def __init__(self, app=None):
        self.app = app
        self.max_video_duration_seconds = (
            app.config.get("MAX_VIDEO_DURATION_SECONDS", BaseConfig.MAX_VIDEO_DURATION_SECONDS)
            if app and hasattr(app, "config")
            else BaseConfig.MAX_VIDEO_DURATION_SECONDS
        )
        self.url_downloader = URLDownloaderService()
        self.audio_extractor = AudioExtractorService()
        self.video_splitter = VideoSplitterService(segment_duration=600.0)  # 10 minutes
        self.asr = ASRService()
        self.vad = VADService()
        self.translator = TranslatorService()
        self.tts = TTSService()
        self.aligner = TimingAlignerService()
        self.assembler = AudioAssemblyService(target_sample_rate=16000, timing_aligner=self.aligner, max_duration_seconds=self.max_video_duration_seconds)
        self.lipsync = LipSyncService()

    def _log_step(self, job_id: str, step_name: str, status: str, message: str) -> None:
        """Helper to create and commit step logs to the database."""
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
            logger.error(f"Failed to write log for Job {job_id}: {e}")

    def run_pipeline(self, job_id: str, auto_invoke_wav2lip: bool = False) -> bool:
        """
        Executes the progressive user video dubbing pipeline for the given job.
        Strictly enforces the 25-minute limit, segment-based processing, pause-aware alignment,
        physical WAV validation, and gates downstream Wav2Lip execution until audio verification passes.
        """
        job = db.session.get(DubbingJob, job_id)
        if not job:
            logger.error(f"Job {job_id} not found in database.")
            return False

        job_dir = Path("temp") / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir = Path("outputs") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # ----------------------------------------------------
            # Stage 1: VALIDATING (Length & Container Check)
            # ----------------------------------------------------
            job.update_progress("validating", 10, "Stage 1: Validating Video & Duration Limit")
            self._log_step(job_id, "Validation", "started", "Checking video duration and audio tracks...")

            video_path = job.video_path
            meta = self.audio_extractor.get_media_metadata(video_path)
            total_duration = meta.get("duration", 0.0)
            job.duration_seconds = total_duration
            db.session.commit()

            # Enforce 25-minute (1500s) maximum input limit
            max_dur = self.max_video_duration_seconds
            if total_duration > max_dur:
                err_msg = (
                    f"Video duration ({total_duration/60:.1f} minutes) exceeds the maximum allowed limit "
                    f"of {max_dur/60:.1f} minutes ({max_dur} seconds). Processing rejected."
                )
                logger.error(f"Job {job_id} rejected: {err_msg}")
                job.update_progress("failed", 0, "Validation Failed: Exceeds 25 Minutes", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                return False

            if total_duration <= 0.05:
                err_msg = "Invalid video duration (0s or corrupted media file)."
                job.update_progress("failed", 0, "Validation Failed: Corrupted Media", error_message=err_msg)
                self._log_step(job_id, "Validation", "failed", err_msg)
                return False

            res_info = f"{meta['resolution'][0]}x{meta['resolution'][1]}" if meta.get("resolution") and meta["resolution"][0] > 0 else "Unknown"
            audio_info = f"{meta.get('audio_codec', 'None')} ({meta.get('audio_sample_rate', 0)}Hz)" if meta.get("has_audio") else "No native audio"
            self._log_step(job_id, "Validation", "completed", f"Duration: {total_duration:.2f}s | Resolution: {res_info} | Audio: {audio_info}")

            # ----------------------------------------------------
            # Stage 2: EXTRACTING_AUDIO (FFmpeg 16kHz mono WAV)
            # ----------------------------------------------------
            job.update_progress("extracting_audio", 25, "Stage 2: Audio Extraction (FFmpeg 16kHz Mono WAV)")
            self._log_step(job_id, "Audio Extraction", "started", "Extracting 16kHz mono WAV from source video...")
            
            raw_audio_path = str(job_dir / "extracted_audio.wav")
            self.audio_extractor.extract_audio(video_path, raw_audio_path)
            job.extracted_audio_path = raw_audio_path
            self._log_step(job_id, "Audio Extraction", "completed", "Audio extracted to 16kHz mono PCM WAV.")

            # ----------------------------------------------------
            # Stage 3: TRANSCRIBING (Speech Recognition - Faster-Whisper)
            # ----------------------------------------------------
            job.update_progress("transcribing", 40, "Stage 3: Speech Recognition (ASR)")
            self._log_step(job_id, "Speech Recognition", "started", f"Recognizing speech with accent: {job.source_accent}...")
            
            asr_segments = self.asr.transcribe(raw_audio_path, accent=job.source_accent)
            self._log_step(job_id, "Speech Recognition", "completed", f"Recognized {len(asr_segments)} speech segments with timestamps.")

            # ----------------------------------------------------
            # Stage 4: TRANSLATING (Neural Machine Translation - NLLB-200)
            # ----------------------------------------------------
            target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
            job.update_progress("translating", 55, f"Stage 4: Text Translation (NMT to {target_lang_name})")
            self._log_step(job_id, "Text Translation", "started", f"Translating {len(asr_segments)} segments to {target_lang_name}...")
            
            translated_segments = self.translator.translate_segments(asr_segments, target_lang=job.target_language)
            job.translated_text = " ".join([s.get("translated_text", "") for s in translated_segments if s.get("translated_text")])
            self._log_step(job_id, "Text Translation", "completed", f"Neural translation to {target_lang_name} completed.")

            # ----------------------------------------------------
            # Stage 5: GENERATING_TTS (Per-Segment Speech Synthesis)
            # ----------------------------------------------------
            job.update_progress("generating_tts", 70, f"Stage 5: Text-to-Speech ({target_lang_name})")
            self._log_step(job_id, "Text-to-Speech", "started", f"Synthesizing {len(translated_segments)} speech chunks...")
            
            tts_batch = self.tts.synthesize_segments(
                segments=translated_segments,
                target_lang=job.target_language,
                session_id=job_id
            )

            failed_tts = []
            for seg, tts_seg in zip(translated_segments, tts_batch.segments):
                seg_txt = str(seg.get("translated_text") or seg.get("translation") or "").strip()
                cpath = tts_seg.internal_path or tts_seg.synthesized_chunk_path
                if seg_txt and (str(getattr(tts_seg, "status", "completed")).lower() == "failed" or not cpath or not os.path.exists(cpath)):
                    failed_tts.append(f"seg {tts_seg.segment_id}: {getattr(tts_seg, 'error_message', 'TTS failed')}")
                seg["synthesized_chunk_path"] = cpath
                seg["audio_id"] = tts_seg.audio_id
                seg["storage_key"] = tts_seg.storage_key
                seg["storage_uri"] = f"private://audio/{job_id}/seg_{tts_seg.segment_id:04d}.wav"
                seg["synthesized_duration"] = tts_seg.duration

            if failed_tts:
                err_msg = "Text-to-Speech stage failed: " + "; ".join(failed_tts)
                self._log_step(job_id, "Text-to-Speech", "failed", err_msg)
                raise RuntimeError(err_msg)

            self._log_step(
                job_id,
                "Text-to-Speech",
                "completed",
                f"Synthesized {len(tts_batch.segments)} speech chunks using provider '{tts_batch.provider_name}' "
                f"({tts_batch.total_duration:.2f}s audio in {tts_batch.processing_time:.2f}s)."
            )

            # ----------------------------------------------------
            # Stage 6: ANALYZING_PAUSES (WebRTC VAD + Librosa Pause Analysis)
            # ----------------------------------------------------
            job.update_progress("analyzing_pauses", 80, "Stage 6: Voice Activity & Pause Analysis (VAD + Librosa)")
            self._log_step(job_id, "Pause Analysis", "started", "Analyzing voice activity and natural pause gaps...")
            
            speech_regs, silence_regs, probed_dur = self.vad.detect_speech_and_silence(raw_audio_path)
            self._log_step(
                job_id,
                "Pause Analysis",
                "completed",
                f"Identified {len(speech_regs)} speech regions and {len(silence_regs)} pause gaps via WebRTC VAD + Librosa."
            )

            # ----------------------------------------------------
            # Stage 7: ALIGNING_AUDIO (Final Audio Assembly on Master Canvas)
            # ----------------------------------------------------
            job.update_progress("aligning_audio", 88, "Stage 7: Final Audio Assembly & Zero-Drift Canvas Alignment")
            self._log_step(job_id, "Audio Assembly", "started", "Assembling translated TTS chunks on master audio canvas...")
            
            master_aligned_audio = str(job_dir / f"master_dubbed_{job.target_language}.wav")
            assembly_json_path = str(job_dir / f"assembly_report_{job.target_language}.json")

            assembly_result = self.assembler.assemble_audio(
                segments=translated_segments,
                total_duration=total_duration,
                target_language=job.target_language,
                session_id=job_id,
                output_audio_path=master_aligned_audio,
                output_json_path=assembly_json_path
            )
            job.aligned_audio_path = master_aligned_audio

            self._log_step(
                job_id,
                "Audio Assembly",
                "completed",
                f"Master audio track assembled on zero-drift canvas "
                f"(MAE: {assembly_result.metrics.mean_absolute_timing_error*1000.0:.1f}ms, Max drift: {assembly_result.metrics.maximum_timing_error:.2f}s, Overlaps: {assembly_result.metrics.number_of_overlaps_detected})."
            )

            # ----------------------------------------------------
            # Stage 8: VERIFYING_AUDIO (Physical WAV Integrity Validation)
            # ----------------------------------------------------
            job.update_progress("verifying_audio", 95, "Stage 8: Physical Aligned Audio Verification")
            self._log_step(job_id, "Audio Verification", "started", "Validating physical master aligned WAV format, duration, and signal integrity...")

            is_valid, telemetry, err = self.assembler.verify_assembled_audio(master_aligned_audio, expected_duration=total_duration)
            if not is_valid:
                job.final_audio_verified = False
                db.session.commit()
                logger.error(f"FINAL_AUDIO_VERIFIED = FALSE: Aligned audio verification failed: {err}")
                raise AudioAssemblyVerificationError(f"FINAL_AUDIO_VERIFIED = FALSE: Aligned audio verification failed: {err}")

            # Explicit Playability Gate passed
            job.final_audio_verified = True
            db.session.commit()

            self._log_step(
                job_id,
                "Audio Verification",
                "completed",
                f"FINAL_AUDIO_VERIFIED = TRUE: Master audio verified ({telemetry['duration_seconds']:.2f}s, Peak: {telemetry['max_peak']:.2f}, RMS: {telemetry['rms_energy']:.2f}, 16kHz Mono 16-bit PCM, Playable: {telemetry.get('is_playable', True)})."
            )

            # ----------------------------------------------------
            # Stage 9: READY_FOR_WAV2LIP (Gated Completion of Audio Pipeline)
            # ----------------------------------------------------
            if not auto_invoke_wav2lip:
                job.update_progress(
                    status="ready_for_wav2lip",
                    progress=100,
                    current_step="Stage 9: Audio Aligned & Verified - Ready for Wav2Lip"
                )
                self._log_step(
                    job_id,
                    "Ready for Wav2Lip",
                    "completed",
                    "FINAL_AUDIO_VERIFIED = TRUE: Final dubbed audio is physically verified, pause-aligned, and ready for video multiplexing/Wav2Lip."
                )
                logger.info(f"Pipeline reached READY_FOR_WAV2LIP for Job {job_id} -> '{master_aligned_audio}'")
                return True

            # If auto_invoke_wav2lip explicitly enabled:
            if not job.final_audio_verified:
                err_msg = "Wav2Lip invocation blocked: FINAL_AUDIO_VERIFIED is False."
                job.update_progress("failed", 0, "Processing Failed", error_message=err_msg)
                self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
                return False

            job.update_progress("merging_lipsync", 98, "Stage 10: Audio-Video Merging & Lip Synchronization")
            self._log_step(job_id, "Lip Synchronization", "started", "Synthesizing visual speech movements and multiplexing dubbed audio...")
            final_output_path = str(output_dir / f"dubbed_{job.target_language}_{job.original_filename}")

            def _lipsync_progress(p):
                job.current_step = f"Stage 10: {p.message}"
                db.session.commit()

            lipsync_res = self.lipsync.process(
                video_path=video_path,
                audio_path=master_aligned_audio,
                output_video_path=final_output_path,
                progress_callback=_lipsync_progress
            )

            job.output_video_path = lipsync_res.output_video_path
            job.sync_type = lipsync_res.sync_type
            job.sync_label = lipsync_res.label
            job.is_fallback = lipsync_res.is_fallback
            job.fallback_reason = lipsync_res.fallback_reason

            if lipsync_res.is_fallback:
                log_msg = (
                    f"Audio-synchronized output generated (Fallback: {lipsync_res.fallback_reason}). "
                    f"Dubbed audio merged on device '{lipsync_res.device}'."
                )
            else:
                log_msg = (
                    f"Lip-synchronized output generated successfully using Wav2Lip neural model "
                    f"on device '{lipsync_res.device}' ({lipsync_res.processed_frames} frames)."
                )

            job.update_progress("completed", 100, f"Completed ({lipsync_res.label}) - View / Download Dubbed Video")
            self._log_step(job_id, "Lip Synchronization", "completed", log_msg)
            self._log_step(job_id, "Pipeline Complete", "completed", f"Final video ready: {final_output_path} ({lipsync_res.label})")
            return True

        except Exception as e:
            logger.exception(f"Pipeline failed for Job {job_id}: {str(e)}")
            job.update_progress("failed", 0, "Processing Failed", error_message=str(e))
            self._log_step(job_id, "Error", "failed", f"Pipeline aborted: {str(e)}")
            return False

    def run_lipsync(self, job_id: str) -> bool:
        """
        Executes Stage 10: Audio-Video Merging & Lip Synchronization directly on a job
        that has completed audio alignment and verification.
        """
        job = db.session.get(DubbingJob, job_id)
        if not job:
            logger.error(f"Job {job_id} not found in database.")
            return False

        if not job.aligned_audio_path or not os.path.exists(job.aligned_audio_path):
            err_msg = f"Master aligned audio not found at '{job.aligned_audio_path}'. Run audio pipeline first."
            logger.error(err_msg)
            job.update_progress("failed", 0, "Lip Sync Failed: Aligned Audio Missing", error_message=err_msg)
            self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
            return False

        # Independent Playability / Wav2Lip Gate Verification
        is_valid, telemetry, err = self.assembler.verify_audio_playability(job.aligned_audio_path)
        if not is_valid:
            err_msg = f"FINAL_AUDIO_VERIFIED = FALSE: Master aligned audio at '{job.aligned_audio_path}' failed playability check: {err}. Wav2Lip blocked."
            logger.error(err_msg)
            job.final_audio_verified = False
            job.update_progress("failed", 0, "Lip Sync Blocked: Invalid Audio", error_message=err_msg)
            self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
            return False

        job.final_audio_verified = True
        db.session.commit()

        if not job.video_path or not os.path.exists(job.video_path):
            err_msg = f"Source video not found at '{job.video_path}'."
            logger.error(err_msg)
            job.update_progress("failed", 0, "Lip Sync Failed: Video Missing", error_message=err_msg)
            self._log_step(job_id, "Lip Synchronization", "failed", err_msg)
            return False

        output_dir = Path("outputs") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = str(output_dir / f"dubbed_{job.target_language}_{job.original_filename}")

        try:
            job.update_progress("merging_lipsync", 98, "Stage 10: Audio-Video Merging & Lip Synchronization")
            self._log_step(job_id, "Lip Synchronization", "started", "Synthesizing visual speech movements and multiplexing dubbed audio...")

            def _lipsync_progress(p):
                job.current_step = f"Stage 10: {p.message}"
                db.session.commit()

            lipsync_res = self.lipsync.process(
                video_path=job.video_path,
                audio_path=job.aligned_audio_path,
                output_video_path=final_output_path,
                progress_callback=_lipsync_progress
            )

            job.output_video_path = lipsync_res.output_video_path
            job.sync_type = lipsync_res.sync_type
            job.sync_label = lipsync_res.label
            job.is_fallback = lipsync_res.is_fallback
            job.fallback_reason = lipsync_res.fallback_reason

            if lipsync_res.is_fallback:
                log_msg = (
                    f"Audio-synchronized output generated (Fallback: {lipsync_res.fallback_reason}). "
                    f"Dubbed audio merged on device '{lipsync_res.device}'."
                )
            else:
                log_msg = (
                    f"Lip-synchronized output generated successfully using Wav2Lip neural model "
                    f"on device '{lipsync_res.device}' ({lipsync_res.processed_frames} frames)."
                )

            job.update_progress("completed", 100, f"Completed ({lipsync_res.label}) - View / Download Dubbed Video")
            self._log_step(job_id, "Lip Synchronization", "completed", log_msg)
            self._log_step(job_id, "Pipeline Complete", "completed", f"Final video ready: {final_output_path} ({lipsync_res.label})")
            return True

        except Exception as e:
            logger.exception(f"LipSync failed for Job {job_id}: {str(e)}")
            job.update_progress("failed", 0, "Lip Sync Processing Failed", error_message=str(e))
            self._log_step(job_id, "Lip Synchronization", "failed", f"LipSync aborted: {str(e)}")
            return False

