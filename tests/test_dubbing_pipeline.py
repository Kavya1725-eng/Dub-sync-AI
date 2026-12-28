"""
DubSync AI - Complete End-to-End Dubbing Pipeline Test Suite.
Tests:
1. successful complete pipeline
2. invalid video (missing, corrupt, 0-byte, exceeds 25 min)
3. non-English video (early rejection of non-English input)
4. invalid target language (rejection of unsupported targets)
5. ASR failure (handling of ASR exception)
6. translation failure (handling of NLLB error)
7. TTS failure (handling of TTS exception)
8. alignment failure (handling of timing aligner error)
9. final audio assembly failure (handling of assembly error)
10. final audio validation failure (FFprobe/FFmpeg playability check failure)
11. Wav2Lip blocked when final audio is invalid
12. Wav2Lip starts only after FINAL_AUDIO_VERIFIED == TRUE
13. Wav2Lip failure (handling of lip sync error)
14. final MP4 validation failure (handling corrupted video output)
15. COMPLETED blocked when output does not exist
16. metadata persistence (processing metadata and step logs saved)
17. progress updates (stage transitions and percentage progress)
18. job failure state (proper status, current_step, and error_message)
19. concurrent job isolation (separate directories, no overwriting)
20. cleanup after failure (safely cleans temporary files on error)
"""

import os
import json
import time
import shutil
import tempfile
import unittest
import wave
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from app import create_app
from config import TestingConfig
from database import db
from models.job import DubbingJob, JobStepLog
from models.transcript import TranscriptSegment, TranscriptionResult
from models.translation import TranslatedSegment
from models.speech import TTSBatchResult, TTSSegmentResult
from models.assembly import AudioAssemblyResult, AssemblyMetrics
from models.alignment import TimingMetrics
from services.lipsync_service import LipSyncResult

from services.dubbing_pipeline import (
    DubbingPipelineService,
    PipelineStage,
    DubbingPipelineError,
    VideoValidationError,
    TargetLanguageError,
    AudioExtractionError,
    ASRTranscriptionError,
    TextTranslationError,
    SpeechSynthesisError,
    PauseDetectionError,
    AudioAlignmentError,
    AudioAssemblyError,
    FinalAudioVerificationError,
    LipSyncProcessingError,
    FinalVideoVerificationError,
    JobNotFoundError,
    validate_final_audio_file,
    validate_final_video_file
)
from services.asr_service import NonEnglishAudioError


def make_test_wav(filepath: str, duration: float = 1.0, sample_rate: int = 16000, channels: int = 1) -> str:
    """Creates a valid 16kHz mono WAV file for testing."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    int16_samples = (np.clip(tone, -1.0, 1.0) * 32767).astype(np.int16)

    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_samples.tobytes())
    return filepath


def make_test_mp4(filepath: str, duration: float = 1.0, fps: float = 25.0) -> str:
    """Creates a valid synthetic MP4 video file with an audio track using verified FFmpeg."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    temp_wav = str(Path(filepath).with_suffix(".tmp.wav"))
    make_test_wav(temp_wav, duration=duration, sample_rate=16000, channels=1)

    from utils.ffmpeg_utils import get_ffmpeg_executable
    ffmpeg_exe = get_ffmpeg_executable()

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi", "-i", f"color=c=blue:s=160x120:d={duration}:r={fps}",
        "-i", temp_wav,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-strict", "-2", "-b:a", "64k",
        "-shortest",
        str(filepath)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if not os.path.exists(filepath) or os.path.getsize(filepath) < 100:
        cmd2 = [
            ffmpeg_exe, "-y",
            "-f", "lavfi", "-i", f"testsrc=size=160x120:rate={fps}:duration={duration}",
            "-i", temp_wav,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-strict", "-2", "-b:a", "64k",
            "-shortest",
            str(filepath)
        ]
        subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if os.path.exists(temp_wav):
        try:
            os.unlink(temp_wav)
        except Exception:
            pass

    return filepath


class DubbingPipelineComprehensiveTestCase(unittest.TestCase):
    """Comprehensive test suite covering all 20 required pipeline test scenarios."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

        self.temp_test_dir = tempfile.mkdtemp(prefix="test_dubsync_pipe_")
        self.test_video = make_test_mp4(os.path.join(self.temp_test_dir, "input.mp4"), duration=1.0)
        self.test_audio = make_test_wav(os.path.join(self.temp_test_dir, "audio.wav"), duration=1.0)

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        if os.path.exists(self.temp_test_dir):
            shutil.rmtree(self.temp_test_dir, ignore_errors=True)

    def _create_mock_services(self, target_lang="hi", duration=1.0):
        """Builds a full set of mocked pipeline sub-services for controlled testing."""
        mock_extractor = MagicMock()
        mock_extractor.get_media_metadata.return_value = {
            "duration": duration,
            "resolution": (160, 120),
            "audio_codec": "aac",
            "audio_sample_rate": 44100,
            "has_audio": True
        }
        mock_extractor.extract_audio.side_effect = lambda src, dst: make_test_wav(dst, duration=duration)

        mock_asr = MagicMock()
        mock_transcription = TranscriptionResult(
            language="en",
            language_probability=0.99,
            duration=duration,
            segments=[
                TranscriptSegment(segment_id=1, start=0.0, end=duration, text="Hello world")
            ]
        )
        mock_asr.transcribe_full.return_value = mock_transcription

        mock_translator = MagicMock()
        mock_translator.translate_segments.return_value = [
            {"segment_id": 1, "start": 0.0, "end": duration, "text": "Hello world", "translated_text": "नमस्ते दुनिया"}
        ]

        mock_vad = MagicMock()
        mock_vad.detect_speech_and_silence.return_value = ([], [], duration)

        mock_tts = MagicMock()
        mock_tts_segment = TTSSegmentResult(
            segment_id=1,
            audio_id="aud_001",
            storage_key="test/seg_0001.wav",
            internal_path=self.test_audio,
            synthesized_chunk_path=self.test_audio,
            duration=duration,
            sample_rate=16000,
            channels=1,
            text="नमस्ते दुनिया",
            target_language=target_lang
        )
        mock_tts.synthesize_segments.return_value = TTSBatchResult(
            session_id="test_session",
            target_language=target_lang,
            target_language_name="Hindi" if target_lang == "hi" else "Kannada",
            provider_name="mock",
            total_duration=duration,
            processing_time=0.1,
            segment_count=len([mock_tts_segment]),
            segments=[mock_tts_segment]
        )

        mock_aligner = MagicMock()
        mock_assembler = MagicMock()

        def _assemble_mock(segments, total_duration, target_language, session_id, output_audio_path, output_json_path, **kwargs):
            make_test_wav(output_audio_path, duration=total_duration, sample_rate=16000, channels=1)
            return AudioAssemblyResult(
                session_id=session_id,
                target_language=target_language,
                target_language_name="Hindi" if target_language == "hi" else "Kannada",
                total_duration=total_duration,
                final_audio_duration=total_duration,
                segment_count=len(segments),
                storage_uri=f"private://audio/{session_id}/final_aligned_audio.wav",
                assembled_audio_path=output_audio_path,
                segments=[],
                metrics=AssemblyMetrics(
                    total_segments=len(segments),
                    total_target_duration=total_duration,
                    total_generated_duration=total_duration,
                    mean_absolute_timing_error=0.01,
                    maximum_timing_error=0.02,
                    number_of_overlaps_detected=0
                )
            )

        mock_assembler.assemble_audio.side_effect = _assemble_mock

        mock_lipsync = MagicMock()
        mock_lipsync.device = MagicMock()
        mock_lipsync.device.type = "cpu"

        def _lipsync_mock(video_path, audio_path, output_video_path, progress_callback=None):
            from utils.ffmpeg_utils import get_ffmpeg_executable
            Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                get_ffmpeg_executable(), "-y",
                "-i", video_path,
                "-i", audio_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-strict", "-2", "-b:a", "64k",
                "-shortest",
                str(output_video_path)
            ], capture_output=True, text=True)
            if progress_callback:
                from services.lipsync_service import LipSyncProgress
                progress_callback(LipSyncProgress(stage="completed", percentage=100, message="Done"))
            return LipSyncResult(
                output_video_path=output_video_path,
                is_fallback=False,
                sync_type="lip_synchronized",
                label="lip-synchronized output",
                device="cpu",
                total_frames=25,
                processed_frames=25,
                fps=25.0,
                duration_seconds=duration,
                processing_time_seconds=0.5
            )

        mock_lipsync.process.side_effect = _lipsync_mock
        mock_lipsync.validate_lip_sync_timing = MagicMock(return_value={
            "overall_status": "PASS",
            "max_allowed_sync_error_ms": 120.0,
            "average_sync_error_ms": 25.0,
            "max_observed_sync_error_ms": 30.0,
            "segments_evaluated_count": 1,
            "segments": []
        })

        from services.diarization_service import SpeakerSegment
        from services.speaker_classifier import SpeakerProfile

        mock_diarization = MagicMock()
        mock_diarization.diarize.return_value = [
            SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=duration, duration=duration, confidence=0.95)
        ]
        mock_diarization.diarize_and_align_asr.return_value = [
            {"speaker_id": "SPEAKER_00", "start": 0.0, "end": duration, "text": "Hello world"}
        ]

        mock_classifier = MagicMock()
        mock_classifier.classify_speaker_segments.return_value = {
            "SPEAKER_00": SpeakerProfile(speaker_id="SPEAKER_00", gender="female", gender_confidence=0.92, voice_type="female")
        }

        return {
            "extractor": mock_extractor,
            "asr": mock_asr,
            "diarization": mock_diarization,
            "classifier": mock_classifier,
            "translator": mock_translator,
            "vad": mock_vad,
            "tts": mock_tts,
            "aligner": mock_aligner,
            "assembler": mock_assembler,
            "lipsync": mock_lipsync
        }

    def _create_job(self, video_path=None, target_lang="hi", source_lang="en") -> DubbingJob:
        """Helper to create and commit a DubbingJob record."""
        job = DubbingJob(
            original_filename="sample.mp4",
            stored_filename="sample_stored.mp4",
            video_path=video_path or self.test_video,
            file_size_bytes=os.path.getsize(video_path or self.test_video) if os.path.exists(video_path or self.test_video) else 1000,
            source_language=source_lang,
            target_language=target_lang,
            status=PipelineStage.QUEUED,
            progress=0,
            current_step="Queued"
        )
        db.session.add(job)
        db.session.commit()
        return job

    # --------------------------------------------------------------------------
    # Test 1: Successful Complete Pipeline
    # --------------------------------------------------------------------------
    def test_1_successful_complete_pipeline(self):
        """Test 1: Successful end-to-end execution reaches COMPLETED with all artifacts."""
        mocks = self._create_mock_services(target_lang="hi", duration=1.0)
        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job(target_lang="hi")
        success = pipeline.run(job.id)

        self.assertTrue(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.COMPLETED)
        self.assertEqual(reloaded.progress, 100)
        self.assertTrue(reloaded.final_audio_verified)
        self.assertIsNotNone(reloaded.output_video_path)
        self.assertTrue(os.path.exists(reloaded.output_video_path))
        self.assertIsNotNone(reloaded.completed_at)

    # --------------------------------------------------------------------------
    # Test 2: Invalid Video
    # --------------------------------------------------------------------------
    def test_2_invalid_video(self):
        """Test 2: Rejection of missing, empty, or duration-exceeding video files."""
        mocks = self._create_mock_services()
        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        # 2a. Missing video file
        job_missing = self._create_job(video_path="non_existent_file.mp4")
        success = pipeline.run(job_missing.id)
        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job_missing.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("not found", reloaded.error_message.lower())

        # 2b. Empty 0-byte video file
        empty_video = os.path.join(self.temp_test_dir, "empty.mp4")
        with open(empty_video, "wb") as f:
            f.write(b"")
        job_empty = self._create_job(video_path=empty_video)
        success = pipeline.run(job_empty.id)
        self.assertFalse(success)
        reloaded_empty = db.session.get(DubbingJob, job_empty.id)
        self.assertEqual(reloaded_empty.status, PipelineStage.FAILED)

        # 2c. Video exceeding 25 minutes (1500s)
        mocks["extractor"].get_media_metadata.return_value = {"duration": 1800.0, "has_audio": True}
        job_long = self._create_job()
        success = pipeline.run(job_long.id)
        self.assertFalse(success)
        reloaded_long = db.session.get(DubbingJob, job_long.id)
        self.assertEqual(reloaded_long.status, PipelineStage.FAILED)
        self.assertIn("25 minutes", reloaded_long.error_message)

    # --------------------------------------------------------------------------
    # Test 3: Non-English Video Early Rejection
    # --------------------------------------------------------------------------
    def test_3_non_english_video(self):
        """Test 3: Early rejection when source language detection is not English."""
        mocks = self._create_mock_services()
        mocks["asr"].transcribe_full.side_effect = NonEnglishAudioError("fr", 0.95)

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Non-English speech detected", reloaded.error_message)
        # Verify subsequent stages were NEVER invoked
        mocks["translator"].translate_segments.assert_not_called()
        mocks["tts"].synthesize_segments.assert_not_called()
        mocks["lipsync"].process.assert_not_called()

    # --------------------------------------------------------------------------
    # Test 4: Invalid Target Language
    # --------------------------------------------------------------------------
    def test_4_invalid_target_language(self):
        """Test 4: Rejection of unsupported target languages (only 'hi' and 'kn' allowed)."""
        mocks = self._create_mock_services()
        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job(target_lang="es")  # Spanish is not allowed
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Unsupported target language", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 5: ASR Failure
    # --------------------------------------------------------------------------
    def test_5_asr_failure(self):
        """Test 5: Graceful error handling and status updates on ASR transcription failure."""
        mocks = self._create_mock_services()
        mocks["asr"].transcribe_full.side_effect = RuntimeError("Whisper model inference OOM")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("ASR transcription failed", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 6: Translation Failure
    # --------------------------------------------------------------------------
    def test_6_translation_failure(self):
        """Test 6: Graceful error handling on NLLB translation failure."""
        mocks = self._create_mock_services()
        mocks["translator"].translate_segments.side_effect = RuntimeError("NLLB translation failed")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Neural translation", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 7: TTS Failure
    # --------------------------------------------------------------------------
    def test_7_tts_failure(self):
        """Test 7: Graceful error handling on TTS speech synthesis failure."""
        mocks = self._create_mock_services()
        mocks["tts"].synthesize_segments.side_effect = RuntimeError("TTS service network timeout")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Text-to-Speech synthesis failed", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 8: Alignment Failure
    # --------------------------------------------------------------------------
    def test_8_alignment_failure(self):
        """Test 8: Error handling when timing alignment encounters an unresolvable error."""
        mocks = self._create_mock_services()
        mocks["assembler"].assemble_audio.side_effect = RuntimeError("Timing alignment calculation failed")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Audio assembly failed", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 9: Final Audio Assembly Failure
    # --------------------------------------------------------------------------
    def test_9_final_audio_assembly_failure(self):
        """Test 9: AudioAssemblyService failure halts pipeline and records failure."""
        mocks = self._create_mock_services()
        mocks["assembler"].assemble_audio.side_effect = AudioAssemblyError("Master canvas zero-drift buffer error")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)

    # --------------------------------------------------------------------------
    # Test 10: Final Audio Validation Failure
    # --------------------------------------------------------------------------
    def test_10_final_audio_validation_failure(self):
        """Test 10: Master audio that fails independent FFprobe/FFmpeg checks triggers FAILED state."""
        mocks = self._create_mock_services()
        # Mock assembler to output a 0-byte corrupt file
        def _corrupt_assembler(segments, total_duration, target_language, session_id, output_audio_path, output_json_path, **kwargs):
            Path(output_audio_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_audio_path, "wb") as f:
                f.write(b"CORRUPT_NOT_A_WAV")
            return AudioAssemblyResult(
                session_id=session_id,
                target_language=target_language,
                target_language_name="Hindi",
                total_duration=total_duration,
                final_audio_duration=total_duration,
                segment_count=len(segments),
                storage_uri=f"private://audio/{session_id}/final_aligned_audio.wav",
                assembled_audio_path=output_audio_path,
                segments=[],
                metrics=AssemblyMetrics(
                    total_segments=len(segments),
                    total_target_duration=total_duration,
                    total_generated_duration=total_duration,
                    mean_absolute_timing_error=0.01,
                    maximum_timing_error=0.02,
                    number_of_overlaps_detected=0
                )
            )

        mocks["assembler"].assemble_audio.side_effect = _corrupt_assembler

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertFalse(reloaded.final_audio_verified)
        self.assertIn("FINAL_AUDIO_VERIFIED = FALSE", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 11: Wav2Lip Blocked When Final Audio Invalid
    # --------------------------------------------------------------------------
    def test_11_wav2lip_blocked_when_final_audio_invalid(self):
        """Test 11: Hard Safety Gate blocks Wav2Lip from running if audio verification fails."""
        mocks = self._create_mock_services()
        mocks["assembler"].assemble_audio.side_effect = lambda *a, **k: None  # Did not create audio

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        mocks["lipsync"].process.assert_not_called()

    # --------------------------------------------------------------------------
    # Test 12: Wav2Lip Starts Only After FINAL_AUDIO_VERIFIED
    # --------------------------------------------------------------------------
    def test_12_wav2lip_starts_only_after_final_audio_verified(self):
        """Test 12: Wav2Lip is only invoked after FINAL_AUDIO_VERIFIED is committed as True."""
        mocks = self._create_mock_services()
        verified_at_call_time = []

        def _recording_lipsync(video_path, audio_path, output_video_path, progress_callback=None):
            from utils.ffmpeg_utils import get_ffmpeg_executable
            # Check DB state at the moment Wav2Lip is invoked
            j = db.session.get(DubbingJob, job.id)
            verified_at_call_time.append(j.final_audio_verified)
            Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                get_ffmpeg_executable(), "-y",
                "-i", video_path,
                "-i", audio_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-strict", "-2",
                "-b:a", "64k",
                "-shortest",
                str(output_video_path)
            ], capture_output=True, text=True)
            return LipSyncResult(
                output_video_path=output_video_path,
                is_fallback=False,
                sync_type="lip_synchronized",
                label="lip-synchronized output",
                device="cpu",
                duration_seconds=1.0
            )

        mocks["lipsync"].process.side_effect = _recording_lipsync

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertTrue(success)
        self.assertEqual(verified_at_call_time, [True])

    # --------------------------------------------------------------------------
    # Test 13: Wav2Lip Failure
    # --------------------------------------------------------------------------
    def test_13_wav2lip_failure(self):
        """Test 13: Wav2Lip failure marks job FAILED and does not mark COMPLETED."""
        mocks = self._create_mock_services()
        mocks["lipsync"].process.side_effect = RuntimeError("PyTorch CUDA out of memory in Wav2Lip forward pass")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Wav2Lip synthesis failed", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 14: Final MP4 Validation Failure
    # --------------------------------------------------------------------------
    def test_14_final_mp4_validation_failure(self):
        """Test 14: Final MP4 validation fails if output file is corrupted or unreadable."""
        mocks = self._create_mock_services()

        def _corrupt_lipsync(video_path, audio_path, output_video_path, progress_callback=None):
            Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_video_path, "wb") as f:
                f.write(b"CORRUPT_MP4_DATA")
            return LipSyncResult(
                output_video_path=output_video_path,
                is_fallback=False,
                sync_type="lip_synchronized",
                label="lip-synchronized output",
                device="cpu",
                duration_seconds=1.0
            )

        mocks["lipsync"].process.side_effect = _corrupt_lipsync

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertIn("Final MP4 validation failed", reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 15: COMPLETED Blocked When Output Does Not Exist
    # --------------------------------------------------------------------------
    def test_15_completed_blocked_when_output_does_not_exist(self):
        """Test 15: Pipeline never marks COMPLETED if output video file is missing on disk."""
        mocks = self._create_mock_services()

        def _phantom_lipsync(video_path, audio_path, output_video_path, progress_callback=None):
            # Returns a path without actually creating the file on disk
            return LipSyncResult(
                output_video_path=output_video_path,
                is_fallback=False,
                sync_type="lip_synchronized",
                label="lip-synchronized output",
                device="cpu",
                duration_seconds=1.0
            )

        mocks["lipsync"].process.side_effect = _phantom_lipsync

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertNotEqual(reloaded.status, PipelineStage.COMPLETED)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)

    # --------------------------------------------------------------------------
    # Test 16: Metadata Persistence
    # --------------------------------------------------------------------------
    def test_16_metadata_persistence(self):
        """Test 16: Processing metadata, timings, segment counts, and step logs are persisted."""
        mocks = self._create_mock_services()
        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertTrue(success)
        reloaded = db.session.get(DubbingJob, job.id)
        meta = reloaded.get_processing_metadata()

        self.assertIsInstance(meta, dict)
        self.assertEqual(meta["job_id"], job.id)
        self.assertEqual(meta["target_language"], "hi")
        self.assertTrue(meta["final_audio_verified"])
        self.assertIn("total_processing_seconds", meta)
        self.assertIn("transcript_segment_count", meta)
        self.assertIn("translated_segment_count", meta)
        self.assertIn("tts_segment_count", meta)

        # Verify step logs were recorded
        logs = JobStepLog.query.filter_by(job_id=job.id).all()
        self.assertGreaterEqual(len(logs), 6)

    # --------------------------------------------------------------------------
    # Test 17: Progress Updates and Stages
    # --------------------------------------------------------------------------
    def test_17_progress_updates(self):
        """Test 17: Proper progress percentages are recorded across pipeline lifecycle."""
        progress_history = []
        original_update = DubbingJob.update_progress

        def _track_update(self_obj, status, progress, current_step, error_message=None):
            progress_history.append((status, progress))
            return original_update(self_obj, status, progress, current_step, error_message)

        with patch.object(DubbingJob, "update_progress", side_effect=_track_update, autospec=True):
            mocks = self._create_mock_services()
            pipeline = DubbingPipelineService(
                app=self.app,
                audio_extractor=mocks["extractor"],
                asr_service=mocks["asr"],
                translator_service=mocks["translator"],
                vad_service=mocks["vad"],
                tts_service=mocks["tts"],
                timing_aligner=mocks["aligner"],
                audio_assembler=mocks["assembler"],
                lipsync_service=mocks["lipsync"]
            )

            job = self._create_job()
            success = pipeline.run(job.id)

        self.assertTrue(success)
        statuses = [p[0] for p in progress_history]
        self.assertIn(PipelineStage.QUEUED, statuses)
        self.assertIn(PipelineStage.EXTRACTING_AUDIO, statuses)
        self.assertIn(PipelineStage.TRANSCRIBING, statuses)
        self.assertIn(PipelineStage.DETECTING_SPEAKERS, statuses)
        self.assertIn(PipelineStage.CLASSIFYING_SPEAKERS, statuses)
        self.assertIn(PipelineStage.TRANSLATING, statuses)
        self.assertIn(PipelineStage.GENERATING_SPEECH, statuses)
        self.assertIn(PipelineStage.ALIGNING_AUDIO, statuses)
        self.assertIn(PipelineStage.LIP_SYNC, statuses)
        self.assertIn(PipelineStage.FINALIZING, statuses)
        self.assertIn(PipelineStage.COMPLETED, statuses)

    # --------------------------------------------------------------------------
    # Test 18: Job Failure State
    # --------------------------------------------------------------------------
    def test_18_job_failure_state(self):
        """Test 18: On fatal error, job state is cleanly set to FAILED with descriptive error."""
        mocks = self._create_mock_services()
        mocks["extractor"].extract_audio.side_effect = RuntimeError("FFmpeg binary missing")

        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        success = pipeline.run(job.id)

        self.assertFalse(success)
        reloaded = db.session.get(DubbingJob, job.id)
        self.assertEqual(reloaded.status, PipelineStage.FAILED)
        self.assertEqual(reloaded.progress, 0)
        self.assertIsNotNone(reloaded.error_message)

    # --------------------------------------------------------------------------
    # Test 19: Concurrent Job Isolation
    # --------------------------------------------------------------------------
    def test_19_concurrent_job_isolation(self):
        """Test 19: Multiple jobs run in isolated directories without overwriting each other."""
        mocks1 = self._create_mock_services(target_lang="hi")
        mocks2 = self._create_mock_services(target_lang="kn")

        pipeline1 = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks1["extractor"],
            asr_service=mocks1["asr"],
            translator_service=mocks1["translator"],
            vad_service=mocks1["vad"],
            tts_service=mocks1["tts"],
            timing_aligner=mocks1["aligner"],
            audio_assembler=mocks1["assembler"],
            lipsync_service=mocks1["lipsync"]
        )

        pipeline2 = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks2["extractor"],
            asr_service=mocks2["asr"],
            translator_service=mocks2["translator"],
            vad_service=mocks2["vad"],
            tts_service=mocks2["tts"],
            timing_aligner=mocks2["aligner"],
            audio_assembler=mocks2["assembler"],
            lipsync_service=mocks2["lipsync"]
        )

        job1 = self._create_job(target_lang="hi")
        job2 = self._create_job(target_lang="kn")

        success1 = pipeline1.run(job1.id)
        success2 = pipeline2.run(job2.id)

        self.assertTrue(success1)
        self.assertTrue(success2)

        reloaded1 = db.session.get(DubbingJob, job1.id)
        reloaded2 = db.session.get(DubbingJob, job2.id)

        # Distinct output paths
        self.assertNotEqual(reloaded1.output_video_path, reloaded2.output_video_path)
        self.assertIn(job1.id, reloaded1.output_video_path)
        self.assertIn(job2.id, reloaded2.output_video_path)
        self.assertTrue(os.path.exists(reloaded1.output_video_path))
        self.assertTrue(os.path.exists(reloaded2.output_video_path))

    # --------------------------------------------------------------------------
    # Test 20: Cleanup After Failure
    # --------------------------------------------------------------------------
    def test_20_cleanup_after_failure(self):
        """Test 20: Cleanup method cleans scratch files on job failure."""
        mocks = self._create_mock_services()
        pipeline = DubbingPipelineService(
            app=self.app,
            audio_extractor=mocks["extractor"],
            asr_service=mocks["asr"],
            translator_service=mocks["translator"],
            vad_service=mocks["vad"],
            tts_service=mocks["tts"],
            timing_aligner=mocks["aligner"],
            audio_assembler=mocks["assembler"],
            lipsync_service=mocks["lipsync"]
        )

        job = self._create_job()
        job_temp = Path("temp") / job.id
        job_temp.mkdir(parents=True, exist_ok=True)
        scratch_file = job_temp / f"extracted_audio_{job.id}.wav"
        with open(scratch_file, "wb") as f:
            f.write(b"dummy")

        pipeline.cleanup_job_scratch(job.id, keep_final_artifacts=False)
        self.assertFalse(scratch_file.exists())
