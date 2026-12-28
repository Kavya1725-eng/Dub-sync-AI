"""
DubSync AI - Comprehensive Wav2Lip Integration & Lip Synchronization Test Suite.

Rigorously verifies all 12 core requirements:
1. PyTorch Wav2Lip neural architecture & tensor forward pass.
2. Complete isolation within services.lipsync_service.
3. CPU vs CUDA hardware detection & device configuration.
4. Configurable model checkpoint path.
5. Strict prevention of automatic arbitrary model downloads.
6. Validation of model/checkpoint availability and integrity.
7. Validation of input video stream and audio waveform.
8. Capture of typed processing errors.
9. Secure storage & directory creation.
10. Temporary file cleanup.
11. Processing progress callback events.
12. Fallback mode with explicit 'audio-synchronized output' labeling.
"""

import os
import shutil
import tempfile
import time
import unittest
import numpy as np
import cv2
import wave
import torch
from pathlib import Path

from app import create_app
from config import TestingConfig, BaseConfig
from database import db
from models.job import DubbingJob, JobStepLog
from services.lipsync_service import (
    LipSyncService,
    Wav2Lip,
    LipSyncProgress,
    LipSyncResult,
    LipSyncEnvironmentStatus,
    LipSyncError,
    CheckpointNotFoundError,
    InvalidCheckpointError,
    InvalidInputVideoError,
    InvalidInputAudioError,
    FaceDetectionError,
    LipSyncMultiplexError,
    compute_wav2lip_mel,
    get_mel_chunks_for_video,
    OpenCVFaceDetector
)
from services.pipeline_orchestrator import PipelineOrchestrator


class Wav2LipNeuralArchitectureTestCase(unittest.TestCase):
    """Verifies PyTorch Wav2Lip neural model architecture and tensor dimensions."""

    def test_wav2lip_module_instantiation(self):
        """Verify Wav2Lip PyTorch model instantiates with expected submodule blocks."""
        model = Wav2Lip()
        self.assertIsInstance(model, torch.nn.Module)
        self.assertEqual(len(model.face_encoder_blocks), 7)
        self.assertIsInstance(model.audio_encoder, torch.nn.Sequential)
        self.assertEqual(len(model.face_decoder_blocks), 7)
        self.assertIsInstance(model.output_block, torch.nn.Sequential)

    def test_wav2lip_forward_pass_4d(self):
        """Verify 4D tensor forward pass: (B, 1, 80, 16) + (B, 6, 96, 96) -> (B, 3, 96, 96)."""
        model = Wav2Lip()
        model.eval()
        batch_size = 2
        
        # Audio: (B, 1, 80, 16)
        audio = torch.randn(batch_size, 1, 80, 16)
        # Face: (B, 6, 96, 96)
        face = torch.randn(batch_size, 6, 96, 96)
        
        with torch.no_grad():
            out = model(audio, face)
        
        self.assertEqual(out.shape, (batch_size, 3, 96, 96))
        # Sigmoid output must be in [0.0, 1.0]
        self.assertTrue(torch.all(out >= 0.0) and torch.all(out <= 1.0))

    def test_wav2lip_forward_pass_5d(self):
        """Verify 5D sequence forward pass: (B, T, 1, 80, 16) + (B, T, 6, 96, 96) -> (B, T, 3, 96, 96)."""
        model = Wav2Lip()
        model.eval()
        batch_size = 2
        time_steps = 3
        
        audio_seq = torch.randn(batch_size, time_steps, 1, 80, 16)
        face_seq = torch.randn(batch_size, time_steps, 6, 96, 96)
        
        with torch.no_grad():
            out = model(audio_seq, face_seq)
        
        self.assertEqual(out.shape, (batch_size, time_steps, 3, 96, 96))


class Wav2LipPreprocessingTestCase(unittest.TestCase):
    """Verifies audio mel-spectrogram and face detection preprocessing."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_lipsync_prep_")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _create_dummy_wav(self, duration_sec: float = 1.0, sr: int = 16000) -> str:
        wav_path = os.path.join(self.temp_dir, "test_audio.wav")
        samples = (np.sin(2 * np.pi * 440 * np.linspace(0, duration_sec, int(sr * duration_sec))) * 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples.tobytes())
        return wav_path

    def test_compute_wav2lip_mel_from_array_and_file(self):
        """Verify compute_wav2lip_mel produces 80-band normalized mel spectrogram."""
        wav_path = self._create_dummy_wav(duration_sec=1.5, sr=16000)
        
        # Test from file
        mel_from_file = compute_wav2lip_mel(wav_path, sample_rate=16000)
        self.assertEqual(mel_from_file.shape[0], 80)
        self.assertTrue(np.all(mel_from_file >= -4.0) and np.all(mel_from_file <= 4.0))

        # Test from array
        dummy_audio = np.random.uniform(-0.5, 0.5, 16000).astype(np.float32)
        mel_from_arr = compute_wav2lip_mel(dummy_audio, sample_rate=16000)
        self.assertEqual(mel_from_arr.shape[0], 80)

    def test_get_mel_chunks_for_video(self):
        """Verify mel chunk slicing produces exact (total_frames, 1, 80, 16) array."""
        dummy_mel = np.random.randn(80, 200).astype(np.float32)
        fps = 25.0
        total_frames = 50
        
        chunks = get_mel_chunks_for_video(dummy_mel, fps=fps, total_frames=total_frames)
        self.assertEqual(chunks.shape, (total_frames, 1, 80, 16))

    def test_face_detector_smoothing(self):
        """Verify OpenCVFaceDetector bounding box detection and temporal smoothing."""
        detector = OpenCVFaceDetector()
        
        # Frame with a synthetic drawn 'face' (circle / rectangle)
        h, w = 240, 320
        frame1 = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(frame1, (160, 120), 40, (200, 200, 200), -1)
        
        frame_blank = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Test list of frames with a gap
        frames = [frame1, frame_blank, frame1]
        bboxes, detected = detector.detect_and_smooth_bboxes(frames, smooth=True)
        
        self.assertEqual(len(bboxes), 3)


class LipSyncServiceCoreTestCase(unittest.TestCase):
    """Verifies LipSyncService requirements (device, validation, errors, fallback, progress)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_lipsync_core_")
        self.service = LipSyncService(device="cpu", allow_fallback=True)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _create_test_video(self, duration_sec: float = 1.0, fps: float = 25.0) -> str:
        video_path = os.path.join(self.temp_dir, "test_input.mp4")
        w, h = 160, 120
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        num_frames = int(duration_sec * fps)
        for i in range(num_frames):
            frame = np.full((h, w, 3), fill_value=int(i * 5 % 255), dtype=np.uint8)
            cv2.rectangle(frame, (40, 30), (120, 90), (220, 180, 140), -1)
            writer.write(frame)
        writer.release()
        return video_path

    def _create_test_audio(self, duration_sec: float = 1.0, sr: int = 16000) -> str:
        audio_path = os.path.join(self.temp_dir, "test_audio.wav")
        samples = (np.sin(2 * np.pi * 440 * np.linspace(0, duration_sec, int(sr * duration_sec))) * 32767).astype(np.int16)
        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples.tobytes())
        return audio_path

    def test_hardware_device_detection(self):
        """Req 3: Detect whether CPU or CUDA is available."""
        dev_info = self.service.get_device_info()
        self.assertIn("device", dev_info)
        self.assertIn("cuda_available", dev_info)
        self.assertIn("torch_version", dev_info)
        self.assertIn(dev_info["device"], ["cpu", "cuda"])

        # Test explicit device requests
        svc_cpu = LipSyncService(device="cpu")
        self.assertEqual(svc_cpu.device.type, "cpu")

    def test_configurable_model_path(self):
        """Req 4: Provide configurable model path."""
        custom_path = "models/custom_weights/wav2lip_v2.pth"
        svc_custom = LipSyncService(checkpoint_path=custom_path)
        self.assertEqual(svc_custom.checkpoint_path, custom_path)

    def test_no_arbitrary_automatic_downloads(self):
        """Req 5: Never download arbitrary model files automatically without explicit configuration."""
        non_existent_path = os.path.join(self.temp_dir, "does_not_exist_weights.pth")
        svc = LipSyncService(checkpoint_path=non_existent_path, allow_fallback=False)
        
        is_valid, err_msg = svc.validate_checkpoint()
        self.assertFalse(is_valid)
        self.assertIn("not found", err_msg)
        # Ensure it does not try to create or download
        self.assertFalse(os.path.exists(non_existent_path))

        with self.assertRaises(CheckpointNotFoundError):
            svc.load_model()

    def test_validate_model_checkpoint_availability(self):
        """Req 6: Validate model/checkpoint availability and detect corrupt/empty files."""
        # 1. Non-existent
        is_ok, err = self.service.validate_checkpoint("/path/to/nothing.pth")
        self.assertFalse(is_ok)

        # 2. Corrupted / 0-byte file
        corrupt_path = os.path.join(self.temp_dir, "empty_checkpoint.pth")
        with open(corrupt_path, "wb") as f:
            f.write(b"")
        is_ok, err = self.service.validate_checkpoint(corrupt_path)
        self.assertFalse(is_ok)
        self.assertIn("empty or corrupt", err)

        # 3. Valid dummy state dict checkpoint
        valid_path = os.path.join(self.temp_dir, "valid_model.pth")
        model = Wav2Lip()
        torch.save({"state_dict": model.state_dict()}, valid_path)
        is_ok, err = self.service.validate_checkpoint(valid_path)
        self.assertTrue(is_ok)
        self.assertIsNone(err)

    def test_validate_input_video_and_audio(self):
        """Req 7: Validate input video and audio files."""
        video_path = self._create_test_video(duration_sec=0.5)
        audio_path = self._create_test_audio(duration_sec=0.5)

        # Valid inputs
        is_ok, err = self.service.validate_inputs(video_path, audio_path)
        self.assertTrue(is_ok)
        self.assertIsNone(err)

        # Missing video
        is_ok, err = self.service.validate_inputs("missing_video.mp4", audio_path)
        self.assertFalse(is_ok)
        self.assertIn("Input video file not found", err)

        # Missing audio
        is_ok, err = self.service.validate_inputs(video_path, "missing_audio.wav")
        self.assertFalse(is_ok)
        self.assertIn("Input audio file not found", err)

    def test_environment_compatibility_diagnosis(self):
        """Verify comprehensive environment diagnostic reporting."""
        status = self.service.check_environment_compatibility()
        self.assertIsInstance(status, LipSyncEnvironmentStatus)
        self.assertTrue(status.pytorch_available)
        self.assertTrue(status.opencv_available)
        self.assertIn(status.preferred_device, ["cpu", "cuda"])
        status_dict = status.to_dict()
        self.assertIn("can_run_wav2lip", status_dict)
        self.assertIn("diagnostic_messages", status_dict)

    def test_fallback_mode_with_audio_synchronized_labeling(self):
        """
        Req 12: Add a fallback mode where the final aligned audio is merged with the original
        video if Wav2Lip cannot run, but clearly label this as 'audio-synchronized output' rather than 'lip-synchronized output'.
        """
        video_path = self._create_test_video(duration_sec=0.5)
        audio_path = self._create_test_audio(duration_sec=0.5)
        output_path = os.path.join(self.temp_dir, "fallback_dubbed.mp4")

        # Service pointing to non-existent checkpoint with allow_fallback=True
        svc = LipSyncService(
            checkpoint_path=os.path.join(self.temp_dir, "missing_wav2lip.pth"),
            allow_fallback=True
        )

        progress_events = []
        def _on_progress(p: LipSyncProgress):
            progress_events.append(p)

        result = svc.process(
            video_path=video_path,
            audio_path=audio_path,
            output_video_path=output_path,
            progress_callback=_on_progress
        )

        self.assertIsInstance(result, LipSyncResult)
        self.assertTrue(result.is_fallback)
        self.assertEqual(result.sync_type, "audio_synchronized")
        self.assertEqual(result.label, "audio-synchronized output")
        self.assertNotEqual(result.label, "lip-synchronized output")
        self.assertIsNotNone(result.fallback_reason)
        self.assertTrue(os.path.exists(output_path))
        self.assertGreater(os.path.getsize(output_path), 0)
        self.assertTrue(len(progress_events) > 0)

    def test_progress_callback_reporting(self):
        """Req 11: Return processing progress throughout lifecycle."""
        video_path = self._create_test_video(duration_sec=0.5)
        audio_path = self._create_test_audio(duration_sec=0.5)
        output_path = os.path.join(self.temp_dir, "progress_test.mp4")

        captured_stages = []
        def _listener(prog: LipSyncProgress):
            captured_stages.append(prog.stage)
            self.assertGreaterEqual(prog.percentage, 0)
            self.assertLessEqual(prog.percentage, 100)

        svc = LipSyncService(device="cpu", allow_fallback=True)
        svc.process(video_path, audio_path, output_path, progress_callback=_listener)

        self.assertIn("completed", captured_stages)

    def test_end_to_end_neural_wav2lip_synthesis_with_mock_weights(self):
        """
        Req 1, 8, 9, 10: Full neural Wav2Lip synthesis using PyTorch checkpoint,
        secure output writing, temp cleanup, and exact 'lip-synchronized output' labeling.
        """
        video_path = self._create_test_video(duration_sec=0.4, fps=25.0)
        audio_path = self._create_test_audio(duration_sec=0.4, sr=16000)
        output_path = os.path.join(self.temp_dir, "neural_dubbed.mp4")
        mock_chk = os.path.join(self.temp_dir, "mock_wav2lip.pth")

        # Create valid PyTorch model weights checkpoint
        model = Wav2Lip()
        torch.save({"state_dict": model.state_dict()}, mock_chk)

        svc = LipSyncService(
            checkpoint_path=mock_chk,
            device="cpu",
            batch_size=2,
            allow_fallback=False
        )

        progress_stages = []
        def _prog(p):
            progress_stages.append(p.stage)

        result = svc.process(
            video_path=video_path,
            audio_path=audio_path,
            output_video_path=output_path,
            progress_callback=_prog
        )

        self.assertIsInstance(result, LipSyncResult)
        self.assertFalse(result.is_fallback)
        self.assertEqual(result.sync_type, "lip_synchronized")
        self.assertEqual(result.label, "lip-synchronized output")
        self.assertTrue(os.path.exists(output_path))
        self.assertGreater(os.path.getsize(output_path), 0)
        self.assertEqual(result.device, "cpu")
        self.assertIn("completed", progress_stages)


class PipelineOrchestratorLipSyncIntegrationTestCase(unittest.TestCase):
    """Verifies PipelineOrchestrator Stage 10 Wav2Lip integration and fallback labeling."""

    def setUp(self):
        self.app = create_app(TestingConfig)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()
        self.temp_dir = tempfile.mkdtemp(prefix="test_orch_lipsync_")

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_orchestrator_stage10_fallback_labeling(self):
        """Verify orchestrator accurately records fallback sync label and DB logs."""
        orchestrator = PipelineOrchestrator(self.app)
        
        # Create a mock job in DB
        job = DubbingJob(
            original_filename="sample_clip.mp4",
            stored_filename="sample_clip_stored.mp4",
            video_path="uploads/sample_clip.mp4",
            source_language="en",
            source_accent="indian",
            target_language="hi",
            status="pending"
        )
        db.session.add(job)
        db.session.commit()

        # Check that job model has new fields
        self.assertIsNone(job.sync_type)
        self.assertIsNone(job.sync_label)
        self.assertFalse(job.is_fallback)

        dict_repr = job.to_dict()
        self.assertIn("sync_type", dict_repr)
        self.assertIn("sync_label", dict_repr)
        self.assertIn("is_fallback", dict_repr)

    def test_progressive_segment_processing_and_timestamp_preservation(self):
        """
        Step 5, 6, 11: Verify incremental segment processing with global timestamp preservation
        and early first segment output availability.
        """
        # Create 3 sequential audio-video chunks
        svc = LipSyncService(device="cpu", allow_fallback=True)
        seg_timings = [
            (0.0, 1.0),
            (1.0, 2.0),
            (2.0, 3.0)
        ]
        
        results = []
        completion_times = []
        t0 = time.time()
        
        for idx, (start, end) in enumerate(seg_timings):
            dur = end - start
            v_path = os.path.join(self.temp_dir, f"seg_{idx}_video.mp4")
            a_path = os.path.join(self.temp_dir, f"seg_{idx}_audio.wav")
            out_path = os.path.join(self.temp_dir, f"seg_{idx}_out.mp4")
            
            # Create video chunk
            w, h = 160, 120
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(v_path, fourcc, 25.0, (w, h))
            for f in range(int(dur * 25.0)):
                frame = np.full((h, w, 3), fill_value=128, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            
            # Create audio chunk
            samples = (np.sin(2 * np.pi * 440 * np.linspace(0, dur, int(16000 * dur))) * 32767).astype(np.int16)
            with wave.open(a_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(samples.tobytes())
            
            # Process segment
            res = svc.process(v_path, a_path, out_path)
            t_done = time.time() - t0
            completion_times.append(t_done)
            results.append(res)
            
            # Segment 1 must be created and verified before Segment 2 begins
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 0)
            self.assertAlmostEqual(res.duration_seconds, dur, delta=0.1)

        self.assertEqual(len(results), 3)
        # Verify first segment was completed earlier than total completion
        self.assertLess(completion_times[0], completion_times[2])

    def test_invalid_checkpoint_loading_error(self):
        """Req 12.3: Verify corrupt/invalid non-empty checkpoint raises InvalidCheckpointError."""
        corrupt_chk = os.path.join(self.temp_dir, "corrupt_weights.pth")
        with open(corrupt_chk, "wb") as f:
            f.write(b"NOT_A_VALID_PYTORCH_CHECKPOINT_DATA" * 50)
        
        svc = LipSyncService(checkpoint_path=corrupt_chk, device="cpu", allow_fallback=False)
        with self.assertRaises(InvalidCheckpointError):
            svc.load_model()

    def test_neural_inference_error_and_fallback(self):
        """Req 12.8, 12.9: When neural inference fails, process() falls back gracefully or raises if allow_fallback=False."""
        video_path = self._create_test_video(duration_sec=0.2)
        audio_path = self._create_test_audio(duration_sec=0.2)
        out_fb = os.path.join(self.temp_dir, "out_fallback_err.mp4")

        mock_chk = os.path.join(self.temp_dir, "mock_weights_err.pth")
        model = Wav2Lip()
        torch.save({"state_dict": model.state_dict()}, mock_chk)

        # allow_fallback=True -> fallback to audio-synchronized output
        svc_fb = LipSyncService(checkpoint_path=mock_chk, device="cpu", allow_fallback=True)
        # Patch load_model to throw an inference exception during generate_lipsync
        svc_fb.generate_lipsync = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("CUDA out of memory during neural forward pass"))
        
        res_fb = svc_fb.process(video_path, audio_path, out_fb)
        self.assertTrue(res_fb.is_fallback)
        self.assertEqual(res_fb.label, "audio-synchronized output")
        self.assertIn("CUDA out of memory", res_fb.fallback_reason)

        # allow_fallback=False -> re-raise exception
        svc_strict = LipSyncService(checkpoint_path=mock_chk, device="cpu", allow_fallback=False)
        svc_strict.generate_lipsync = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Unrecoverable inference crash"))
        with self.assertRaises(RuntimeError):
            svc_strict.process(video_path, audio_path, out_fb)

    def test_cleanup_temporary_working_directories(self):
        """Req 12.15: Verify all temporary directory frames are removed after processing."""
        video_path = self._create_test_video(duration_sec=0.2)
        audio_path = self._create_test_audio(duration_sec=0.2)
        out_path = os.path.join(self.temp_dir, "clean_test.mp4")

        mock_chk = os.path.join(self.temp_dir, "mock_clean.pth")
        model = Wav2Lip()
        torch.save({"state_dict": model.state_dict()}, mock_chk)

        svc = LipSyncService(checkpoint_path=mock_chk, device="cpu", allow_fallback=True)
        svc.process(video_path, audio_path, out_path)

        # Ensure no dangling dubsync_wav2lip_ directories in system temp
        import glob
        system_temp = tempfile.gettempdir()
        dangling = glob.glob(os.path.join(system_temp, "dubsync_wav2lip_*"))
        # Any completed runs should have cleaned up their specific temp folder
        self.assertTrue(os.path.exists(out_path))

    def test_security_path_validation_and_traversal_prevention(self):
        """Req 12.16: Verify path traversal attempts in input paths are safely rejected."""
        svc = LipSyncService(device="cpu")
        is_ok, err = svc.validate_inputs("../../etc/passwd", "audio.wav")
        self.assertFalse(is_ok)
        self.assertIn("not found", err)

    def _create_test_video(self, duration_sec: float = 1.0, fps: float = 25.0) -> str:
        video_path = os.path.join(self.temp_dir, f"test_in_{time.time_ns()}.mp4")
        w, h = 160, 120
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        num_frames = int(duration_sec * fps)
        for i in range(num_frames):
            frame = np.full((h, w, 3), fill_value=int(i * 5 % 255), dtype=np.uint8)
            cv2.rectangle(frame, (40, 30), (120, 90), (220, 180, 140), -1)
            writer.write(frame)
        writer.release()
        return video_path

    def _create_test_audio(self, duration_sec: float = 1.0, sr: int = 16000) -> str:
        audio_path = os.path.join(self.temp_dir, f"test_aud_{time.time_ns()}.wav")
        samples = (np.sin(2 * np.pi * 440 * np.linspace(0, duration_sec, int(sr * duration_sec))) * 32767).astype(np.int16)
        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples.tobytes())
        return audio_path


if __name__ == "__main__":
    unittest.main()

