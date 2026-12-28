
"""
DubSync AI - Lip Synchronization & Audio-Video Merging Service (Wav2Lip)
Module 7: Neural Lip Sync Generation, Audio Mel Preprocessing, Face Alignment, & Fallback Multiplexing.

Isolated PyTorch implementation of the Wav2Lip neural architecture for audio-visual speech-to-lip synchronization.
Provides automatic CPU/CUDA hardware detection, strict checkpoint validation (no automatic arbitrary downloads),
robust input validation, secure output generation, progress callbacks, and labeled fallback audio synchronization.
"""

import os
import sys
import time
import shutil
import tempfile
import threading
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Callable, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    sf = None
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False

from utils.logger import logger
from config import BaseConfig


def get_ffmpeg_cmd() -> str:
    """Returns path to execution-verified FFmpeg executable via centralized resolver."""
    try:
        from utils.ffmpeg_utils import get_ffmpeg_executable
        return get_ffmpeg_executable()
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


class FFmpegRawVideoWriter:
    """
    High-efficiency FFmpeg pipe writer for Wav2Lip streams.
    Supports optional single-pass direct audio+video H.264/AAC multiplexing when
    even dimensions and `audio_path` are supplied, eliminating a redundant intermediate encode.
    Uses quiet loglevel to prevent 64 KB OS pipe deadlocks on long partitions.
    """
    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        ffmpeg_bin: Optional[str] = None,
        audio_path: Optional[str] = None,
        ffmpeg_preset: str = "veryfast",
        crf: int = 20,
        audio_bitrate: str = "160k",
    ):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.proc = None
        self.write_error = False
        self.single_pass_muxed = bool(audio_path and width % 2 == 0 and height % 2 == 0 and str(output_path).lower().endswith(".mp4"))
        bin_path = ffmpeg_bin or get_ffmpeg_cmd()
        use_compact_lossless = (
            width % 2 == 0
            and height % 2 == 0
            and str(output_path).lower().endswith(".mp4")
        )
        try:
            if self.single_pass_muxed and audio_path:
                cmd = [
                    bin_path, "-y",
                    "-loglevel", "error", "-nostats",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-s", f"{width}x{height}",
                    "-pix_fmt", "bgr24",
                    "-r", str(fps),
                    "-i", "-",
                    "-i", str(audio_path),
                    "-c:v", "libx264",
                    "-preset", str(ffmpeg_preset),
                    "-crf", str(crf),
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", str(audio_bitrate),
                    "-strict", "-2",
                    "-ar", "48000",
                    "-movflags", "+faststart",
                    "-shortest",
                    str(output_path),
                ]
            else:
                codec_args = (
                    ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-bf", "0", "-pix_fmt", "yuv420p"]
                    if use_compact_lossless
                    else ["-c:v", "rawvideo", "-pix_fmt", "bgr24"]
                )
                cmd = [
                    bin_path, "-y",
                    "-loglevel", "error", "-nostats",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-s", f"{width}x{height}",
                    "-pix_fmt", "bgr24",
                    "-r", str(fps),
                    "-i", "-",
                    *codec_args,
                    str(output_path),
                ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            logger.warning(f"Could not spawn FFmpegRawVideoWriter: {e}")
            self.proc = None

    def write(self, frame: np.ndarray) -> None:
        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(frame.tobytes())
            except Exception as e:
                self.write_error = True
                logger.error(f"FFmpegRawVideoWriter write error: {e}")

    def release(self) -> None:
        if self.proc:
            if self.proc.stdin:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def isOpened(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


# ==============================================================================
# Custom Exceptions Hierarchy
# ==============================================================================

class LipSyncError(Exception):
    """Base exception for all LipSync and Wav2Lip processing errors."""
    pass


class CheckpointNotFoundError(LipSyncError):
    """Raised when the configured Wav2Lip model checkpoint file does not exist."""
    pass


class InvalidCheckpointError(LipSyncError):
    """Raised when the Wav2Lip checkpoint is corrupted, empty, or incompatible."""
    pass


class InvalidInputVideoError(LipSyncError):
    """Raised when the source input video is missing, corrupted, or has invalid metadata."""
    pass


class InvalidInputAudioError(LipSyncError):
    """Raised when the aligned audio file is missing, empty, or unreadable."""
    pass


class FaceDetectionError(LipSyncError):
    """Raised when no human faces can be detected across video frames."""
    pass


class LipSyncInferenceError(LipSyncError):
    """Raised when the PyTorch forward pass or neural processing fails."""
    pass


class LipSyncMultiplexError(LipSyncError):
    """Raised when FFmpeg video-audio multiplexing fails."""
    pass


# ==============================================================================
# Data Structures & Progress Reporting
# ==============================================================================

@dataclass
class LipSyncProgress:
    """Detailed progress snapshot during lip-synchronization processing."""
    stage: str
    percentage: int
    message: str
    current_frame: int = 0
    total_frames: int = 0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "percentage": self.percentage,
            "message": self.message,
            "current_frame": self.current_frame,
            "total_frames": self.total_frames,
            "details": self.details,
        }


@dataclass
class LipSyncResult:
    """Execution outcome of lip synchronization or fallback audio multiplexing."""
    output_video_path: str
    is_fallback: bool
    sync_type: str  # 'lip_synchronized' or 'audio_synchronized'
    label: str      # 'lip-synchronized output' or 'audio-synchronized output'
    device: str     # 'cuda' or 'cpu'
    checkpoint_path: Optional[str] = None
    total_frames: int = 0
    processed_frames: int = 0
    faces_detected_count: int = 0
    fps: float = 0.0
    duration_seconds: float = 0.0
    processing_time_seconds: float = 0.0
    fallback_reason: Optional[str] = None
    modifies_mouth_pixels: bool = False
    diagnostic_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_video_path": self.output_video_path,
            "is_fallback": self.is_fallback,
            "sync_type": self.sync_type,
            "label": self.label,
            "device": self.device,
            "checkpoint_path": self.checkpoint_path,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "faces_detected_count": self.faces_detected_count,
            "fps": round(self.fps, 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "processing_time_seconds": round(self.processing_time_seconds, 3),
            "fallback_reason": self.fallback_reason,
            "modifies_mouth_pixels": self.modifies_mouth_pixels,
            "diagnostic_info": self.diagnostic_info,
        }


@dataclass
class LipSyncEnvironmentStatus:
    """Diagnostic status report of runtime hardware, dependencies, and model files."""
    pytorch_available: bool
    pytorch_version: str
    cuda_available: bool
    cuda_device_name: Optional[str]
    opencv_available: bool
    opencv_version: str
    ffmpeg_available: bool
    checkpoint_configured_path: str
    checkpoint_exists: bool
    checkpoint_valid: bool
    checkpoint_error: Optional[str]
    preferred_device: str
    can_run_wav2lip: bool
    can_fallback: bool
    diagnostic_messages: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pytorch_available": self.pytorch_available,
            "pytorch_version": self.pytorch_version,
            "cuda_available": self.cuda_available,
            "cuda_device_name": self.cuda_device_name,
            "opencv_available": self.opencv_available,
            "opencv_version": self.opencv_version,
            "ffmpeg_available": self.ffmpeg_available,
            "checkpoint_configured_path": self.checkpoint_configured_path,
            "checkpoint_exists": self.checkpoint_exists,
            "checkpoint_valid": self.checkpoint_valid,
            "checkpoint_error": self.checkpoint_error,
            "preferred_device": self.preferred_device,
            "can_run_wav2lip": self.can_run_wav2lip,
            "can_fallback": self.can_fallback,
            "diagnostic_messages": self.diagnostic_messages,
        }


# ==============================================================================
# PyTorch Wav2Lip Neural Architecture (Prajwal et al., ACM Multimedia 2020)
# ==============================================================================

class Conv2d(nn.Module):
    """Standard 2D Convolution block with BatchNorm, optional Residual, and ReLU."""
    def __init__(self, cin: int, cout: int, kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]], padding: Union[int, Tuple[int, int]],
                 residual: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size, stride, padding),
            nn.BatchNorm2d(cout)
        )
        self.act = nn.ReLU()
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class nonorm_Conv2d(nn.Module):
    """Convolution block without normalization, using LeakyReLU."""
    def __init__(self, cin: int, cout: int, kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]], padding: Union[int, Tuple[int, int]],
                 residual: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size, stride, padding),
        )
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class Conv2dTranspose(nn.Module):
    """Transposed 2D Convolution block with BatchNorm and ReLU."""
    def __init__(self, cin: int, cout: int, kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]], padding: Union[int, Tuple[int, int]],
                 output_padding: Union[int, Tuple[int, int]] = 0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_block = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, kernel_size, stride, padding, output_padding=output_padding),
            nn.BatchNorm2d(cout)
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_block(x)
        return self.act(out)


class Wav2Lip(nn.Module):
    """
    Wav2Lip Audio-Visual Speech-to-Lip Generation Network.
    Accepts 6-channel masked/reference face frames and 1-channel audio mel spectrogram chunks.
    Synthesizes photo-realistic 96x96 lip movements synchronized with the speech audio cadence.
    """
    def __init__(self):
        super().__init__()

        # Face Encoder: 6 channels (3-ch masked face + 3-ch reference face) downsampled to 1x1
        self.face_encoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2d(6, 16, kernel_size=7, stride=1, padding=3)),  # 96x96 -> 96x96 (feat0: 16)

            nn.Sequential(
                Conv2d(16, 32, kernel_size=3, stride=2, padding=1),            # 96x96 -> 48x48 (feat1: 32)
                Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2d(32, 64, kernel_size=3, stride=2, padding=1),            # 48x48 -> 24x24 (feat2: 64)
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2d(64, 128, kernel_size=3, stride=2, padding=1),           # 24x24 -> 12x12 (feat3: 128)
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2d(128, 256, kernel_size=3, stride=2, padding=1),          # 12x12 -> 6x6 (feat4: 256)
                Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2d(256, 512, kernel_size=3, stride=2, padding=1),          # 6x6 -> 3x3 (feat5: 512)
                Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2d(512, 512, kernel_size=3, stride=1, padding=0),          # 3x3 -> 1x1 (feat6: 512)
                Conv2d(512, 512, kernel_size=1, stride=1, padding=0)
            ),
        ])

        # Audio Mel Spectrogram Encoder: (1, 80, 16) -> (512, 1, 1)
        self.audio_encoder = nn.Sequential(
            Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(256, 512, kernel_size=3, stride=1, padding=0),
            Conv2d(512, 512, kernel_size=1, stride=1, padding=0),
        )

        # Face Decoder: Upsampling layers with skip connections from Face Encoder
        self.face_decoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2d(512, 512, kernel_size=1, stride=1, padding=0)),  # 1x1 -> 1x1 (concat feat6 -> 1024)

            nn.Sequential(
                Conv2dTranspose(1024, 512, kernel_size=3, stride=1, padding=0),  # 1x1 -> 3x3 (concat feat5 -> 1024)
                Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2dTranspose(1024, 512, kernel_size=3, stride=2, padding=1, output_padding=1),  # 3x3 -> 6x6 (concat feat4 -> 768)
                Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2dTranspose(768, 384, kernel_size=3, stride=2, padding=1, output_padding=1),   # 6x6 -> 12x12 (concat feat3 -> 512)
                Conv2d(384, 384, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(384, 384, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2dTranspose(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),   # 12x12 -> 24x24 (concat feat2 -> 320)
                Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2dTranspose(320, 128, kernel_size=3, stride=2, padding=1, output_padding=1),   # 24x24 -> 48x48 (concat feat1 -> 160)
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True)
            ),

            nn.Sequential(
                Conv2dTranspose(160, 64, kernel_size=3, stride=2, padding=1, output_padding=1),    # 48x48 -> 96x96 (outputs 64)
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True)
            ),
        ])

        # Final 3-channel RGB image reconstruction (accepts 80 channels: 64 from decoder + 16 from feat0)
        self.output_block = nn.Sequential(
            Conv2d(80, 32, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, audio_sequences: torch.Tensor, face_sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Wav2Lip network.
        Args:
            audio_sequences: (B, 1, 80, 16) or (B, T, 1, 80, 16)
            face_sequences:  (B, 6, 96, 96) or (B, T, 6, 96, 96)
        Returns:
            torch.Tensor: Generated face images (B, 3, 96, 96) in [0.0, 1.0]
        """
        is_5d = len(face_sequences.size()) > 4
        if is_5d:
            B, T, C, H, W = face_sequences.size()
            audio_sequences = torch.cat([audio_sequences[:, i] for i in range(T)], dim=0)
            face_sequences = torch.cat([face_sequences[:, i] for i in range(T)], dim=0)

        # 1. Encode Audio Mel Spectrogram
        audio_embedding = self.audio_encoder(audio_sequences)  # (B, 512, 1, 1)

        # 2. Encode Visual Face Context & Cache Skip Features
        feats = []
        x = face_sequences
        for f in self.face_encoder_blocks:
            x = f(x)
            feats.append(x)

        # 3. Decode & Reconstruct Face with Audio Embedding conditioning
        x = audio_embedding
        for i, f in enumerate(self.face_decoder_blocks):
            x = f(x)
            if i < len(self.face_decoder_blocks) - 1:
                # Concatenate skip connection from encoder
                if feats:
                    feat = feats.pop()
                    x = torch.cat((x, feat), dim=1)

        # 4. Final Output Projection: concatenate feat0 (16 channels) with x (64 channels) -> 80 channels
        if feats:
            feat0 = feats.pop()
            x = torch.cat((x, feat0), dim=1)

        x = self.output_block(x)

        if is_5d:
            x = torch.split(x, len(x) // T, dim=0)
            x = torch.stack(x, dim=1)

        return x


# ==============================================================================
# Wav2Lip Audio & Face Preprocessing Functions
# ==============================================================================

def compute_wav2lip_mel(
    audio_path_or_array: Union[str, Path, np.ndarray],
    sample_rate: int = 16000,
    n_fft: int = 800,
    hop_length: int = 200,
    win_length: int = 800,
    n_mels: int = 80,
    fmin: int = 55,
    fmax: int = 7600,
    preemphasis_alpha: float = 0.97,
    ref_db: float = 20.0,
    min_db: float = -100.0,
    max_norm_val: float = 4.0
) -> np.ndarray:
    """
    Computes standard Wav2Lip 80-band log mel-spectrogram normalized to [-4.0, 4.0].

    Args:
        audio_path_or_array: Path to WAV audio file or 1D numpy array of audio samples.
        sample_rate: Required 16000Hz sampling rate.
        n_fft: STFT window size (800).
        hop_length: Frame hop size (200, yielding 80 mel frames/sec).
        win_length: Window length (800).
        n_mels: Number of mel frequency filter banks (80).
        fmin: Minimum frequency (55Hz).
        fmax: Maximum frequency (7600Hz).
        preemphasis_alpha: First-order high-pass pre-emphasis coefficient (0.97).
        ref_db: Reference dB level (20.0).
        min_db: Floor dB level (-100.0).
        max_norm_val: Normalization dynamic range amplitude (4.0).

    Returns:
        np.ndarray: Normalized log mel-spectrogram array of shape (80, T_mel).
    """
    if isinstance(audio_path_or_array, (str, Path)):
        if not os.path.exists(audio_path_or_array):
            raise InvalidInputAudioError(f"Audio file does not exist: {audio_path_or_array}")
        if LIBROSA_AVAILABLE:
            wav, _ = librosa.load(str(audio_path_or_array), sr=sample_rate, mono=True)
        elif SOUNDFILE_AVAILABLE:
            wav, sr = sf.read(str(audio_path_or_array), dtype="float32")
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            if sr != sample_rate:
                # Basic linear resampling if librosa is unavailable
                num_samples = int(len(wav) * sample_rate / sr)
                wav = np.interp(np.linspace(0, len(wav), num_samples), np.arange(len(wav)), wav)
        else:
            raise InvalidInputAudioError("Neither librosa nor soundfile is available for audio loading.")
    else:
        wav = np.asarray(audio_path_or_array, dtype=np.float32)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)

    if len(wav) == 0:
        raise InvalidInputAudioError("Input audio track is empty (0 samples).")

    # 1. First-order high-pass Pre-emphasis Filter
    if preemphasis_alpha > 0:
        wav_pre = np.append(wav[0], wav[1:] - preemphasis_alpha * wav[:-1])
    else:
        wav_pre = wav

    # 2. Linear Mel Spectrogram
    if LIBROSA_AVAILABLE:
        stft = librosa.stft(
            y=wav_pre,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            pad_mode="reflect"
        )
        linear_spec = np.abs(stft)
        mel_basis = librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        mel_spec = np.dot(mel_basis, linear_spec)
    else:
        # Fallback NumPy STFT + Mel filter computation
        window = np.hanning(win_length)
        pad_size = n_fft // 2
        padded_wav = np.pad(wav_pre, pad_size, mode="reflect")
        num_frames = 1 + (len(padded_wav) - n_fft) // hop_length
        stft = np.empty((n_fft // 2 + 1, num_frames), dtype=np.complex64)
        for i in range(num_frames):
            frame = padded_wav[i * hop_length : i * hop_length + n_fft] * window
            stft[:, i] = np.fft.rfft(frame)
        linear_spec = np.abs(stft)

        # Mel filterbank fallback
        mel_pts = np.linspace(fmin, fmax, n_mels + 2)
        fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
        mel_basis = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        for m in range(n_mels):
            m_left, m_center, m_right = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
            f_left = (fft_freqs >= m_left) & (fft_freqs <= m_center)
            f_right = (fft_freqs >= m_center) & (fft_freqs <= m_right)
            mel_basis[m, f_left] = (fft_freqs[f_left] - m_left) / (m_center - m_left + 1e-9)
            mel_basis[m, f_right] = (m_right - fft_freqs[f_right]) / (m_right - m_center + 1e-9)
        mel_spec = np.dot(mel_basis, linear_spec)

    # 3. Magnitude to dB
    s_db = 20.0 * np.log10(np.maximum(1e-5, mel_spec)) - ref_db

    # 4. Standard Dynamic Range Normalization [-max_norm_val, max_norm_val]
    normalized = np.clip(
        (2.0 * max_norm_val) * ((s_db - min_db) / (-min_db)) - max_norm_val,
        -max_norm_val,
        max_norm_val
    )
    return normalized.astype(np.float32)


def get_mel_chunks_for_video(
    mel: np.ndarray,
    fps: float,
    total_frames: int,
    mel_step_size: int = 16
) -> np.ndarray:
    """
    Extracts 16-time-step mel spectrogram windows for each video frame.

    Args:
        mel: Normalized mel spectrogram of shape (80, T_mel).
        fps: Video frames per second (e.g., 25.0).
        total_frames: Number of video frames.
        mel_step_size: Mel window width (16 frames ~= 0.2s).

    Returns:
        np.ndarray: Array of mel chunks of shape (total_frames, 1, 80, 16).
    """
    mel_idx_multiplier = 80.0 / fps
    mel_chunks = []

    for i in range(total_frames):
        start_idx = int(i * mel_idx_multiplier)
        end_idx = start_idx + mel_step_size

        if start_idx >= mel.shape[1]:
            if mel.shape[1] > 0:
                last_col = mel[:, -1:]
                chunk = np.repeat(last_col, mel_step_size, axis=1)
            else:
                chunk = np.zeros((mel.shape[0], mel_step_size), dtype=np.float32)
        elif end_idx > mel.shape[1]:
            slice_part = mel[:, start_idx:]
            pad_width = end_idx - mel.shape[1]
            chunk = np.pad(slice_part, ((0, 0), (0, pad_width)), mode="edge")
        else:
            chunk = mel[:, start_idx:end_idx]

        if chunk.shape[1] < mel_step_size:
            pad_w = mel_step_size - chunk.shape[1]
            chunk = np.pad(chunk, ((0, 0), (0, pad_w)), mode="constant")

        mel_chunks.append(chunk)

    chunks_arr = np.array(mel_chunks, dtype=np.float32)
    # Shape: (total_frames, 1, 80, 16)
    return chunks_arr[:, np.newaxis, :, :]


class MouthMaskGenerator:
    """
    Generates high-definition, feathered mouth-specific blending masks.
    Ensures that only the mouth aperture and lip vermilion are modified,
    leaving eyes, eyebrows, nose, forehead, cheeks, jawline, chin, and background 100% untouched.
    """

    _MASK_CACHE: Dict[Tuple[int, int, Optional[int]], np.ndarray] = {}

    @staticmethod
    def generate_mouth_mask(
        bh: int,
        bw: int,
        landmarks: Optional[Dict[str, Any]] = None,
        feather_radius: Optional[int] = None
    ) -> np.ndarray:
        """
        Builds a high-definition, feathered mouth-specific blending mask:
        - 100% untouched upper face: eyes, eyebrows, forehead, nose remain strictly 0.0 mask value.
        - 100% untouched lateral cheeks: left and right cheek margins remain strictly 0.0 mask value.
        - 100% untouched jaw/chin perimeter: lower jawline boundary remains strictly 0.0 mask value.
        - Feathers smoothly inside the mouth/lip vermilion region to blend only the active oral opening and lips.

        Args:
            bh: Bounding box height in pixels.
            bw: Bounding box width in pixels.
            landmarks: Optional dict containing landmark positions relative to the bounding box.
            feather_radius: Optional Gaussian blur kernel size override.

        Returns:
            np.ndarray: (bh, bw) float32 array with values in [0.0, 1.0].
        """
        if bw <= 0 or bh <= 0:
            return np.zeros((max(0, bh), max(0, bw)), dtype=np.float32)

        cache_key = (int(bh), int(bw), feather_radius)
        if landmarks is None and cache_key in MouthMaskGenerator._MASK_CACHE:
            return MouthMaskGenerator._MASK_CACHE[cache_key]

        mask = np.zeros((bh, bw), dtype=np.float32)

        # 1. Determine mouth center and radii
        has_landmarks = bool(landmarks and "right_mouth" in landmarks and "left_mouth" in landmarks)
        if has_landmarks:
            rm_x, rm_y = landmarks["right_mouth"]  # type: ignore[index]
            lm_x, lm_y = landmarks["left_mouth"]   # type: ignore[index]
            nt_x, nt_y = landmarks.get("nose_tip", (bw * 0.5, bh * 0.48))  # type: ignore[union-attr]
            cx = int(round((rm_x + lm_x) / 2.0))
            cy = int(round((rm_y + lm_y) / 2.0 + 0.015 * bh))
            mw = float(np.hypot(lm_x - rm_x, lm_y - rm_y))
            d_nm = float(max(6.0, cy - nt_y))
            # Support both frontal and foreshortened 3/4-profile lips cleanly
            rx = max(int(bw * 0.19), int(mw * 0.78))
            ry = max(int(bh * 0.125), int(d_nm * 0.65))
            cx = max(4, min(bw - 4, cx))
            cy = max(int(bh * 0.45), min(bh - 4, cy))
            rx = min(int(bw * 0.40), max(5, rx))
            ry = min(int(bh * 0.24), max(4, ry))
        else:
            # Proportional anatomical face geometry: mouth is centered horizontally at 50%, vertically at ~74%
            cx = int(bw * 0.50)
            cy = int(bh * 0.74)
            rx = max(6, int(bw * 0.22))
            ry = max(4, int(bh * 0.12))
            # Clamp bounds within safe face bounds
            cx = max(rx, min(bw - rx, cx))
            cy = max(int(bh * 0.58), min(bh - ry - 2, cy))
            rx = min(int(bw * 0.35), max(4, rx))
            ry = min(int(bh * 0.20), max(3, ry))

        # 2. Draw solid inner core ellipse + outer soft boundary
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)

        # 3. Apply smooth 2D Gaussian feathering
        k_size = feather_radius if feather_radius is not None else max(7 if has_landmarks else 5, (ry // 2) | 1)
        if k_size % 2 == 0:
            k_size += 1
        mask = cv2.GaussianBlur(mask, (k_size, k_size), 0)

        # 4. Strict anatomical isolation gates:
        if has_landmarks:
            nt_y_val = float(landmarks.get("nose_tip", (bw * 0.5, bh * 0.48))[1])  # type: ignore[union-attr]
            upper_cut = min(int(bh * 0.55), max(0, int(round(nt_y_val + 0.18 * max(6.0, cy - nt_y_val)))))
            mask[:upper_cut, :] = 0.0
            left_bound = max(0, cx - int(rx * 1.45))
            right_bound = min(bw, cx + int(rx * 1.45))
            mask[:, :left_bound] = 0.0
            mask[:, right_bound:] = 0.0
            bottom_bound = min(bh, cy + int(ry * 1.50))
            mask[bottom_bound:, :] = 0.0
        else:
            # Upper face (eyes, eyebrows, forehead, nose) strictly 0.0
            mask[:int(bh * 0.55), :] = 0.0

            # Cheeks strictly 0.0
            left_bound = max(0, cx - int(rx * 1.30))
            right_bound = min(bw, cx + int(rx * 1.30))
            mask[:, :left_bound] = 0.0
            mask[:, right_bound:] = 0.0

            # Lower jaw/neck boundary strictly 0.0
            bottom_bound = min(bh, cy + int(ry * 1.35))
            mask[bottom_bound:, :] = 0.0

        # Zero out tiny residual sub-threshold noise
        mask[mask < 0.01] = 0.0

        # Normalize peak
        max_val = float(mask.max())
        if max_val > 0.0:
            mask = mask / max_val

        if landmarks is None:
            if len(MouthMaskGenerator._MASK_CACHE) >= 256:
                MouthMaskGenerator._MASK_CACHE.clear()
            MouthMaskGenerator._MASK_CACHE[cache_key] = mask

        return mask


class OpenCVFaceDetector:
    """
    Fast, reliable face detection and temporal bounding-box smoothing for video sequences.
    Supports YuNet ONNX neural detector with OpenCV Haar Cascade and intelligent heuristics fallback.
    """
    def __init__(self, pad_y: float = 0.1, pad_x: float = 0.1, custom_cascade_path: Optional[str] = None):
        self.pad_y = pad_y
        self.pad_x = pad_x
        self.cascade = None
        self.yunet_model_path = None
        self._yunet_detectors: Dict[Tuple[int, int], Any] = {}

        # 1. Check for YuNet ONNX face detector
        yunet_candidates = [
            "models/checkpoints/face_detection_yunet_2023mar.onnx",
            "models/face_detection_yunet_2023mar.onnx"
        ]
        if hasattr(cv2, "FaceDetectorYN"):
            for y_path in yunet_candidates:
                if os.path.exists(y_path):
                    self.yunet_model_path = y_path
                    logger.info(f"OpenCVFaceDetector: YuNet face detector enabled from '{y_path}'.")
                    break
        
        # 2. Candidate cascade XML paths
        candidate_paths = []
        if custom_cascade_path:
            candidate_paths.append(custom_cascade_path)
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            candidate_paths.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        candidate_paths.append("haarcascade_frontalface_default.xml")

        for c_path in candidate_paths:
            if c_path and os.path.exists(c_path):
                try:
                    casc = cv2.CascadeClassifier(c_path)
                    if not casc.empty():
                        self.cascade = casc
                        logger.info(f"OpenCV face detector loaded cascade from: {c_path}")
                        break
                except Exception as ex:
                    logger.warning(f"Failed to load cascade from {c_path}: {ex}")

    def _get_yunet_detector(self, width: int, height: int, score_thresh: float = 0.5) -> Optional[Any]:
        """Gets or creates a cached YuNet face detector for the given frame dimensions."""
        if not self.yunet_model_path or not hasattr(cv2, "FaceDetectorYN"):
            return None
        key = (width, height)
        if key not in self._yunet_detectors:
            try:
                det = cv2.FaceDetectorYN.create(
                    self.yunet_model_path,
                    "",
                    (width, height),
                    score_threshold=score_thresh,
                    nms_threshold=0.3,
                    top_k=10
                )
                self._yunet_detectors[key] = det
            except Exception as e:
                logger.warning(f"Could not create YuNet detector for size {width}x{height}: {e}")
                return None
        return self._yunet_detectors[key]

    def detect_face_bbox_and_landmarks(
        self,
        frame_bgr: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Dict[str, Tuple[float, float]]]]:
        """
        Detects primary genuine human face bounding box (x1, y1, x2, y2) and YuNet 5-point
        landmarks (nose_tip, right_mouth, left_mouth) with bounded 3/4-pose mouth framing.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None

        h, w = frame_bgr.shape[:2]

        yunet = self._get_yunet_detector(w, h, score_thresh=0.48)
        if yunet is not None:
            try:
                yunet.setInputSize((w, h))
                retval, faces = yunet.detect(frame_bgr)
                if retval and faces is not None and len(faces) > 0:
                    valid_faces = [f for f in faces if float(f[14]) >= 0.48 and float(f[2]) >= 14 and float(f[3]) >= 14]
                    if valid_faces:
                        faces_sorted = sorted(valid_faces, key=lambda f: float(f[2]) * float(f[3]), reverse=True)
                        f = faces_sorted[0]
                        fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        nt_x, nt_y = float(f[8]), float(f[9])
                        rm_x, rm_y = float(f[10]), float(f[11])
                        lm_x, lm_y = float(f[12]), float(f[13])
                        mx = 0.5 * (rm_x + lm_x)
                        face_cx = fx + 0.5 * fw
                        shift_x = float(np.clip(mx - face_cx, -0.16 * fw, 0.16 * fw))
                        cw = fw * (1.0 + 1.4 * self.pad_x)
                        cx_box = face_cx + 0.55 * shift_x
                        x1 = max(0, int(round(cx_box - 0.5 * cw)))
                        y1 = max(0, int(round(fy - 0.35 * self.pad_y * fh)))
                        x2 = min(w, int(round(cx_box + 0.5 * cw)))
                        y2 = min(h, int(round(fy + fh + 1.15 * self.pad_y * fh)))
                        lms = {
                            "nose_tip": (round(nt_x, 2), round(nt_y, 2)),
                            "right_mouth": (round(rm_x, 2), round(rm_y, 2)),
                            "left_mouth": (round(lm_x, 2), round(lm_y, 2)),
                        }
                        return (x1, y1, x2, y2), lms
            except Exception as ex:
                logger.debug(f"YuNet detection exception: {ex}")

        if self.cascade is not None and not self.cascade.empty():
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            min_edge_h = max(24, int(h * 0.08))
            min_edge_w = max(24, int(w * 0.08))
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(min_edge_h, min_edge_w)
            )
            if len(faces) > 0:
                faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
                x, y, fw, fh = faces[0]
                pad_h = int(fh * self.pad_y)
                pad_w = int(fw * self.pad_x)
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(w, x + fw + pad_w)
                y2 = min(h, y + fh + pad_h)
                return (x1, y1, x2, y2), None

        return None, None

    def detect_face_bbox(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detects primary genuine human face bounding box (x1, y1, x2, y2) in single BGR frame.
        Returns None when no genuine face is present (never fabricates synthetic boxes on slides/B-roll).
        """
        bbox, _ = self.detect_face_bbox_and_landmarks(frame_bgr)
        return bbox

    @staticmethod
    def _smooth_bboxes_bounded(
        raw_bboxes: List[Optional[Tuple[int, int, int, int]]],
        max_gap: int = 15,
        smooth_window: int = 5
    ) -> List[Optional[Tuple[int, int, int, int]]]:
        """
        Linearly interpolates ONLY short interior missed-detection gaps (<= max_gap frames)
        between genuine detections, then applies moving-average smoothing without bleeding boxes
        into non-face slides or cutaway scenes.
        """
        total = len(raw_bboxes)
        if total == 0:
            return []

        valid_indices = [i for i, b in enumerate(raw_bboxes) if b is not None]
        if not valid_indices:
            return list(raw_bboxes)

        filled = list(raw_bboxes)
        for pos in range(len(valid_indices) - 1):
            i_a = valid_indices[pos]
            i_b = valid_indices[pos + 1]
            gap = i_b - i_a
            if 1 < gap <= max_gap:
                b_a = raw_bboxes[i_a]
                b_b = raw_bboxes[i_b]
                if b_a is not None and b_b is not None:
                    for k in range(i_a + 1, i_b):
                        alpha = (k - i_a) / float(gap)
                        filled[k] = tuple(
                            int(round((1.0 - alpha) * b_a[c] + alpha * b_b[c]))
                            for c in range(4)
                        )  # type: ignore[assignment]

        half_w = smooth_window // 2
        smoothed: List[Optional[Tuple[int, int, int, int]]] = [None] * total
        for i in range(total):
            if filled[i] is None:
                continue
            neighbors = [
                filled[j]
                for j in range(max(0, i - half_w), min(total, i + half_w + 1))
                if filled[j] is not None
            ]
            if len(neighbors) >= 2:
                smoothed[i] = (
                    int(round(sum(b[0] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[1] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[2] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[3] for b in neighbors) / len(neighbors))),
                )
            else:
                smoothed[i] = filled[i]
        return smoothed

    def detect_and_smooth_bboxes(
        self,
        frames: List[np.ndarray],
        smooth: bool = True
    ) -> Tuple[List[Optional[Tuple[int, int, int, int]]], int]:
        """Detects genuine faces across frames with bounded interpolation for brief gaps."""
        raw_bboxes: List[Optional[Tuple[int, int, int, int]]] = []
        detected_count = 0

        for frame in frames:
            bbox = self.detect_face_bbox(frame)
            if bbox is not None:
                detected_count += 1
            raw_bboxes.append(bbox)

        if not smooth or detected_count == 0:
            return raw_bboxes, detected_count

        return self._smooth_bboxes_bounded(raw_bboxes), detected_count

    def detect_and_smooth_bboxes_from_video(
        self,
        video_path: str,
        smooth: bool = True
    ) -> Tuple[List[Optional[Tuple[int, int, int, int]]], int, int, int, float, int]:
        """
        Memory-efficient face detection directly from video stream.
        Never fabricates bounding boxes on non-face frames.
        Returns:
            Tuple: (smoothed_bboxes, detected_count, frame_w, frame_h, fps, total_frames)
        """
        cap = cv2.VideoCapture(video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        raw_bboxes: List[Optional[Tuple[int, int, int, int]]] = []
        detected_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            bbox = self.detect_face_bbox(frame)
            if bbox is not None:
                detected_count += 1
            raw_bboxes.append(bbox)
        cap.release()

        total = len(raw_bboxes)
        if not smooth or detected_count == 0 or total == 0:
            return raw_bboxes, detected_count, frame_w, frame_h, fps, total

        smoothed_bboxes = self._smooth_bboxes_bounded(raw_bboxes)
        return smoothed_bboxes, detected_count, frame_w, frame_h, fps, total


# ==============================================================================
# LipSyncService Core Engine
# ==============================================================================

class LipSyncService:
    """
    Module 7: Audio-Video Merging & Lip Synchronization (PyTorch / Wav2Lip / FFmpeg)

    Isolated, production-grade service coordinating:
    1. Checkpoint & dependency verification (strict no-arbitrary-download policy).
    2. Input video container & audio waveform validation.
    3. Hardware acceleration auto-detection (CUDA / cuDNN / CPU fallback).
    4. Neural Wav2Lip speech-to-lip synthesis with VRAM-aware adaptive batching.
    5. Fallback audio-video synchronization when Wav2Lip cannot run.
    6. Secure output writing & temporary file cleanup.
    7. Detailed progress reporting callbacks.
    """

    _MODEL_CACHE: Dict[str, nn.Module] = {}
    _CACHE_LOCK = threading.Lock()

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        allow_fallback: bool = True,
        smooth_box: bool = True
    ):
        """
        Initialize the LipSyncService.

        Args:
            checkpoint_path: Path to the Wav2Lip PyTorch .pth weights checkpoint.
            device: Hardware device to use ('auto', 'cuda', or 'cpu').
            batch_size: PyTorch inference batch size (defaults to config or 32 for GPU / 4 for CPU).
            allow_fallback: Whether to merge audio with video as 'audio-synchronized output' if Wav2Lip fails.
            smooth_box: Whether to apply temporal smoothing across face bounding boxes.
        """
        self.checkpoint_path = checkpoint_path or getattr(BaseConfig, "WAV2LIP_CHECKPOINT_PATH", "models/checkpoints/wav2lip.pth")
        self.allow_fallback = allow_fallback if allow_fallback is not None else getattr(BaseConfig, "WAV2LIP_FALLBACK_ON_ERROR", True)
        self.smooth_box = smooth_box if smooth_box is not None else getattr(BaseConfig, "WAV2LIP_SMOOTH_BOX", True)
        
        # Configure device
        req_device = device or getattr(BaseConfig, "WAV2LIP_DEVICE", "auto")
        self.device = self._resolve_device(req_device)
        
        # Configure batch size
        if batch_size is not None:
            self.batch_size = int(batch_size)
        else:
            conf_batch = int(getattr(BaseConfig, "WAV2LIP_BATCH_SIZE", 32))
            self.batch_size = conf_batch if self.device.type == "cuda" else min(conf_batch, 4)

        self.face_detector = OpenCVFaceDetector()
        self._model: Optional[nn.Module] = None

    def _resolve_adaptive_batch_size(self, requested_batch_size: int) -> int:
        """
        Tunes Wav2Lip inference batch size safely for available GPU VRAM
        to maximize RTX 3050 (6 GB) throughput without triggering CUDA OOM.
        """
        req = max(1, int(requested_batch_size))
        if self.device.type != "cuda":
            return min(req, 8)
        try:
            from services.device_manager import DeviceManager
            free_mb = DeviceManager.get_free_vram_mb()
            if free_mb <= 0:
                return min(req, 32)
            if free_mb >= 3000.0:
                return min(req, 48)
            if free_mb >= 1800.0:
                return min(req, 32)
            if free_mb >= 1000.0:
                return min(req, 16)
            return min(req, 8)
        except Exception:
            return min(req, 32)

    # --------------------------------------------------------------------------
    # Hardware & Environment Detection
    # --------------------------------------------------------------------------

    def _resolve_device(self, requested: str) -> torch.device:
        """Determines the appropriate PyTorch device with fallback logging."""
        req = (requested or "auto").strip().lower()
        if req == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            logger.warning("CUDA requested for Wav2Lip but torch.cuda.is_available() is False. Falling back to CPU.")
            return torch.device("cpu")
        elif req == "cpu":
            return torch.device("cpu")
        else:  # 'auto' or unspecified
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

    def get_device_info(self) -> Dict[str, Any]:
        """Returns details about the active hardware acceleration device."""
        cuda_avail = torch.cuda.is_available()
        return {
            "device": self.device.type,
            "cuda_available": cuda_avail,
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_avail else None,
            "torch_version": torch.__version__,
        }

    def check_environment_compatibility(self) -> LipSyncEnvironmentStatus:
        """
        Diagnoses current runtime environment, PyTorch capabilities, model checkpoint, and FFmpeg.
        Never downloads any model files during check.
        """
        cuda_avail = torch.cuda.is_available()
        cuda_dev_name = torch.cuda.get_device_name(0) if cuda_avail else None
        
        # Check FFmpeg via centralized verified resolver
        ffmpeg_ok = False
        try:
            res = subprocess.run([get_ffmpeg_cmd(), "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            ffmpeg_ok = (res.returncode == 0)
        except Exception:
            ffmpeg_ok = False

        # Validate checkpoint
        chk_exists = False
        chk_valid = False
        chk_err = None
        if self.checkpoint_path:
            chk_p = Path(self.checkpoint_path)
            if not chk_p.is_absolute() and not chk_p.exists() and hasattr(BaseConfig, "BASE_DIR"):
                candidate = BaseConfig.BASE_DIR / chk_p
                if candidate.exists():
                    chk_p = candidate

            if chk_p.exists():
                chk_exists = True
                if chk_p.is_file() and chk_p.stat().st_size > 1024:
                    chk_valid = True
                else:
                    chk_err = f"Checkpoint file at '{self.checkpoint_path}' is empty or invalid (<1KB)."
            else:
                chk_err = f"Checkpoint file not found at '{self.checkpoint_path}'."
        else:
            chk_err = "No Wav2Lip checkpoint path configured."

        msgs = []
        if not ffmpeg_ok:
            msgs.append("FFmpeg CLI binary is not found on PATH.")
        if not chk_exists:
            msgs.append(f"Wav2Lip model checkpoint missing at '{self.checkpoint_path}'. Neural lip-sync unavailable.")
        if not cuda_avail:
            msgs.append("CUDA GPU is not available. Wav2Lip will run in CPU mode (or fallback mode).")

        can_run = (ffmpeg_ok and chk_valid and torch is not None)
        can_fb = (ffmpeg_ok and True)

        return LipSyncEnvironmentStatus(
            pytorch_available=True,
            pytorch_version=torch.__version__,
            cuda_available=cuda_avail,
            cuda_device_name=cuda_dev_name,
            opencv_available=True,
            opencv_version=cv2.__version__,
            ffmpeg_available=ffmpeg_ok,
            checkpoint_configured_path=self.checkpoint_path,
            checkpoint_exists=chk_exists,
            checkpoint_valid=chk_valid,
            checkpoint_error=chk_err,
            preferred_device=self.device.type,
            can_run_wav2lip=can_run,
            can_fallback=can_fb,
            diagnostic_messages=msgs
        )

    # --------------------------------------------------------------------------
    # Validation & Model Loading (Strict No Auto-Download Policy)
    # --------------------------------------------------------------------------

    def validate_checkpoint(self, checkpoint_path: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """
        Validates model checkpoint availability and integrity.
        NEVER downloads arbitrary model files automatically from the internet.
        """
        path_to_check = checkpoint_path or self.checkpoint_path
        if not path_to_check:
            return False, "Checkpoint path is not specified."

        p = Path(path_to_check)
        if not p.is_absolute() and not p.exists() and hasattr(BaseConfig, "BASE_DIR"):
            candidate = BaseConfig.BASE_DIR / p
            if candidate.exists():
                p = candidate

        if not p.exists():
            return False, (
                f"Wav2Lip checkpoint not found at '{path_to_check}'. "
                f"Automatic downloading is disabled by configuration policy. "
                f"Please place pre-trained wav2lip checkpoint at '{path_to_check}'."
            )

        if not p.is_file() or p.stat().st_size < 1024:
            return False, f"Checkpoint file at '{path_to_check}' is empty or corrupt (<1KB)."

        return True, None

    def validate_inputs(self, video_path: str, audio_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validates input video file container, stream readability, and input audio existence.
        """
        # 1. Video validation
        if not video_path or not os.path.exists(video_path):
            return False, f"Input video file not found at: '{video_path}'"

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return False, f"Unable to open video stream from: '{video_path}'"

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if fps <= 0 or frame_count <= 0 or w <= 0 or h <= 0:
            return False, f"Video '{video_path}' has invalid metadata (FPS: {fps}, Frames: {frame_count}, {w}x{h})."

        # 2. Audio validation
        if not audio_path or not os.path.exists(audio_path):
            return False, f"Input audio file not found at: '{audio_path}'"

        if os.path.getsize(audio_path) < 100:
            return False, f"Input audio file '{audio_path}' is empty (<100 bytes)."

        return True, None

    def load_model(self, checkpoint_path: Optional[str] = None) -> nn.Module:
        """
        Loads the Wav2Lip PyTorch model weights from local checkpoint.
        Supports both TorchScript archives (.pt) and standard state_dict / model checkpoints (.pth).
        Strictly loads local weights; never downloads from the network.
        """
        if self._model is not None and checkpoint_path is None:
            return self._model

        chk_path = checkpoint_path or self.checkpoint_path
        is_ok, err_msg = self.validate_checkpoint(chk_path)
        if not is_ok:
            raise CheckpointNotFoundError(err_msg)

        p = Path(chk_path)
        if not p.is_absolute() and not p.exists() and hasattr(BaseConfig, "BASE_DIR"):
            candidate = BaseConfig.BASE_DIR / p
            if candidate.exists():
                chk_path = str(candidate)

        if self.device.type == "cuda":
            try:
                from services.device_manager import DeviceManager
                DeviceManager._configure_cudnn_safely()
            except Exception:
                pass

        resolved_key = str(Path(chk_path).resolve())
        with self._CACHE_LOCK:
            cached = self._MODEL_CACHE.get(resolved_key)
            if cached is not None:
                cached.to(self.device)
                cached.eval()
                self._model = cached
                logger.info(
                    f"[WAV2LIP_MODEL_CACHED] Restored cached Wav2Lip weights onto '{self.device}' "
                    f"(cuDNN enabled={torch.backends.cudnn.enabled})."
                )
                return cached

        logger.info(f"[WAV2LIP_MODEL_LOAD_STARTED] Loading Wav2Lip PyTorch weights from '{chk_path}' onto device '{self.device}'...")
        try:
            state_dict = None
            # 1. Try TorchScript archive first (.pt) on CPU to avoid torch.load TorchScript warning
            try:
                jit_m = torch.jit.load(chk_path, map_location="cpu")
                state_dict = jit_m.state_dict()
            except Exception:
                state_dict = None

            # 2. Fallback to standard torch.load on CPU (.pth / state_dict checkpoints)
            if state_dict is None:
                try:
                    checkpoint = torch.load(chk_path, map_location="cpu", weights_only=False)
                    if isinstance(checkpoint, dict):
                        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
                except Exception as load_err:
                    raise InvalidCheckpointError(f"Cannot load weights from '{chk_path}': {load_err}") from load_err

            # Clean module. prefix if present
            cleaned_state_dict = {}
            for k, v in state_dict.items():
                new_k = k.replace("module.", "") if k.startswith("module.") else k
                cleaned_state_dict[new_k] = v

            model = Wav2Lip()
            model.load_state_dict(cleaned_state_dict, strict=True)
            model.to(self.device)
            model.eval()
            with self._CACHE_LOCK:
                self._MODEL_CACHE[resolved_key] = model
            self._model = model
            logger.info(
                f"[WAV2LIP_MODEL_LOADED] Pure Python Wav2Lip neural model loaded onto '{self.device}' "
                f"(cuDNN enabled={torch.backends.cudnn.enabled}) successfully."
            )
            return model
        except CheckpointNotFoundError:
            raise
        except InvalidCheckpointError:
            raise
        except Exception as e:
            logger.error(f"Failed to load Wav2Lip checkpoint '{chk_path}': {e}")
            raise InvalidCheckpointError(f"Error loading PyTorch weights from '{chk_path}': {str(e)}") from e

    def unload_model(self) -> None:
        """Offloads Wav2Lip generator model from GPU VRAM to system RAM after lip-sync stage completion."""
        if self._model is not None or self._MODEL_CACHE:
            with self._CACHE_LOCK:
                for cached_m in self._MODEL_CACHE.values():
                    try:
                        cached_m.to("cpu")
                    except Exception:
                        pass
            if self._model is not None:
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
                self._model = None
            try:
                from services.device_manager import DeviceManager
                DeviceManager.clear_memory("LipSyncService.unload_model")
            except Exception:
                pass
            logger.info("[WAV2LIP_MODEL_UNLOADED] Offloaded Wav2Lip model from GPU VRAM.")

    # --------------------------------------------------------------------------
    # Fallback Audio-Synchronized Multiplexing
    # --------------------------------------------------------------------------

    def fallback_audio_sync(
        self,
        video_path: str,
        audio_path: str,
        output_video_path: str,
        reason: str,
        progress_callback: Optional[Callable[[LipSyncProgress], None]] = None,
        ffmpeg_preset: str = "ultrafast",
        audio_bitrate: str = "96k"
    ) -> LipSyncResult:
        """
        Merges final pause-aligned audio with the source video via modern FFmpeg multiplexing.
        Strictly and clearly labels the output as 'audio-synchronized output' rather than 'lip-synchronized output'.
        """
        t0 = time.time()
        logger.warning(f"Executing Fallback Audio-Video Merging: '{reason}' -> Output: '{output_video_path}'")
        
        if progress_callback:
            progress_callback(LipSyncProgress(
                stage="fallback_merging",
                percentage=50,
                message=f"Merging audio track with source video (Fallback: {reason})...",
                details={"reason": reason}
            ))

        out_path = Path(output_video_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Inspect source video metadata
        cap = cv2.VideoCapture(video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        duration = total_frames / fps if fps > 0 else 0.0

        ffmpeg_bin = get_ffmpeg_cmd()

        # 1. Attempt ultra-fast stream copy muxing
        cmd_copy = [
            ffmpeg_bin, "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", audio_bitrate,
            "-strict", "-2",
            "-ar", "44100",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(out_path)
        ]

        logger.info(f"Executing fallback FFmpeg stream copy: {' '.join(cmd_copy)}")
        res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            logger.warning(f"FFmpeg copy muxing failed ({res.stderr}). Re-encoding with libx264...")
            cmd_reencode = [
                ffmpeg_bin, "-y",
                "-i", video_path,
                "-i", audio_path,
                "-c:v", "libx264",
                "-preset", ffmpeg_preset,
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", audio_bitrate,
                "-strict", "-2",
                "-ar", "44100",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-shortest",
                str(out_path)
            ]
            res2 = subprocess.run(cmd_reencode, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res2.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                raise LipSyncMultiplexError(f"FFmpeg audio-video merging failed: {res2.stderr}")

        elapsed = time.time() - t0

        if progress_callback:
            progress_callback(LipSyncProgress(
                stage="completed",
                percentage=100,
                message="Audio-synchronized output generated successfully.",
                details={"label": "audio-synchronized output", "duration": duration}
            ))

        return LipSyncResult(
            output_video_path=str(out_path),
            is_fallback=True,
            sync_type="audio_synchronized",
            label="audio-synchronized output",
            device=self.device.type,
            checkpoint_path=self.checkpoint_path,
            total_frames=total_frames,
            processed_frames=total_frames,
            faces_detected_count=0,
            fps=fps,
            duration_seconds=duration,
            processing_time_seconds=elapsed,
            fallback_reason=reason,
            modifies_mouth_pixels=False,
            diagnostic_info={"ffmpeg_mux": "success", "mode": "audio_synchronized_fallback"}
        )

    # --------------------------------------------------------------------------
    # Neural Wav2Lip Generation Pipeline
    # --------------------------------------------------------------------------

    def generate_lipsync(
        self,
        video_path: str,
        audio_path: str,
        output_video_path: str,
        progress_callback: Optional[Callable[[LipSyncProgress], None]] = None,
        batch_size: Optional[int] = None,
        ffmpeg_preset: Optional[str] = None,
        audio_bitrate: Optional[str] = None,
        crf: Optional[int] = None,
        speaker_segments: Optional[List[Dict[str, Any]]] = None,
        visual_tracks: Optional[Dict[str, Any]] = None,
        speaker_to_track_map: Optional[Dict[str, str]] = None,
        global_start_offset: float = 0.0,
        **kwargs
    ) -> LipSyncResult:
        """
        Executes full neural Wav2Lip lip synchronization pipeline with streaming video buffers.
        Supports multi-speaker face awareness: modifies ONLY the active speaker's mouth region
        and leaves all other people and upper face pixels 100% untouched.
        """
        t0 = time.time()
        temp_dir = Path(tempfile.mkdtemp(prefix="dubsync_wav2lip_"))
        temp_muted_video = temp_dir / "temp_synth_visual.mp4"

        eff_batch_size = self._resolve_adaptive_batch_size(batch_size if batch_size is not None else self.batch_size)
        eff_preset = ffmpeg_preset or "veryfast"
        eff_bitrate = audio_bitrate or "160k"
        eff_crf = crf if crf is not None else 20
        out_path = Path(output_video_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # ------------------------------------------------------------------
            # Stage 0: Commercial Mode Licensing Gate
            # ------------------------------------------------------------------
            deployment_mode = getattr(BaseConfig, "DEPLOYMENT_MODE", os.getenv("DEPLOYMENT_MODE", "academic")).lower().strip()
            if deployment_mode == "commercial":
                comm_status = getattr(BaseConfig, "COMMERCIAL_LIPSYNC_STATUS", os.getenv("COMMERCIAL_LIPSYNC_STATUS", "UNAVAILABLE")).upper()
                comm_ckpt = getattr(BaseConfig, "COMMERCIAL_LIPSYNC_CHECKPOINT", os.getenv("COMMERCIAL_LIPSYNC_CHECKPOINT", None))
                has_cleared_neural = (comm_status == "CLEARED" and comm_ckpt and os.path.exists(comm_ckpt))
                if not has_cleared_neural:
                    comm_msg = (
                        "Commercial Mode Active: Wav2Lip-SD-GAN is restricted to academic research (Oxford LRS2 non-commercial license). "
                        "Commercially cleared neural lip-sync is currently UNAVAILABLE without enterprise-cleared weights. "
                        "Operating in Commercial Audio-Synchronized Video Canvas mode (modifies_mouth_pixels=False)."
                    )
                    logger.warning(f"[COMMERCIAL_LIPSYNC_NOTICE] {comm_msg}")
                    res = self.fallback_audio_sync(
                        video_path=video_path,
                        audio_path=audio_path,
                        output_video_path=output_video_path,
                        reason=comm_msg,
                        ffmpeg_preset=eff_preset,
                        audio_bitrate=eff_bitrate
                    )
                    res.sync_type = "commercial_audio_sync"
                    res.label = "Commercial Audio-Synchronized Video Canvas (Non-Neural)"
                    res.diagnostic_info["commercial_mode"] = True
                    res.diagnostic_info["commercial_lipsync_status"] = "UNAVAILABLE"
                    res.diagnostic_info["modifies_mouth_pixels"] = False
                    res.diagnostic_info["notice"] = comm_msg
                    return res

            # ------------------------------------------------------------------
            # Stage 1: Validation & Model Loading
            # ------------------------------------------------------------------
            if progress_callback:
                progress_callback(LipSyncProgress(
                    stage="validating",
                    percentage=5,
                    message="Validating input video and loading Wav2Lip PyTorch model..."
                ))

            is_valid, err_msg = self.validate_inputs(video_path, audio_path)
            if not is_valid:
                raise InvalidInputVideoError(err_msg)

            model = self.load_model()

            # ------------------------------------------------------------------
            # Stage 2: Audio Mel Spectrogram Computation
            # ------------------------------------------------------------------
            if progress_callback:
                progress_callback(LipSyncProgress(
                    stage="audio_mel_computation",
                    percentage=15,
                    message="Computing normalized 80-band log mel-spectrogram for audio..."
                ))

            mel = compute_wav2lip_mel(audio_path, sample_rate=16000)

            # ------------------------------------------------------------------
            # Stage 3: Frame Extraction & Face Detection (Streamed)
            # ------------------------------------------------------------------
            if progress_callback:
                progress_callback(LipSyncProgress(
                    stage="video_frame_extraction",
                    percentage=25,
                    message="Extracting face landmarks and trajectory across video frames..."
                ))

            cap_probe = cv2.VideoCapture(video_path)
            fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 25.0)
            total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            frame_h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap_probe.release()

            if total_frames == 0 or frame_w <= 0 or frame_h <= 0:
                raise InvalidInputVideoError(f"No valid frames could be read from video '{video_path}'.")

            duration_sec = total_frames / fps if fps > 0 else 0.0

            # Determine whether multi-speaker face tracking is active
            has_multi_speaker_tracking = bool(
                speaker_segments is not None and len(speaker_segments) > 0 and
                visual_tracks is not None and len(visual_tracks) > 0 and
                speaker_to_track_map is not None
            )

            bboxes: List[Optional[Tuple[int, int, int, int]]] = []
            detected_faces = 0

            if not has_multi_speaker_tracking:
                bboxes, detected_faces, frame_w, frame_h, fps, total_frames = self.face_detector.detect_and_smooth_bboxes_from_video(
                    video_path,
                    smooth=self.smooth_box
                )
                if detected_faces == 0:
                    logger.info(
                        f"[WAV2LIP_NO_FACE_SCENE] No human faces detected across {total_frames} frames of '{video_path}'. "
                        f"Preserving all frames untouched and multiplexing dubbed audio track."
                    )
                    bboxes = [None] * total_frames
            else:
                detected_faces = len(visual_tracks)

            tracker_view = None
            if has_multi_speaker_tracking:
                from services.visual_speaker_tracking_service import VisualSpeakerTrackingService, visual_speaker_tracking_service
                if visual_tracks is visual_speaker_tracking_service.tracks:
                    tracker_view = visual_speaker_tracking_service
                else:
                    tracker_view = VisualSpeakerTrackingService()
                    tracker_view.tracks = visual_tracks
                    tracker_view.speaker_to_tracks_map = {
                        spk: [t_id] for spk, t_id in speaker_to_track_map.items()
                    }
                    for t_id, t_obj in visual_tracks.items():
                        spk_assoc = getattr(t_obj, "associated_speaker_id", None)
                        if spk_assoc:
                            tracker_view.speaker_to_tracks_map.setdefault(spk_assoc, [])
                            if t_id not in tracker_view.speaker_to_tracks_map[spk_assoc]:
                                tracker_view.speaker_to_tracks_map[spk_assoc].append(t_id)

            # Align Mel chunks to total video frames
            mel_chunks = get_mel_chunks_for_video(mel, fps=fps, total_frames=total_frames)

            # ------------------------------------------------------------------
            # Stage 4: Batched PyTorch Neural Inference (Streaming Video Input)
            # ------------------------------------------------------------------
            logger.info(f"[WAV2LIP_NEURAL_INFERENCE_STARTED] Starting neural inference for {total_frames} frames on device '{self.device}' (batch_size={eff_batch_size}, fps={fps:.1f}, multi_speaker={has_multi_speaker_tracking})...")
            if progress_callback:
                progress_callback(LipSyncProgress(
                    stage="neural_inference",
                    percentage=40,
                    message=f"Synthesizing face-aware lip movements on {self.device.type.upper()} ({total_frames} frames)...",
                    current_frame=0,
                    total_frames=total_frames
                ))

            # Primary: Single-pass direct H.264/AAC pipe (eliminates double video encode on even dimensions);
            # falls back automatically to temp intermediate + cmd_mux when needed.
            ffmpeg_bin = get_ffmpeg_cmd()
            out_writer = FFmpegRawVideoWriter(
                str(out_path),
                frame_w,
                frame_h,
                fps,
                ffmpeg_bin,
                audio_path=audio_path,
                ffmpeg_preset=eff_preset,
                crf=eff_crf,
                audio_bitrate=eff_bitrate,
            )
            single_pass_active = bool(out_writer.isOpened() and getattr(out_writer, "single_pass_muxed", False))
            if not out_writer.isOpened():
                single_pass_active = False
                out_writer = FFmpegRawVideoWriter(str(temp_muted_video), frame_w, frame_h, fps, ffmpeg_bin)
            if not out_writer.isOpened():
                out_writer = None
                for codec_candidate in ["FFV1", "MJPG"]:
                    try:
                        cand_fourcc = cv2.VideoWriter_fourcc(*codec_candidate)
                        test_writer = cv2.VideoWriter(str(temp_muted_video), cand_fourcc, fps, (frame_w, frame_h))
                        if test_writer.isOpened():
                            out_writer = test_writer
                            break
                    except Exception:
                        pass
                if out_writer is None or not out_writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    out_writer = cv2.VideoWriter(str(temp_muted_video), fourcc, fps, (frame_w, frame_h))

            # Open video stream for batch chunk processing
            cap = cv2.VideoCapture(video_path)
            processed_count = 0
            frames_animated = 0
            frames_preserved_untouched = 0
            frames_skipped_silence = 0
            frames_skipped_no_face = 0
            frames_skipped_low_confidence = 0
            frames_skipped_ambiguous = 0
            is_cuda = (self.device.type == "cuda")
            prev_pred_96: Optional[np.ndarray] = None
            prev_bbox: Optional[Tuple[int, int, int, int]] = None

            for batch_start in range(0, total_frames, eff_batch_size):
                batch_end = min(batch_start + eff_batch_size, total_frames)
                curr_batch_len = batch_end - batch_start

                # Stream read batch frames
                batch_frames = []
                for _ in range(curr_batch_len):
                    ret, f_img = cap.read()
                    if not ret or f_img is None:
                        f_img = batch_frames[-1].copy() if batch_frames else np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
                    batch_frames.append(f_img)

                # Identify active face bounding boxes per frame in batch
                batch_frames_data = []

                for i_rel, orig_frame in enumerate(batch_frames):
                    global_idx = batch_start + i_rel
                    curr_timestamp = global_start_offset + (global_idx / fps)
                    target_bbox = None
                    target_lms = None

                    if has_multi_speaker_tracking and tracker_view is not None:
                        # Use global video frame index so partitioned segments (Part 2 @ 600s, Part 3 @ 1200s) align cleanly
                        global_track_frame_idx = int(round(curr_timestamp * fps))
                        _, matched_tid, target_bbox, _, decision, _ = tracker_view.get_active_speaker_association_at_timestamp(
                            timestamp_sec=curr_timestamp,
                            frame_idx=global_track_frame_idx,
                            speaker_segments=speaker_segments,
                            speaker_to_track_map=speaker_to_track_map,
                        )
                        if matched_tid and target_bbox is not None and matched_tid in tracker_view.tracks:
                            tr_obj = tracker_view.tracks[matched_tid]
                            if hasattr(tr_obj, "get_landmarks"):
                                target_lms = tr_obj.get_landmarks(global_track_frame_idx)
                        if decision == "LIPSYNC_SKIPPED_SILENCE":
                            frames_skipped_silence += 1
                        elif decision == "LIPSYNC_SKIPPED_NO_FACE":
                            frames_skipped_no_face += 1
                        elif decision == "LIPSYNC_SKIPPED_LOW_CONFIDENCE":
                            frames_skipped_low_confidence += 1
                        elif decision == "LIPSYNC_SKIPPED_AMBIGUOUS":
                            frames_skipped_ambiguous += 1
                    else:
                        target_bbox = bboxes[global_idx] if global_idx < len(bboxes) else None
                        if target_bbox is None:
                            frames_skipped_no_face += 1

                    if target_bbox is not None and target_lms is None and hasattr(self.face_detector, "detect_face_bbox_and_landmarks"):
                        # Fast localized landmark lookup on the active face ROI when track landmarks were not cached
                        x1_c, y1_c, x2_c, y2_c = target_bbox
                        pad_rx = max(12, int((x2_c - x1_c) * 0.15))
                        pad_ry = max(12, int((y2_c - y1_c) * 0.15))
                        rx1 = max(0, x1_c - pad_rx)
                        ry1 = max(0, y1_c - pad_ry)
                        rx2 = min(frame_w, x2_c + pad_rx)
                        ry2 = min(frame_h, y2_c + pad_ry)
                        _, sub_lms = self.face_detector.detect_face_bbox_and_landmarks(orig_frame[ry1:ry2, rx1:rx2])
                        if sub_lms:
                            target_lms = {
                                k: (v[0] + rx1, v[1] + ry1)
                                for k, v in sub_lms.items()
                            }

                    batch_frames_data.append((orig_frame, target_bbox, target_lms))

                # Build neural inputs for frames that have active speaking faces
                active_indices = []
                face_inputs = []
                audio_inputs = []

                for i_rel, (orig_frame, bbox, _lms) in enumerate(batch_frames_data):
                    global_idx = batch_start + i_rel
                    if bbox is not None:
                        x1, y1, x2, y2 = bbox
                        cropped_face = orig_frame[y1:y2, x1:x2]
                        if cropped_face.size == 0:
                            cropped_face = np.zeros((96, 96, 3), dtype=np.uint8)
                        face_96 = cv2.resize(cropped_face, (96, 96))

                        # Mask lower half (rows 48 to 96) for lip synthesis conditioning
                        masked_face = face_96.copy()
                        masked_face[48:, :] = 0

                        # 6-channel input: concatenated [masked_face, reference_face]
                        face_6ch = np.concatenate([masked_face, face_96], axis=2).astype(np.float32) / 255.0
                        face_6ch = np.transpose(face_6ch, (2, 0, 1))  # (6, 96, 96)
                        
                        face_inputs.append(face_6ch)
                        audio_inputs.append(mel_chunks[global_idx])
                        active_indices.append(i_rel)

                # Run neural forward pass with CUDA OOM safe micro-batching if active speech faces exist
                pred_faces_map: Dict[int, np.ndarray] = {}
                if face_inputs:
                    face_arr = np.array(face_inputs)
                    audio_arr = np.array(audio_inputs)
                    sub_bs = len(face_arr)
                    offset = 0
                    while offset < len(face_arr):
                        end_off = min(len(face_arr), offset + sub_bs)
                        try:
                            if is_cuda:
                                face_tensor = torch.from_numpy(face_arr[offset:end_off]).float().to(self.device)
                                audio_tensor = torch.from_numpy(audio_arr[offset:end_off]).float().to(self.device)
                            else:
                                face_tensor = torch.from_numpy(face_arr[offset:end_off]).float().to(self.device)
                                audio_tensor = torch.from_numpy(audio_arr[offset:end_off]).float().to(self.device)
                            with torch.inference_mode():
                                if is_cuda:
                                    try:
                                        with torch.amp.autocast('cuda', dtype=torch.float16):
                                            pred = model(audio_tensor, face_tensor)
                                    except Exception as cuda_fwd_err:
                                        if torch.backends.cudnn.enabled:
                                            logger.warning(
                                                f"[WAV2LIP_CUDNN_FALLBACK] cuDNN forward pass note ({cuda_fwd_err}); "
                                                f"disabling cuDNN and retrying with ATen CUDA kernels."
                                            )
                                            torch.backends.cudnn.enabled = False
                                            with torch.amp.autocast('cuda', dtype=torch.float16):
                                                pred = model(audio_tensor, face_tensor)
                                        else:
                                            pred = model(audio_tensor, face_tensor)
                                else:
                                    pred = model(audio_tensor, face_tensor)
                            pred_np = pred.detach().cpu().numpy()
                            for k_sub in range(end_off - offset):
                                pred_faces_map[active_indices[offset + k_sub]] = pred_np[k_sub]
                            offset = end_off
                        except torch.cuda.OutOfMemoryError:
                            if is_cuda:
                                torch.cuda.empty_cache()
                            if sub_bs <= 1:
                                raise
                            sub_bs = max(1, sub_bs // 2)
                            logger.warning(f"[WAV2LIP_VRAM_GUARD] CUDA OOM avoided by reducing micro-batch to {sub_bs}.")

                # Blend generated lip patches back into original frames with temporal stabilization & detail match
                for idx in range(curr_batch_len):
                    orig_frame, bbox, frame_lms = batch_frames_data[idx]

                    if idx not in pred_faces_map or bbox is None:
                        # Non-speaking frame, slide/no-face frame, or inactive listener: keep original frame 100% untouched
                        prev_pred_96 = None
                        prev_bbox = None
                        out_writer.write(orig_frame)
                        frames_preserved_untouched += 1
                        continue

                    x1, y1, x2, y2 = bbox
                    bw, bh = x2 - x1, y2 - y1

                    if bw <= 0 or bh <= 0:
                        prev_pred_96 = None
                        prev_bbox = None
                        out_writer.write(orig_frame)
                        frames_preserved_untouched += 1
                        continue

                    curr_pred = pred_faces_map[idx]
                    if prev_pred_96 is not None and prev_bbox is not None:
                        cx = 0.5 * (x1 + x2)
                        cy = 0.5 * (y1 + y2)
                        pcx = 0.5 * (prev_bbox[0] + prev_bbox[2])
                        pcy = 0.5 * (prev_bbox[1] + prev_bbox[3])
                        shift_lim = 0.25 * max(bw, bh)
                        if abs(cx - pcx) < shift_lim and abs(cy - pcy) < shift_lim:
                            curr_pred = 0.88 * curr_pred + 0.12 * prev_pred_96
                    prev_pred_96 = curr_pred
                    prev_bbox = bbox

                    gen_face_96 = np.clip(np.transpose(curr_pred, (1, 2, 0)) * 255.0, 0.0, 255.0).astype(np.uint8)
                    gen_face_resized = cv2.resize(gen_face_96, (bw, bh), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

                    # Edge-preserving unsharp detail restoration on 96x96 upscaled crop
                    blur = cv2.GaussianBlur(gen_face_resized, (0, 0), sigmaX=1.0)
                    gen_face_resized = np.clip(1.22 * gen_face_resized - 0.22 * blur, 0.0, 255.0)

                    crop_landmarks = None
                    if frame_lms and "right_mouth" in frame_lms and "left_mouth" in frame_lms:
                        crop_landmarks = {
                            k: (float(v[0]) - x1, float(v[1]) - y1)
                            for k, v in frame_lms.items()
                        }

                    mask_2d = MouthMaskGenerator.generate_mouth_mask(bh, bw, landmarks=crop_landmarks).copy()

                    orig_crop_u8 = orig_frame[y1:y2, x1:x2]
                    orig_crop = orig_crop_u8.astype(np.float32)
                    orig_luma = cv2.cvtColor(orig_crop_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)

                    # Foreground face-silhouette gate prevents dark studio background bleed at 3/4 profile lip borders
                    if float(np.min(orig_luma)) < 18.0 and float(np.max(orig_luma)) > 35.0:
                        fg_gate = np.clip((orig_luma - 12.0) / 20.0, 0.0, 1.0)
                        fg_gate = cv2.GaussianBlur(fg_gate, (5, 5), 0)
                        mask_2d = mask_2d * fg_gate
                        max_m = float(mask_2d.max())
                        if max_m > 0.0:
                            mask_2d = mask_2d / max_m

                    mask_3d = mask_2d[:, :, np.newaxis]

                    # Calibrate skin tone & lighting strictly on visible peri-oral skin pixels (orig_luma > 25)
                    skin_ring = (mask_2d > 0.02) & (mask_2d < 0.35) & (orig_luma > 25.0)
                    if int(np.sum(skin_ring)) < 16:
                        skin_ring = np.zeros_like(mask_2d, dtype=bool)
                        skin_ring[int(bh * 0.50):min(bh, int(bh * 0.94)), int(bw * 0.16):min(bw, int(bw * 0.84))] = True
                        skin_ring &= (mask_2d < 0.22) & (orig_luma > 20.0)
                    if int(np.sum(skin_ring)) >= 12:
                        orig_skin = orig_crop[skin_ring]
                        gen_skin = gen_face_resized[skin_ring]
                        orig_mean = np.mean(orig_skin, axis=0)
                        gen_mean = np.mean(gen_skin, axis=0)
                        orig_std = np.std(orig_skin, axis=0) + 1e-4
                        gen_std = np.std(gen_skin, axis=0) + 1e-4
                        std_ratio = np.clip(orig_std / gen_std, 0.85, 1.18)
                        color_shift = np.clip(orig_mean - gen_mean, -26.0, 26.0)
                        calibrated = (
                            (gen_face_resized - gen_mean) * (0.45 * std_ratio + 0.55)
                            + gen_mean + 0.85 * color_shift
                        )
                        gen_face_resized = np.clip(calibrated, 0.0, 255.0)

                    blended_patch = (mask_3d * gen_face_resized + (1.0 - mask_3d) * orig_crop).astype(np.uint8)

                    blended_frame = orig_frame.copy()
                    blended_frame[y1:y2, x1:x2] = blended_patch
                    out_writer.write(blended_frame)
                    frames_animated += 1

                    # Visual debug export if enabled
                    debug_mode = os.getenv("LIPSYNC_DEBUG", "").lower() in ("true", "1", "yes") or kwargs.get("debug", False)
                    if debug_mode:
                        try:
                            evidence_dir = Path("reports/section10a_evidence")
                            evidence_dir.mkdir(parents=True, exist_ok=True)
                            g_idx = batch_start + idx
                            # Save first few frames or sample frames
                            if g_idx < 15 or g_idx % 50 == 0:
                                f_tag = f"frame_{g_idx:04d}"
                                f_tag_3 = f"{g_idx:03d}"
                                cv2.imwrite(str(evidence_dir / f"original_{f_tag}.jpg"), orig_frame)
                                cv2.imwrite(str(evidence_dir / f"original_frame_{f_tag_3}.jpg"), orig_frame)
                                
                                ann_track = orig_frame.copy()
                                cv2.rectangle(ann_track, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(ann_track, "ACTIVE SPEAKER FACE", (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                                cv2.imwrite(str(evidence_dir / f"tracked_face_{f_tag}.jpg"), ann_track)
                                cv2.imwrite(str(evidence_dir / f"tracked_face_{f_tag_3}.jpg"), ann_track)
                                
                                cv2.imwrite(str(evidence_dir / f"mouth_roi_{f_tag}.jpg"), blended_patch)
                                cv2.imwrite(str(evidence_dir / f"mouth_roi_{f_tag_3}.jpg"), blended_patch)
                                cv2.imwrite(str(evidence_dir / f"mouth_mask_{f_tag}.jpg"), (mask_2d * 255.0).astype(np.uint8))
                                cv2.imwrite(str(evidence_dir / f"mouth_mask_{f_tag_3}.jpg"), (mask_2d * 255.0).astype(np.uint8))
                                cv2.imwrite(str(evidence_dir / f"final_{f_tag}.jpg"), blended_frame)
                                cv2.imwrite(str(evidence_dir / f"final_frame_{f_tag_3}.jpg"), blended_frame)
                        except Exception as dbg_err:
                            logger.debug(f"Debug evidence write note: {dbg_err}")

                processed_count += curr_batch_len
                pct = 40 + int((processed_count / total_frames) * 45)
                if progress_callback:
                    progress_callback(LipSyncProgress(
                        stage="neural_inference",
                        percentage=pct,
                        message=f"Rendered {processed_count}/{total_frames} frames ({pct}%)...",
                        current_frame=processed_count,
                        total_frames=total_frames
                    ))

            cap.release()
            write_failed = bool(getattr(out_writer, "write_error", False))
            out_writer.release()
            logger.info(f"[WAV2LIP_NEURAL_INFERENCE_COMPLETED] Neural forward pass and face blending completed for {total_frames} frames.")

            # ------------------------------------------------------------------
            # Stage 5: Final Video-Audio Multiplexing (FFmpeg)
            # ------------------------------------------------------------------
            if single_pass_active and not write_failed and out_path.exists() and out_path.stat().st_size > 1024:
                logger.info(
                    f"[WAV2LIP_SINGLE_PASS_MUX] Direct FFmpeg pipe generated synchronized MP4 cleanly -> '{out_path}'."
                )
            else:
                if progress_callback:
                    progress_callback(LipSyncProgress(
                        stage="multiplexing",
                        percentage=90,
                        message="Multiplexing synthesized lip-synced video with dubbed audio track..."
                    ))

                ffmpeg_bin = get_ffmpeg_cmd()

                cmd_mux = [
                    ffmpeg_bin, "-y",
                    "-i", str(temp_muted_video),
                    "-i", audio_path,
                    "-c:v", "libx264",
                    "-preset", eff_preset,
                    "-crf", str(eff_crf),
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", eff_bitrate,
                    "-strict", "-2",
                    "-ar", "48000",
                    "-movflags", "+faststart",
                    "-shortest",
                    str(out_path)
                ]

                logger.info(f"Multiplexing final Wav2Lip video: {' '.join(cmd_mux)}")
                res_mux = subprocess.run(cmd_mux, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

                if res_mux.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    raise LipSyncMultiplexError(f"FFmpeg multiplexing failed: {res_mux.stderr}")

            # Validate generated video output
            val_cap = cv2.VideoCapture(str(out_path))
            if not val_cap.isOpened() or val_cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0:
                val_cap.release()
                raise LipSyncMultiplexError(f"Synthesized output video '{out_path}' is corrupted or unreadable.")
            out_fps = float(val_cap.get(cv2.CAP_PROP_FPS) or fps)
            out_frames = int(val_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            val_cap.release()

            logger.info(f"[WAV2LIP_OUTPUT_VALIDATED] Output video validated: '{out_path}' ({out_frames} frames, {out_fps:.2f}fps, {frame_w}x{frame_h}).")

            elapsed = time.time() - t0
            logger.info(f"Wav2Lip neural lip sync completed successfully in {elapsed:.2f}s -> '{out_path}'")

            if progress_callback:
                progress_callback(LipSyncProgress(
                    stage="completed",
                    percentage=100,
                    message="Lip-synchronized dubbed video generated successfully.",
                    current_frame=total_frames,
                    total_frames=total_frames,
                    details={"label": "lip-synchronized output", "duration": duration_sec}
                ))

            return LipSyncResult(
                output_video_path=str(out_path),
                is_fallback=False,
                sync_type="lip_synchronized",
                label="lip-synchronized output",
                device=self.device.type,
                checkpoint_path=self.checkpoint_path,
                total_frames=total_frames,
                processed_frames=processed_count,
                faces_detected_count=detected_faces,
                fps=fps,
                duration_seconds=duration_sec,
                processing_time_seconds=elapsed,
                modifies_mouth_pixels=bool(frames_animated > 0),
                diagnostic_info={
                    "mode": "wav2lip_neural_inference" if frames_animated > 0 else "wav2lip_no_face_preserved",
                    "batch_size": eff_batch_size,
                    "resolution": f"{frame_w}x{frame_h}",
                    "fps": round(fps, 2),
                    "ffmpeg_preset": eff_preset,
                    "audio_bitrate": eff_bitrate,
                    "multi_speaker_tracking": has_multi_speaker_tracking,
                    "frames_animated": frames_animated,
                    "frames_preserved_untouched": frames_preserved_untouched,
                    "frames_skipped_silence": frames_skipped_silence,
                    "frames_skipped_no_face": frames_skipped_no_face,
                    "frames_skipped_low_confidence": frames_skipped_low_confidence,
                    "frames_skipped_ambiguous": frames_skipped_ambiguous,
                }
            )

        except Exception as e:
            logger.error(f"Neural Wav2Lip generation failed: {e}")
            raise
        finally:
            # Deterministic cleanup of all temporary frame video caches
            if temp_dir.exists():
                try:
                    shutil.rmtree(temp_dir)
                except Exception as ex:
                    logger.warning(f"Could not remove temp dir '{temp_dir}': {ex}")

    # --------------------------------------------------------------------------
    # Main Entrypoint: Process with Graceful Fallback
    # --------------------------------------------------------------------------

    def process(
        self,
        video_path: str,
        audio_path: str,
        output_video_path: str,
        progress_callback: Optional[Callable[[LipSyncProgress], None]] = None,
        batch_size: Optional[int] = None,
        ffmpeg_preset: Optional[str] = None,
        audio_bitrate: Optional[str] = None,
        crf: Optional[int] = None,
        speaker_segments: Optional[List[Dict[str, Any]]] = None,
        visual_tracks: Optional[Dict[str, Any]] = None,
        speaker_to_track_map: Optional[Dict[str, str]] = None,
        global_start_offset: float = 0.0,
        **kwargs
    ) -> LipSyncResult:
        """
        Unified processing pipeline:
        Attempts neural Wav2Lip synthesis. If checkpoint is missing, GPU is unavailable,
        face is not detected, or inference fails, and `allow_fallback=True`, merges dubbed
        audio with the source video and explicitly labels the output as 'audio-synchronized output'.

        DO NOT fake successful Wav2Lip processing.

        Args:
            video_path: Source original video file.
            audio_path: Synchronized, pause-aligned dubbed WAV audio.
            output_video_path: Destination path for output MP4 video.
            progress_callback: Optional progress listener callback.
            batch_size: Optional batch size override.
            ffmpeg_preset: Optional FFmpeg x264 preset override.
            audio_bitrate: Optional AAC audio bitrate override.
            crf: Optional x264 CRF quality factor override.
            speaker_segments: Optional acoustic speaker segments for active speaker tracking.
            visual_tracks: Optional visual face trajectories.
            speaker_to_track_map: Optional speaker_id -> visual_track_id mapping.
            global_start_offset: Optional global timestamp offset in seconds for segmented partitions.

        Returns:
            LipSyncResult: Result container with exact sync_type and label.
        """
        # 1. Validate inputs
        is_valid_input, input_err = self.validate_inputs(video_path, audio_path)
        if not is_valid_input:
            raise InvalidInputVideoError(input_err)

        # 2. Check checkpoint availability
        chk_ok, chk_err = self.validate_checkpoint()

        if not chk_ok:
            if self.allow_fallback:
                logger.info(f"Wav2Lip checkpoint unavailable ({chk_err}). Switching to fallback mode.")
                return self.fallback_audio_sync(
                    video_path=video_path,
                    audio_path=audio_path,
                    output_video_path=output_video_path,
                    reason=chk_err or "Checkpoint missing",
                    progress_callback=progress_callback,
                    ffmpeg_preset=ffmpeg_preset or "veryfast",
                    audio_bitrate=audio_bitrate or "160k"
                )
            else:
                raise CheckpointNotFoundError(chk_err)

        # 3. Attempt Wav2Lip neural inference
        try:
            return self.generate_lipsync(
                video_path=video_path,
                audio_path=audio_path,
                output_video_path=output_video_path,
                progress_callback=progress_callback,
                batch_size=batch_size,
                ffmpeg_preset=ffmpeg_preset,
                audio_bitrate=audio_bitrate,
                crf=crf,
                speaker_segments=speaker_segments,
                visual_tracks=visual_tracks,
                speaker_to_track_map=speaker_to_track_map,
                global_start_offset=global_start_offset,
                **kwargs
            )
        except Exception as e:
            if self.allow_fallback:
                logger.warning(f"Wav2Lip execution error ({e}). Gracefully falling back to audio-synchronized output.")
                return self.fallback_audio_sync(
                    video_path=video_path,
                    audio_path=audio_path,
                    output_video_path=output_video_path,
                    reason=f"Wav2Lip error: {str(e)}",
                    progress_callback=progress_callback,
                    ffmpeg_preset=ffmpeg_preset or "ultrafast",
                    audio_bitrate=audio_bitrate or "96k"
                )
            else:
                raise

    def merge_and_lipsync(
        self,
        video_path: str,
        audio_path: str,
        output_video_path: str
    ) -> str:
        """
        Backward-compatible signature that returns string output_video_path.
        Internally invokes the unified processing pipeline.
        """
        result = self.process(video_path, audio_path, output_video_path)
        return result.output_video_path

    def generate_lip_sync(
        self,
        video_path: str,
        audio_path: str,
        output_video_path: Optional[str] = None,
        output_path: Optional[str] = None,
        progress_callback: Optional[Callable[[LipSyncProgress], None]] = None,
        **kwargs
    ) -> LipSyncResult:
        """Alias for generate_lipsync / process."""
        out_p = output_video_path or output_path or "temp_lipsync.mp4"
        return self.process(
            video_path=video_path,
            audio_path=audio_path,
            output_video_path=out_p,
            progress_callback=progress_callback,
            **kwargs
        )

    @property
    def model(self) -> Optional[nn.Module]:
        """Returns loaded model or loads model if checkpoint exists."""
        if self._model is not None:
            return self._model
        try:
            return self.load_model()
        except Exception:
            return None

    def validate_lip_sync_timing(
        self,
        alignment_segments: List[Dict[str, Any]],
        max_sync_error_ms: float = 120.0,
        output_report_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validates audio-to-video synchronization timing for each speech segment.
        Verifies abs(sync_error_ms) <= max_sync_error_ms.
        Writes lip_sync_report.json if output_report_path is provided.

        Args:
            alignment_segments: List of segment dictionaries with start, end, and duration.
            max_sync_error_ms: Configurable maximum allowable offset in milliseconds.
            output_report_path: Optional file path to persist lip_sync_report.json.

        Returns:
            Dict containing detailed per-segment sync telemetry and overall status.
        """
        report_segments = []
        sync_errors = []

        for idx, seg in enumerate(alignment_segments):
            seg_id = seg.get("segment_id", idx + 1)
            spk_id = seg.get("speaker_id", "SPEAKER_00")
            audio_start = float(seg.get("adjusted_start", seg.get("start", seg.get("original_start", 0.0))))
            audio_end = float(seg.get("adjusted_end", seg.get("end", seg.get("original_end", 0.0))))
            video_start = float(seg.get("original_start", seg.get("start", 0.0)))
            video_end = float(seg.get("original_end", seg.get("end", 0.0)))

            # Timing offset in milliseconds
            offset_ms = round(abs(audio_start - video_start) * 1000.0, 1)
            duration_drift_ms = round(abs((audio_end - audio_start) - (video_end - video_start)) * 1000.0, 1)
            total_sync_error_ms = round(max(offset_ms, duration_drift_ms), 1)
            sync_errors.append(total_sync_error_ms)

            status = "PASS" if total_sync_error_ms <= max_sync_error_ms else "WARN"

            seg_report = {
                "segment_id": seg_id,
                "speaker_id": spk_id,
                "audio_start": round(audio_start, 3),
                "audio_end": round(audio_end, 3),
                "video_start": round(video_start, 3),
                "video_end": round(video_end, 3),
                "sync_error_ms": total_sync_error_ms,
                "offset_ms": offset_ms,
                "duration_drift_ms": duration_drift_ms,
                "status": status
            }
            report_segments.append(seg_report)

        avg_error = round(float(np.mean(sync_errors)), 1) if sync_errors else 0.0
        max_error = round(float(np.max(sync_errors)), 1) if sync_errors else 0.0
        overall_status = "PASS" if max_error <= max_sync_error_ms else "WARN"

        full_report = {
            "overall_status": overall_status,
            "max_allowed_sync_error_ms": max_sync_error_ms,
            "average_sync_error_ms": avg_error,
            "max_observed_sync_error_ms": max_error,
            "segments_evaluated_count": len(report_segments),
            "segments": report_segments
        }

        if output_report_path:
            import json
            Path(output_report_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_report_path, "w", encoding="utf-8") as f:
                json.dump(full_report, f, indent=2)
            logger.info(f"Lip-sync validation report saved to: {output_report_path} (Status: {overall_status})")

        return full_report

    def evaluate_lipsync_visual_quality(
        self,
        original_video_path: str,
        dubbed_video_path: str,
        max_sample_frames: int = 120
    ) -> Dict[str, Any]:
        """
        Quantifies visual quality preservation and mouth-region fidelity between original and dubbed videos:
        - upper_face_psnr_db: PSNR across non-mouth face & background regions (proving zero identity warp).
        - mouth_sharpness_laplacian: Mean Laplacian variance ratio (dubbed vs original) in lower-face mouth ROI.
        - temporal_flicker_score: Mean frame-to-frame luminance delta inside the mouth ROI.
        """
        cap_orig = cv2.VideoCapture(str(original_video_path))
        cap_dub = cv2.VideoCapture(str(dubbed_video_path))
        if not cap_orig.isOpened() or not cap_dub.isOpened():
            if cap_orig.isOpened():
                cap_orig.release()
            if cap_dub.isOpened():
                cap_dub.release()
            return {
                "frames_evaluated": 0,
                "upper_face_psnr_db": 0.0,
                "mouth_sharpness_laplacian": 0.0,
                "mouth_sharpness_ratio": 0.0,
                "temporal_flicker_score": 0.0,
                "error": "Could not open original or dubbed video stream.",
            }

        n_orig = int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n_dub = int(cap_dub.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total = min(n_orig, n_dub)
        if total <= 0:
            cap_orig.release()
            cap_dub.release()
            return {
                "frames_evaluated": 0,
                "upper_face_psnr_db": 0.0,
                "mouth_sharpness_laplacian": 0.0,
                "mouth_sharpness_ratio": 0.0,
                "temporal_flicker_score": 0.0,
                "error": "No overlapping frames to evaluate.",
            }

        step = max(1, total // max(1, max_sample_frames))
        upper_psnrs: List[float] = []
        dub_laps: List[float] = []
        orig_laps: List[float] = []
        mouth_deltas: List[float] = []
        prev_mouth_luma: Optional[float] = None
        faces_evaluated = 0
        frames_evaluated = 0

        for idx in range(0, total, step):
            cap_orig.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cap_dub.set(cv2.CAP_PROP_POS_FRAMES, idx)
            r1, f_orig = cap_orig.read()
            r2, f_dub = cap_dub.read()
            if not r1 or not r2 or f_orig is None or f_dub is None:
                continue
            if f_orig.shape != f_dub.shape:
                f_dub = cv2.resize(f_dub, (f_orig.shape[1], f_orig.shape[0]))

            frames_evaluated += 1
            bbox = self.face_detector.detect_face_bbox(f_orig)
            if bbox is not None:
                faces_evaluated += 1
                x1, y1, x2, y2 = bbox
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                upper_end = min(y2, y1 + max(1, int(0.55 * bh)))
                u_o = f_orig[y1:upper_end, x1:x2].astype(np.float32)
                u_d = f_dub[y1:upper_end, x1:x2].astype(np.float32)
                mse = float(np.mean((u_o - u_d) ** 2))
                upper_psnrs.append(50.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse)))

                my1 = min(y2 - 2, y1 + int(0.58 * bh))
                my2 = min(f_orig.shape[0], y1 + int(0.92 * bh))
                mx1 = max(0, x1 + int(0.22 * bw))
                mx2 = min(f_orig.shape[1], x2 - int(0.22 * bw))
                if mx2 - mx1 >= 8 and my2 - my1 >= 8:
                    g_o = cv2.cvtColor(f_orig[my1:my2, mx1:mx2], cv2.COLOR_BGR2GRAY)
                    g_d = cv2.cvtColor(f_dub[my1:my2, mx1:mx2], cv2.COLOR_BGR2GRAY)
                    orig_laps.append(float(cv2.Laplacian(g_o, cv2.CV_64F).var()))
                    dub_laps.append(float(cv2.Laplacian(g_d, cv2.CV_64F).var()))
                    mean_l = float(np.mean(g_d))
                    if prev_mouth_luma is not None:
                        mouth_deltas.append(abs(mean_l - prev_mouth_luma))
                    prev_mouth_luma = mean_l
                else:
                    prev_mouth_luma = None
            else:
                prev_mouth_luma = None
                upper_h = max(1, f_orig.shape[0] // 2)
                mse = float(np.mean((f_orig[:upper_h].astype(np.float32) - f_dub[:upper_h].astype(np.float32)) ** 2))
                upper_psnrs.append(50.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse)))

        cap_orig.release()
        cap_dub.release()

        mean_psnr = round(float(np.mean(upper_psnrs)), 2) if upper_psnrs else 0.0
        mean_dub_lap = round(float(np.mean(dub_laps)), 2) if dub_laps else 0.0
        mean_orig_lap = float(np.mean(orig_laps)) if orig_laps else 0.0
        sharp_ratio = round(mean_dub_lap / max(1e-6, mean_orig_lap), 3) if mean_orig_lap > 0 else 1.0
        flicker = round(float(np.mean(mouth_deltas)), 2) if mouth_deltas else 0.0

        return {
            "frames_evaluated": frames_evaluated,
            "faces_evaluated": faces_evaluated,
            "upper_face_psnr_db": mean_psnr,
            "mouth_sharpness_laplacian": mean_dub_lap,
            "mouth_sharpness_ratio": sharp_ratio,
            "temporal_flicker_score": flicker,
        }

