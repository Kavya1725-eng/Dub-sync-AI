"""Input/output audio validation and -1.0 dBTP soft-knee true-peak limiting.

Guarantees:
- Rejects empty text, bad speaker references, NaN/Inf samples, empty waveforms,
  wrong sample rate/channels, clipping above ceiling, invalid durations, and
  truncated/incomplete WAV files.
- Soft-knee 4x-oversampled true-peak limiter eliminates clipping while preserving
  dynamics and prosody (verified in Phases 2B–2F: 0% post-limiter clipping).
"""

from __future__ import annotations

import math
import os
import wave
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy.signal as sig
import soundfile as sf

from voice_engine.phase2g.config import (
    DEFAULT_CEILING_DBTP,
    DEFAULT_TARGET_DBFS,
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
)
from voice_engine.phase2g.exceptions import (
    AudioValidationError,
    InvalidInputTextError,
    ReferenceAudioError,
)


def validate_text_input(text: str, field_name: str = "text") -> str:
    """Validate that input or reference text is a non-empty string with printable content."""
    if not isinstance(text, str):
        raise InvalidInputTextError(f"{field_name} must be a string, got {type(text).__name__}.")
    cleaned = text.strip()
    if not cleaned:
        raise InvalidInputTextError(f"{field_name} cannot be empty or whitespace-only.")
    if "\x00" in cleaned:
        raise InvalidInputTextError(f"{field_name} contains invalid NUL characters.")
    return cleaned


def validate_reference_wav(path: str | Path, *, min_duration_s: float = 0.5, max_duration_s: float = 30.0) -> Dict[str, Any]:
    """Validate speaker reference WAV file exists, is readable, non-empty, finite, and sane."""
    p = Path(path)
    if not path or not p.exists():
        raise ReferenceAudioError(f"Speaker reference audio not found: {p}")
    if not p.is_file() or p.stat().st_size <= 44:
        raise ReferenceAudioError(f"Speaker reference audio is empty or invalid: {p}")
    try:
        info = sf.info(str(p))
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ReferenceAudioError(f"Failed to read speaker reference audio '{p}': {exc}") from exc

    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        raise ReferenceAudioError(f"Speaker reference audio has zero samples: {p}")
    if not np.all(np.isfinite(arr)):
        raise ReferenceAudioError(f"Speaker reference audio contains NaN or Inf samples: {p}")
    dur = float(info.duration)
    if dur < min_duration_s or dur > max_duration_s:
        raise ReferenceAudioError(
            f"Speaker reference duration {dur:.3f}s outside valid range [{min_duration_s}, {max_duration_s}]s: {p}"
        )
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        raise ReferenceAudioError(f"Speaker reference audio is effectively silent (peak={peak:.6f}): {p}")
    return {
        "path": str(p.resolve()),
        "sample_rate": int(sr),
        "channels": int(info.channels),
        "duration_s": round(dur, 4),
        "peak": round(peak, 5),
        "file_bytes": int(p.stat().st_size),
    }


def true_peak_dbtp(x: np.ndarray) -> float:
    """Measure 4x-oversampled approximate true peak in dBTP."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Cannot compute true peak: waveform contains NaN or Inf samples.")
    up = sig.resample_poly(arr, up=4, down=1)
    return round(20.0 * math.log10(max(float(np.max(np.abs(up))), 1e-9)), 2)


def validate_waveform(
    x: np.ndarray,
    sr: int,
    *,
    expected_sr: int = TARGET_SAMPLE_RATE,
    expected_channels: int = TARGET_CHANNELS,
    min_duration_s: float = 0.05,
    max_duration_s: float = 60.0,
    ceiling_dbtp: float | None = None,
) -> Dict[str, Any]:
    """Validate an in-memory generated waveform before/after limiting."""
    if not isinstance(x, np.ndarray):
        x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        raise AudioValidationError("Generated waveform is empty (0 samples).")
    if np.isnan(x).any() or np.isinf(x).any():
        bad_nan = int(np.isnan(x).sum())
        bad_inf = int(np.isinf(x).sum())
        raise AudioValidationError(f"Generated waveform contains non-finite samples (NaN={bad_nan}, Inf={bad_inf}).")
    if int(sr) != int(expected_sr):
        raise AudioValidationError(f"Invalid sample rate {sr} Hz (expected {expected_sr} Hz).")
    channels = 1 if x.ndim == 1 else int(x.shape[1])
    if channels != int(expected_channels):
        raise AudioValidationError(f"Invalid channel count {channels} (expected {expected_channels}).")

    n_samples = int(x.shape[0])
    dur_s = n_samples / float(sr)
    if not math.isfinite(dur_s) or dur_s < min_duration_s or dur_s > max_duration_s:
        raise AudioValidationError(
            f"Generated duration {dur_s:.4f}s outside valid range [{min_duration_s}, {max_duration_s}]s."
        )
    peak_lin = float(np.max(np.abs(x)))
    rms_lin = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    clipped_samples = int(np.sum(np.abs(x) >= 0.999))
    tp = true_peak_dbtp(x)
    if ceiling_dbtp is not None and tp > ceiling_dbtp + 0.15:
        raise AudioValidationError(f"Output true peak {tp:.2f} dBTP exceeds ceiling {ceiling_dbtp:.2f} dBTP.")
    return {
        "sample_rate": int(sr),
        "channels": channels,
        "num_samples": n_samples,
        "duration_s": round(dur_s, 4),
        "peak_linear": round(peak_lin, 5),
        "rms_linear": round(rms_lin, 5),
        "tp_dbtp": tp,
        "clipped_samples": clipped_samples,
        "clipped": bool(clipped_samples > 0 or tp > -0.01),
    }


def normalize_and_limit_true_peak(
    raw_audio: np.ndarray,
    *,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
    ceiling_dbtp: float = DEFAULT_CEILING_DBTP,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """RMS-normalize to target_dbfs and apply soft-knee true-peak limiting at ceiling_dbtp."""
    arr = np.asarray(raw_audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)
    if arr.size == 0:
        raise AudioValidationError("Cannot limit empty waveform.")
    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Cannot limit waveform containing NaN or Inf samples.")

    rms = float(np.sqrt(np.mean(np.square(arr.astype(np.float64))))) + 1e-9
    gain_db = target_dbfs - 20.0 * math.log10(rms)
    g = arr * (10.0 ** (gain_db / 20.0))

    ceil = 10.0 ** (ceiling_dbtp / 20.0)
    knee = 0.75 * ceil
    ax = np.abs(g)
    y = g.copy().astype(np.float32)
    mask = ax > knee
    max_gr_db = 0.0
    if np.any(mask):
        over = ax[mask] - knee
        room = ceil - knee
        comp = knee + room * np.tanh(over / room)
        y[mask] = np.sign(g[mask]) * comp
        max_gr_db = round(float(np.max(20.0 * np.log10(ax[mask] / np.maximum(comp, 1e-9)))), 2)

    tp = true_peak_dbtp(y)
    if tp > ceiling_dbtp:
        y = (y * (10.0 ** ((ceiling_dbtp - tp - 0.05) / 20.0))).astype(np.float32)
        tp = true_peak_dbtp(y)

    return y.astype(np.float32), {
        "rms_gain_db": round(gain_db, 2),
        "max_gr_db": max_gr_db,
        "tp_dbtp": tp,
        "ceiling_dbtp": ceiling_dbtp,
    }


def write_wav_atomic(path: str | Path, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> Dict[str, Any]:
    """Write PCM-16 WAV atomically and verify the written file header & completeness."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    arr = np.asarray(audio, dtype=np.float32)
    sf.write(str(tmp_p), arr, sr, subtype="PCM_16", format="WAV")
    os.replace(str(tmp_p), str(out_p))

    return validate_output_wav_file(out_p, expected_sr=sr, expected_channels=TARGET_CHANNELS)


def validate_output_wav_file(
    path: str | Path,
    *,
    expected_sr: int = TARGET_SAMPLE_RATE,
    expected_channels: int = TARGET_CHANNELS,
) -> Dict[str, Any]:
    """Verify written WAV file exists, is complete, has valid RIFF header, and exact format."""
    p = Path(path)
    if not p.exists():
        raise AudioValidationError(f"Output WAV file does not exist: {p}")
    size = int(p.stat().st_size)
    if size <= 44:
        raise AudioValidationError(f"Output WAV file is empty or incomplete ({size} bytes): {p}")
    try:
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            nf = w.getnframes()
    except Exception as exc:
        raise AudioValidationError(f"Output WAV header invalid or incomplete '{p}': {exc}") from exc

    expected_data_bytes = nf * ch * sw
    if size < 44 + expected_data_bytes:
        raise AudioValidationError(
            f"Output WAV file appears truncated ({size} bytes < expected {44 + expected_data_bytes}): {p}"
        )
    if sr != expected_sr:
        raise AudioValidationError(f"Output WAV sample rate mismatch: {sr} != {expected_sr}")
    if ch != expected_channels:
        raise AudioValidationError(f"Output WAV channel mismatch: {ch} != {expected_channels}")
    dur = nf / float(sr) if sr > 0 else 0.0
    if dur <= 0.0:
        raise AudioValidationError(f"Output WAV has zero duration: {p}")
    return {
        "path": str(p.resolve()),
        "file_bytes": size,
        "sample_rate": sr,
        "channels": ch,
        "bit_depth": sw * 8,
        "num_frames": nf,
        "duration_s": round(dur, 4),
    }
