"""EXPERIMENTAL Phase 2A Module — Audio Quality Analyzer.

Preserves native model sample rate (no forced downsampling!) and measures:
- Sample rate, channels, duration, peak amplitude, RMS, crest factor, clipping count
- Leading/trailing silence duration (frame RMS threshold)
- Dynamic range (p95 - p10 frame dB)
- F0 pitch statistics (mean, median, std in semitones, p5-p95 range in semitones, voiced ratio)
- Spectral bandwidth: rolloff95 (Hz), % energy > 4 kHz, % energy > 8 kHz, spectral flatness median

Does NOT modify any existing DubSync AI application module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import librosa
import numpy as np
import soundfile as sf


def analyze_wav(wav_path: str | Path, *, sil_db: float = -40.0, compute_f0: bool = True) -> Dict[str, Any]:
    """Analyze a WAV file at its NATIVE sample rate without modifying it."""
    p = Path(wav_path)
    data, sr = sf.read(str(p), dtype="float32")
    if data.ndim > 1:
        channels = int(data.shape[1])
        x = np.mean(data, axis=1).astype(np.float32)
    else:
        channels = 1
        x = data.astype(np.float32)

    n = len(x)
    dur_s = n / float(sr) if sr > 0 else 0.0
    if n == 0 or sr <= 0:
        return {"path": str(p), "native_sr": sr, "channels": channels, "duration_s": 0.0, "empty": True}

    is_finite = bool(np.isfinite(x).all())
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    clipped_samples = int(np.sum(np.abs(x) >= 0.999))
    crest_db = float(20.0 * np.log10((peak + 1e-12) / (rms + 1e-12)))

    # Frame energy stats (20 ms frame, 10 ms hop)
    fl = max(32, int(round(sr * 0.020)))
    hl = max(16, int(round(sr * 0.010)))
    n_fr = max(1, 1 + max(0, n - fl) // hl)
    fr_rms = np.array(
        [float(np.sqrt(np.mean(x[i * hl : i * hl + fl] ** 2) + 1e-16)) for i in range(n_fr)],
        dtype=np.float32,
    )
    fr_db = 20.0 * np.log10(fr_rms + 1e-12)
    dr_db = float(np.percentile(fr_db, 95) - np.percentile(fr_db, 10))

    active = np.where(fr_db >= sil_db)[0]
    if len(active) > 0:
        lead_sil_s = float(active[0] * hl / sr)
        trail_sil_s = float(max(0, n - (active[-1] * hl + fl)) / sr)
        active_speech_ratio = float(len(active) / n_fr)
    else:
        lead_sil_s = dur_s
        trail_sil_s = 0.0
        active_speech_ratio = 0.0

    # Spectral energy distribution at NATIVE sample rate
    n_fft = 2048 if sr >= 24000 else 1024
    stft_mag = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hl))
    power = stft_mag ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    total_power = float(np.sum(power)) + 1e-18
    e_gt_4k = float(np.sum(power[freqs >= 4000.0]) / total_power * 100.0)
    e_gt_8k = float(np.sum(power[freqs >= 8000.0]) / total_power * 100.0) if sr > 16000 else 0.0
    rolloff95 = float(np.median(librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.95)))
    flatness = float(np.median(librosa.feature.spectral_flatness(S=stft_mag)))

    out: Dict[str, Any] = {
        "path": str(p),
        "native_sr": int(sr),
        "channels": channels,
        "duration_s": round(dur_s, 4),
        "is_finite": is_finite,
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "crest_db": round(crest_db, 2),
        "clipped_samples": clipped_samples,
        "clipped": clipped_samples > 0,
        "lead_sil_s": round(lead_sil_s, 4),
        "trail_sil_s": round(trail_sil_s, 4),
        "active_speech_ratio": round(active_speech_ratio, 4),
        "dynamic_range_db_p95_p10": round(dr_db, 2),
        "rolloff95_hz": round(rolloff95, 1),
        "energy_above_4k_pct": round(e_gt_4k, 3),
        "energy_above_8k_pct": round(e_gt_8k, 3),
        "spectral_flatness_med": round(flatness, 6),
    }

    if compute_f0 and dur_s >= 0.25:
        try:
            x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
            f0, voiced_flag, _ = librosa.pyin(x16, fmin=60.0, fmax=450.0, sr=16000, frame_length=1024, hop_length=256)
            valid = f0[np.isfinite(f0)]
            out["voiced_ratio"] = round(float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0, 3)
            if len(valid) >= 5:
                st = 12.0 * np.log2(valid / np.median(valid))
                out["f0_mean_hz"] = round(float(np.mean(valid)), 2)
                out["f0_median_hz"] = round(float(np.median(valid)), 2)
                out["f0_std_semitones"] = round(float(np.std(st)), 3)
                out["f0_range_semitones_p5_p95"] = round(float(np.percentile(st, 95) - np.percentile(st, 5)), 3)
            else:
                out["f0_mean_hz"] = None
                out["f0_median_hz"] = None
                out["f0_std_semitones"] = None
                out["f0_range_semitones_p5_p95"] = None
        except Exception as e:
            out["f0_error"] = str(e)[:120]

    return out
