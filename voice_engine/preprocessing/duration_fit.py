"""EXPERIMENTAL Phase 2A Module — Single-Pass FFmpeg `atempo` Duration Fitting.

Key guarantees:
1. Uses FFmpeg's WSOLA time-domain `atempo` filter (preserves pitch, avoids phase-vocoder
   metallic smearing and NEVER uses linear `np.interp` resampling).
2. Single-pass ONLY — skips processing if within tolerance (`±2%`) or if the caller flags
   `already_fitted=True`.
3. Bounded realistic speaking-rate window (`0.88x .. 1.18x` preferred; hard cap `1.22x`)
   so speech is never forced into an unintelligible speed.
4. Preserves native sample rate (e.g. 24 kHz or 44.1 kHz) without forced 16 kHz downsampling.

Does NOT modify any existing DubSync AI application module.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import soundfile as sf


def find_ffmpeg_executable() -> Optional[str]:
    """Locate a working FFmpeg binary (avoids panda3d_tools broken shim on Windows PATH)."""
    candidates = [
        str(Path(__file__).resolve().parents[2] / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg-win-x86_64-v7.1.exe"),
    ]
    try:
        import imageio_ffmpeg
        candidates.insert(0, imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    which = shutil.which("ffmpeg")
    if which and "Python312\\Scripts\\ffmpeg.exe" not in which:
        candidates.append(which)
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


@dataclass
class FitResult:
    input_path: str
    output_path: str
    sample_rate: int
    original_duration_s: float
    target_duration_s: float
    fitted_duration_s: float
    required_ratio: float
    applied_ratio: float
    was_clamped: bool
    overflow_s: float
    method: str  # 'noop_within_tol' | 'ffmpeg_atempo' | 'skipped_already_fitted'

    def to_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "original_duration_s": round(self.original_duration_s, 4),
            "target_duration_s": round(self.target_duration_s, 4),
            "fitted_duration_s": round(self.fitted_duration_s, 4),
            "required_ratio": round(self.required_ratio, 4),
            "applied_ratio": round(self.applied_ratio, 4),
            "was_clamped": self.was_clamped,
            "overflow_s": round(self.overflow_s, 4),
            "method": self.method,
        }


def _atempo_chain(ratio: float) -> str:
    """Build valid FFmpeg atempo chain (each filter supports [0.5, 2.0])."""
    parts = []
    r = float(ratio)
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.5f}")
    return ",".join(parts)


def fit_duration_single_pass(
    input_wav: str,
    output_wav: str,
    target_duration_s: float,
    *,
    min_ratio: float = 0.88,
    max_ratio: float = 1.18,
    hard_cap_ratio: float = 1.22,
    allow_hard_cap: bool = False,
    tolerance_pct: float = 0.02,
    already_fitted: bool = False,
    ffmpeg_bin: Optional[str] = None,
) -> FitResult:
    """Fit WAV duration using a single FFmpeg `atempo` pass preserving native sample rate."""
    in_p = Path(input_wav)
    out_p = Path(output_wav)
    if not in_p.exists():
        raise FileNotFoundError(f"Input WAV not found: {in_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(in_p))
    orig_dur = float(info.duration)
    sr = int(info.samplerate)
    tgt = max(0.05, float(target_duration_s))

    if already_fitted:
        if in_p.resolve() != out_p.resolve():
            shutil.copyfile(in_p, out_p)
        return FitResult(str(in_p), str(out_p), sr, orig_dur, tgt, orig_dur, 1.0, 1.0, False, max(0.0, orig_dur - tgt), "skipped_already_fitted")

    req_ratio = orig_dur / tgt
    if abs(req_ratio - 1.0) <= tolerance_pct:
        if in_p.resolve() != out_p.resolve():
            shutil.copyfile(in_p, out_p)
        return FitResult(str(in_p), str(out_p), sr, orig_dur, tgt, orig_dur, req_ratio, 1.0, False, max(0.0, orig_dur - tgt), "noop_within_tol")

    upper = hard_cap_ratio if allow_hard_cap else max_ratio
    applied = max(min_ratio, min(upper, req_ratio))
    was_clamped = abs(applied - req_ratio) > 1e-4

    # Never slow down a clip merely because it is shorter than its slot if slowing hurts naturalness
    if applied < 1.0 and req_ratio < min_ratio:
        applied = min_ratio
        was_clamped = True

    ff = ffmpeg_bin or find_ffmpeg_executable()
    if not ff:
        raise RuntimeError("No working FFmpeg binary found for single-pass atempo fitting.")

    cmd = [
        ff, "-y", "-loglevel", "error", "-nostats",
        "-i", str(in_p),
        "-filter:a", _atempo_chain(applied),
        "-ar", str(sr),
        "-ac", str(info.channels),
        "-c:a", "pcm_s16le",
        str(out_p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_p.exists() or out_p.stat().st_size <= 44:
        raise RuntimeError(f"FFmpeg atempo failed (rc={res.returncode}): {res.stderr.strip()}")

    fit_dur = float(sf.info(str(out_p)).duration)
    overflow = max(0.0, fit_dur - tgt)
    return FitResult(str(in_p), str(out_p), sr, orig_dur, tgt, fit_dur, req_ratio, applied, was_clamped, overflow, "ffmpeg_atempo")
