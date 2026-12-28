"""EXPERIMENTAL Phase 2A Module — Consonant-Safe Silence Trimmer.

Detects leading and trailing dead air using energy envelope (dBFS relative to active RMS
plus absolute noise floor) while preserving configurable onset/decay safety margins so
unvoiced consonants (s, k, t, p, sh) and soft breaths are NOT clipped.
Internal pauses inside speech are preserved untouched.

Does NOT modify any existing DubSync AI application module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class TrimReport:
    original_duration_s: float
    trimmed_duration_s: float
    lead_removed_s: float
    trail_removed_s: float
    sample_rate: int
    threshold_db: float
    preserved_onset_ms: float
    preserved_decay_ms: float

    def to_dict(self) -> dict:
        return {
            "original_duration_s": round(self.original_duration_s, 4),
            "trimmed_duration_s": round(self.trimmed_duration_s, 4),
            "lead_removed_s": round(self.lead_removed_s, 4),
            "trail_removed_s": round(self.trail_removed_s, 4),
            "sample_rate": self.sample_rate,
            "threshold_db": round(self.threshold_db, 2),
            "preserved_onset_ms": self.preserved_onset_ms,
            "preserved_decay_ms": self.preserved_decay_ms,
        }


def trim_edge_silence(
    audio: np.ndarray,
    sr: int,
    *,
    abs_floor_db: float = -42.0,
    rel_to_peak_db: float = -34.0,
    frame_ms: float = 10.0,
    hop_ms: float = 5.0,
    onset_margin_ms: float = 45.0,
    decay_margin_ms: float = 65.0,
    fade_ms: float = 10.0,
) -> Tuple[np.ndarray, TrimReport]:
    """Trim leading and trailing silence ONLY, keeping internal pauses intact.

    Uses the *quieter* (lower) of `abs_floor_db` and `peak_db + rel_to_peak_db`, bounded
    to avoid stripping soft whispered consonants on quiet clips or keeping loud hiss.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    n = len(x)
    orig_dur = n / float(sr) if sr > 0 else 0.0
    if n == 0 or sr <= 0:
        return x, TrimReport(0.0, 0.0, 0.0, 0.0, sr, abs_floor_db, onset_margin_ms, decay_margin_ms)

    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return x, TrimReport(orig_dur, orig_dur, 0.0, 0.0, sr, abs_floor_db, onset_margin_ms, decay_margin_ms)

    peak_db = 20.0 * np.log10(peak + 1e-12)
    thresh_db = max(-52.0, min(abs_floor_db, peak_db + rel_to_peak_db))
    thresh_lin = 10.0 ** (thresh_db / 20.0)

    frame_len = max(16, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(8, int(round(sr * hop_ms / 1000.0)))

    if n <= frame_len:
        return x, TrimReport(orig_dur, orig_dur, 0.0, 0.0, sr, thresh_db, onset_margin_ms, decay_margin_ms)

    # Frame RMS energy
    n_frames = 1 + (n - frame_len) // hop_len
    active_frames = []
    for i in range(n_frames):
        s = i * hop_len
        fr = x[s : s + frame_len]
        rms = float(np.sqrt(np.mean(fr * fr) + 1e-16))
        if rms >= thresh_lin:
            active_frames.append(i)

    if not active_frames:
        return x, TrimReport(orig_dur, orig_dur, 0.0, 0.0, sr, thresh_db, onset_margin_ms, decay_margin_ms)

    first_active_sample = active_frames[0] * hop_len
    last_active_sample = min(n, active_frames[-1] * hop_len + frame_len)

    # Preserve consonant onset & decay safety margins
    onset_pad = int(round(sr * onset_margin_ms / 1000.0))
    decay_pad = int(round(sr * decay_margin_ms / 1000.0))
    start_idx = max(0, first_active_sample - onset_pad)
    end_idx = min(n, last_active_sample + decay_pad)

    if end_idx - start_idx < int(0.05 * sr):
        return x, TrimReport(orig_dur, orig_dur, 0.0, 0.0, sr, thresh_db, onset_margin_ms, decay_margin_ms)

    trimmed = x[start_idx:end_idx].copy()

    # Smooth short cosine edge fades to eliminate click transients (never touch full consonants)
    fade_len = min(int(round(sr * fade_ms / 1000.0)), len(trimmed) // 8)
    if fade_len > 2:
        if start_idx > 0:
            trimmed[:fade_len] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        if end_idx < n:
            trimmed[-fade_len:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))

    report = TrimReport(
        original_duration_s=orig_dur,
        trimmed_duration_s=len(trimmed) / float(sr),
        lead_removed_s=start_idx / float(sr),
        trail_removed_s=(n - end_idx) / float(sr),
        sample_rate=sr,
        threshold_db=thresh_db,
        preserved_onset_ms=onset_margin_ms,
        preserved_decay_ms=decay_margin_ms,
    )
    return trimmed, report
