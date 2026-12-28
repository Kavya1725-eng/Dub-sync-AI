"""Non-destructive duration estimation, Phase 2E density checks, and pause-aware fitting.

Key rules preserved from Phases 2C & 2E:
- Short-utterance minimum duration floor: 1.1 s (`min_1.1s`) prevents onset truncation.
- Single-pass FFmpeg `atempo` fitting within a safe window (`0.88x .. 1.18x`) ONLY when needed.
- Conditional `+0.50 s` pause borrowing ONLY when `strict_fit.overflow_s > 0.05 s`.
- NEVER aggressively compresses speech, NEVER truncates words/phonemes; reports overflow honestly.
- Includes Phase 2E Kannada character-density advisory (normal ~14.8–15.4 chars/s; >20 chars/s flagged).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from voice_engine.phase2g.config import (
    DEFAULT_MIN_GEN_DURATION_S,
    DEFAULT_PAUSE_BORROW_S,
    DEFAULT_PAUSE_BORROW_TRIGGER_S,
    HOP_LENGTH,
    TARGET_SAMPLE_RATE,
)
from voice_engine.preprocessing.duration_fit import find_ffmpeg_executable, fit_duration_single_pass


@dataclass
class DurationPlan:
    duration_frames: int
    estimated_gen_s: float
    floor_applied: bool
    min_gen_s: float
    ref_bytes: int
    gen_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "duration_frames": self.duration_frames,
            "estimated_gen_s": round(self.estimated_gen_s, 4),
            "floor_applied": self.floor_applied,
            "min_gen_s": self.min_gen_s,
            "ref_bytes": self.ref_bytes,
            "gen_bytes": self.gen_bytes,
        }


def compute_duration_frames(
    ref_wav_frames: int,
    ref_dur_s: float,
    ref_text: str,
    gen_text: str,
    *,
    min_gen_s: float = DEFAULT_MIN_GEN_DURATION_S,
    sr: int = TARGET_SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
) -> DurationPlan:
    """Estimate IndicF5 total mel frame duration using UTF-8 byte ratio + min_1.1s floor."""
    ref_b = max(1, len(ref_text.encode("utf-8")))
    gen_b = max(1, len(gen_text.encode("utf-8")))
    est_gen_s = ref_dur_s * (gen_b / float(ref_b))
    if est_gen_s < min_gen_s:
        total_frames = int((ref_dur_s + min_gen_s) * sr / hop_length)
        return DurationPlan(total_frames, est_gen_s, True, min_gen_s, ref_b, gen_b)
    total_frames = ref_wav_frames + int(ref_wav_frames / ref_b * gen_b)
    return DurationPlan(total_frames, est_gen_s, False, min_gen_s, ref_b, gen_b)


def assess_kannada_density(text: str, duration_target_s: Optional[float]) -> Dict[str, Any]:
    """Check Phase 2E Kannada character-density heuristic (advisory only; never drops words)."""
    char_count = len(text.strip())
    if not duration_target_s or duration_target_s <= 0:
        return {"char_count": char_count, "required_cps": None, "slot_overload_warning": False}
    req_cps = char_count / float(duration_target_s)
    return {
        "char_count": char_count,
        "required_cps": round(req_cps, 2),
        "nominal_range_cps": "14.8–15.4",
        "slot_overload_warning": bool(req_cps >= 20.0),
    }


def apply_safe_duration_fit(
    trimmed_wav: str | Path,
    fitted_wav: str | Path,
    duration_target_s: float,
    *,
    pause_borrow_s: float = DEFAULT_PAUSE_BORROW_S,
    pause_borrow_trigger_s: float = DEFAULT_PAUSE_BORROW_TRIGGER_S,
    min_ratio: float = 0.88,
    max_ratio: float = 1.18,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Non-destructive duration fit with conditional pause borrowing.

    Returns (chosen_output_path, fit_metadata_dict).
    NEVER exceeds max_ratio (1.18x) and NEVER cuts phonemes; reports remaining overflow honestly.
    """
    ff = ffmpeg_bin or find_ffmpeg_executable()
    strict_res = fit_duration_single_pass(
        str(trimmed_wav),
        str(fitted_wav),
        duration_target_s,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        ffmpeg_bin=ff,
    )
    if strict_res.overflow_s > pause_borrow_trigger_s and pause_borrow_s > 0.0:
        borrowed_res = fit_duration_single_pass(
            str(trimmed_wav),
            str(fitted_wav),
            duration_target_s + pause_borrow_s,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            ffmpeg_bin=ff,
        )
        final_res = borrowed_res
        pause_borrowed = True
    else:
        final_res = strict_res
        pause_borrowed = False

    meta = {
        "duration_target_s": round(float(duration_target_s), 4),
        "strict_fit": strict_res.to_dict(),
        "final_fit": final_res.to_dict(),
        "pause_borrowed": pause_borrowed,
        "pause_borrow_s": pause_borrow_s if pause_borrowed else 0.0,
        "overflow_s": round(final_res.overflow_s, 4),
        "overflow_detected": bool(final_res.overflow_s > pause_borrow_trigger_s),
        "was_clamped_safe_limit": bool(final_res.was_clamped),
        "safe_rate_bounds": [min_ratio, max_ratio],
    }
    return str(fitted_wav), meta
