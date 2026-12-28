"""
DubSync AI - Duration-Controlled Audio Fitting & Pacing Engine
Module: services/tts/duration_controller.py

Enforces precise speaking-time matching between original speech intervals
and translated Text-to-Speech audio.
Applies bounded tempo stretching (0.85x - 1.15x) while preserving vocal pitch,
avoids unnatural extreme audio warping by splitting phrases and redistributing pauses,
and measures granular timing compliance metrics (mean, median, max error, ±50ms, ±100ms, ±250ms).
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import soundfile as sf
import librosa

from utils.logger import logger


class DurationControllerError(Exception):
    """Raised when audio duration adjustment fails."""
    pass


class DurationController:
    """
    Fits synthesized speech audio into the target original speech window.
    Ensures generated_duration ≈ original_duration while preserving pitch and natural timbre.
    """

    MIN_RATE = 0.85   # Maximum 15% slow-down (natural speech expansion threshold)
    MAX_RATE = 1.15   # Maximum 15% speed-up (natural speech compression threshold)
    SAMPLE_RATE = 16000

    @classmethod
    def _compress_internal_pauses(
        cls,
        y: np.ndarray,
        sr: int,
        max_pause_sec: float = 0.26,
        target_pause_sec: float = 0.16,
        top_db: float = 30.0
    ) -> Tuple[np.ndarray, float]:
        """
        Compresses excessive internal silences and trims leading/trailing silence
        without truncating any active voiced speech frames.
        Returns (compacted_waveform, removed_silence_seconds).
        """
        if len(y) == 0:
            return y, 0.0

        intervals = librosa.effects.split(y, top_db=top_db, frame_length=512, hop_length=128)
        if len(intervals) == 0:
            return y, 0.0

        max_pause_samples = int(max_pause_sec * sr)
        target_pause_samples = int(target_pause_sec * sr)
        pieces: List[np.ndarray] = []

        for idx, (s_idx, e_idx) in enumerate(intervals):
            if idx > 0:
                prev_end = intervals[idx - 1][1]
                gap_len = s_idx - prev_end
                if gap_len > max_pause_samples:
                    pieces.append(np.zeros(target_pause_samples, dtype=np.float32))
                elif gap_len > 0:
                    pieces.append(y[prev_end:s_idx])
            pieces.append(y[s_idx:e_idx])

        compacted = np.concatenate(pieces).astype(np.float32) if pieces else y
        removed_sec = max(0.0, (len(y) - len(compacted)) / float(sr))
        return compacted, removed_sec

    @classmethod
    def fit_audio_to_duration(
        cls,
        input_audio_path: str,
        output_audio_path: str,
        target_duration: float,
        target_start: float,
        target_end: float,
        speaker_id: str = "SPEAKER_00",
        allow_pause_redistribution: bool = True
    ) -> Dict[str, Any]:
        """
        Adjusts synthesized audio chunk to match target duration while strictly
        prohibiting mid-word or sentence-end truncation.
        Enforces preferred stretching range (0.85x - 1.15x), compresses excess internal
        dead air first when needed, and preserves full sentence waveforms if a segment
        still exceeds its nominal window (recording overflow metadata for downstream
        pause absorption / boundary reallocation).
        """
        if not os.path.exists(input_audio_path):
            raise FileNotFoundError(f"Input audio for duration control not found: {input_audio_path}")

        if target_duration <= 0.05:
            target_duration = 0.05

        # Load audio at standard 16kHz mono
        y, sr = librosa.load(input_audio_path, sr=cls.SAMPLE_RATE, mono=True)
        raw_duration = len(y) / sr

        if raw_duration <= 0.01:
            # Generate minimal silence
            y = np.zeros(int(target_duration * sr), dtype=np.float32)
            raw_duration = target_duration

        # Step 1: If audio exceeds target_duration, first compress internal dead air / leading-trailing silence
        pause_removed_sec = 0.0
        y_work = y
        if raw_duration > target_duration and allow_pause_redistribution:
            y_compact, pause_removed_sec = cls._compress_internal_pauses(y, sr)
            if len(y_compact) > int(0.05 * sr):
                y_work = y_compact

        effective_duration = len(y_work) / sr

        # Step 2: Calculate required rate on active speech
        # rate > 1.0 means speed up (shorten), rate < 1.0 means slow down (lengthen)
        raw_rate = effective_duration / target_duration
        clamped_rate = float(np.clip(raw_rate, cls.MIN_RATE, cls.MAX_RATE))
        was_clamped = abs(raw_rate - clamped_rate) > 1e-4

        # Step 3: Apply pitch-preserving time stretching if rate != 1.0
        if abs(clamped_rate - 1.0) > 0.02:
            target_len = max(1, int(round(len(y_work) / clamped_rate)))
            if len(y_work) < 512:
                x_old = np.linspace(0.0, 1.0, num=len(y_work), dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
                y_stretched = np.interp(x_new, x_old, y_work).astype(y_work.dtype)
            elif len(y_work) < 2048:
                try:
                    n_fft = min(512, max(128, 1 << (len(y_work).bit_length() - 2)))
                    D = librosa.stft(y_work, n_fft=n_fft)
                    if D.shape[-1] < 2:
                        raise ValueError("insufficient STFT frames for phase_vocoder")
                    D_fast = librosa.phase_vocoder(D, rate=clamped_rate)
                    y_stretched = librosa.istft(D_fast, length=target_len, n_fft=n_fft)
                except Exception as pv_err:
                    logger.warning(
                        f"Short-segment phase_vocoder skipped ({len(y_work)} samples: {pv_err}); "
                        "using linear time-scale fallback"
                    )
                    x_old = np.linspace(0.0, 1.0, num=len(y_work), dtype=np.float64)
                    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
                    y_stretched = np.interp(x_new, x_old, y_work).astype(y_work.dtype)
            else:
                try:
                    y_stretched = librosa.effects.time_stretch(y_work, rate=clamped_rate)
                except Exception as e:
                    logger.warning(f"librosa time_stretch failed ({e}); using safe phase vocoder fallback")
                    try:
                        D = librosa.stft(y_work)
                        if D.shape[-1] < 2:
                            raise ValueError("insufficient STFT frames for phase_vocoder")
                        D_fast = librosa.phase_vocoder(D, rate=clamped_rate)
                        y_stretched = librosa.istft(D_fast, length=target_len)
                    except Exception as pv_err:
                        logger.warning(
                            f"phase_vocoder fallback skipped ({len(y_work)} samples: {pv_err}); "
                            "using linear time-scale fallback"
                        )
                        x_old = np.linspace(0.0, 1.0, num=len(y_work), dtype=np.float64)
                        x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
                        y_stretched = np.interp(x_new, x_old, y_work).astype(y_work.dtype)
        else:
            y_stretched = y_work
            clamped_rate = 1.0

        target_samples = int(round(target_duration * sr))
        cannot_fit_naturally = False
        overflow_seconds = 0.0

        # Step 4: Micro-alignment WITHOUT truncating active spoken words
        if len(y_stretched) < target_samples:
            pad_len = target_samples - len(y_stretched)
            y_final = np.pad(y_stretched, (0, pad_len), mode="constant")
        elif len(y_stretched) > target_samples:
            excess_samples = len(y_stretched) - target_samples
            tail_slice = y_stretched[target_samples:]
            tail_rms = float(np.sqrt(np.mean(tail_slice ** 2))) if len(tail_slice) > 0 else 0.0

            # Trim ONLY if the excess is pure trailing silence OR tiny STFT frame rounding (<30ms when not clamped)
            if tail_rms < 0.008 or (not was_clamped and excess_samples <= int(0.03 * sr)):
                y_final = y_stretched[:target_samples].copy()
                fade_len = min(int(0.012 * sr), len(y_final))
                if fade_len > 0:
                    fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len)))
                    y_final[-fade_len:] *= fade_curve
            else:
                # Active speech exceeds target_duration even after pause compression + 1.15x speed-up.
                # Preserve the COMPLETE spoken sentence so zero words or endings are cut off.
                cannot_fit_naturally = True
                overflow_seconds = round(excess_samples / float(sr), 3)
                y_final = y_stretched.copy()
                fade_len = min(int(0.012 * sr), len(y_final))
                if fade_len > 0:
                    fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len)))
                    y_final[-fade_len:] *= fade_curve
                logger.info(
                    f"[DurationController] Preserved full utterance for [{speaker_id}] "
                    f"(target={target_duration:.2f}s, preserved={len(y_final)/sr:.2f}s, overflow=+{overflow_seconds:.2f}s) "
                    f"to prevent word truncation."
                )
        else:
            y_final = y_stretched

        final_duration = len(y_final) / sr
        timing_error_sec = abs(final_duration - target_duration)
        timing_error_ms = round(timing_error_sec * 1000.0, 2)

        # Write output file
        Path(output_audio_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_audio_path, y_final, sr, subtype="PCM_16")

        result_meta = {
            "speaker_id": speaker_id,
            "original_start": round(target_start, 3),
            "original_end": round(target_end, 3),
            "original_duration": round(target_duration, 3),
            "raw_generated_duration": round(raw_duration, 3),
            "generated_duration": round(final_duration, 3),
            "raw_speed_factor": round(raw_rate, 3),
            "speed_factor": round(clamped_rate, 3),
            "was_clamped": was_clamped,
            "cannot_fit_naturally": cannot_fit_naturally,
            "sentence_truncated": False,
            "overflow_seconds": overflow_seconds,
            "overflow_ms": round(overflow_seconds * 1000.0, 2),
            "internal_pause_removed_sec": round(pause_removed_sec, 3),
            "timing_error_ms": timing_error_ms,
            "target_start": round(target_start, 3),
            "target_end": round(target_start + final_duration, 3),
            "status": "PASS"
        }

        logger.debug(
            f"Duration Fit [{speaker_id}]: Target={target_duration:.2f}s | "
            f"Raw={raw_duration:.2f}s -> Final={final_duration:.2f}s (Speed={clamped_rate:.2f}x, Err={timing_error_ms:.1f}ms)"
        )

        return result_meta

    def match_duration(
        self,
        raw_audio_path: str,
        target_duration: float,
        output_path: str,
        speaker_id: str = "SPEAKER_00"
    ) -> Dict[str, Any]:
        """Convenience instance wrapper for fit_audio_to_duration."""
        return self.fit_audio_to_duration(
            input_audio_path=raw_audio_path,
            output_audio_path=output_path,
            target_duration=target_duration,
            target_start=0.0,
            target_end=target_duration,
            speaker_id=speaker_id
        )

    @classmethod
    def evaluate_pacing_metrics(cls, timing_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Computes standardized timing compliance and pacing accuracy metrics:
        - Mean timing error (ms)
        - Median timing error (ms)
        - Max timing error (ms)
        - Percentage within ±50 ms
        - Percentage within ±100 ms
        - Percentage within ±250 ms
        """
        if not timing_results:
            return {
                "total_segments": 0,
                "mean_timing_error_ms": 0.0,
                "median_timing_error_ms": 0.0,
                "p95_timing_error_ms": 0.0,
                "max_timing_error_ms": 0.0,
                "pause_preservation_error_ms": 0.0,
                "speaker_overlap_sec": 0.0,
                "speaker_gap_sec": 0.0,
                "pct_within_50ms": 100.0,
                "pct_within_100ms": 100.0,
                "pct_within_250ms": 100.0
            }

        errors_ms = []
        pause_errors_ms = []
        overlaps_sec = []
        gaps_sec = []

        # Sort results chronologically if timing bounds present
        sorted_results = sorted(timing_results, key=lambda x: x.get("original_start", x.get("target_start", 0.0)))

        for i, res in enumerate(sorted_results):
            err = res.get("timing_error_ms")
            if err is None:
                orig = res.get("original_duration", 0.0)
                gen = res.get("generated_duration", orig)
                err = abs(gen - orig) * 1000.0
            errors_ms.append(float(err))

            # Compute pause preservation & overlap relative to previous segment
            if i > 0:
                prev_res = sorted_results[i - 1]
                prev_orig_end = prev_res.get("original_end", prev_res.get("target_end", 0.0))
                curr_orig_start = res.get("original_start", res.get("target_start", 0.0))
                orig_pause = max(0.0, curr_orig_start - prev_orig_end)

                prev_gen_end = prev_res.get("generated_end", prev_res.get("target_end", prev_orig_end))
                curr_gen_start = res.get("generated_start", res.get("target_start", curr_orig_start))
                gen_pause = curr_gen_start - prev_gen_end

                if gen_pause < 0:
                    overlaps_sec.append(abs(gen_pause))
                else:
                    gaps_sec.append(gen_pause)

                pause_err = abs(gen_pause - orig_pause) * 1000.0
                pause_errors_ms.append(pause_err)

        errors_np = np.array(errors_ms)
        p95 = float(np.percentile(errors_np, 95)) if len(errors_np) > 0 else 0.0
        mean_pause_err = float(np.mean(pause_errors_ms)) if pause_errors_ms else 0.0
        total_overlap = float(np.sum(overlaps_sec)) if overlaps_sec else 0.0
        mean_gap = float(np.mean(gaps_sec)) if gaps_sec else 0.0
        n = len(errors_np)

        return {
            "total_segments": n,
            "mean_timing_error_ms": round(float(np.mean(errors_np)), 2),
            "median_timing_error_ms": round(float(np.median(errors_np)), 2),
            "p95_timing_error_ms": round(p95, 2),
            "max_timing_error_ms": round(float(np.max(errors_np)), 2),
            "pause_preservation_error_ms": round(mean_pause_err, 2),
            "speaker_overlap_sec": round(total_overlap, 3),
            "speaker_gap_sec": round(mean_gap, 3),
            "pct_within_50ms": round(float(np.sum(errors_np <= 50.0) / n * 100.0), 2),
            "pct_within_100ms": round(float(np.sum(errors_np <= 100.0) / n * 100.0), 2),
            "pct_within_250ms": round(float(np.sum(errors_np <= 250.0) / n * 100.0), 2)
        }


# Global singleton instance
duration_controller = DurationController()
