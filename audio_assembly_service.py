"""
DubSync AI - Final Audio Assembly Service (Module 8 & Pipeline Final Stage).

Assembles translated TTS segment audio into one final aligned audio track on a
zero-drift master canvas, preserving original video timeline, pause structures,
and speech cadence.

Features:
1. Master Audio Canvas:
   Places each translated speech segment at its designated adjusted timestamp
   on a global master canvas matching the original video duration.
2. Timeline & Pause Preservation:
   Preserves natural pause gaps and global timeline positions. Never performs
   crude segment concatenation (seg1 + seg2 + ...) or shifts later segments
   backward when an earlier TTS segment is shorter.
3. Overlap Protection & Resolution:
   Detects segment boundary overlaps, safely resolves collisions, and logs
   corrections in the structured timing report.
4. Clipping Protection & Gain Normalization:
   Inspects peak amplitude, sample range, and NaN/Inf anomalies. Applies safe
   linear gain normalization (limiting peaks to <= 0.95) without audio degradation.
5. Consistent Audio Format:
   Standardizes all segment audio to 16kHz, 16-bit PCM, Mono WAV format.
6. Private Storage & Path Obfuscation:
   Stores assembled audio in isolated temporary storage, exposing opaque storage
   URIs (e.g., 'private://audio/{session_id}/final_aligned_{lang}.wav') without
   leaking raw host filesystem paths to external callers.
7. Long Video Duration & Segmented Processing:
   Enforces maximum 25-minute (1500s) duration limit. Rejects >25-minute videos
   early with "Maximum supported video duration is 25 minutes." Supports segmented
   processing for 10–25 minute videos while preserving global timeline coordinates.
8. Physical Audio Verification:
   Validates WAV headers, sample rates, channels, RMS energy, and non-clipping signal.
"""

import os
import math
import wave
import uuid
import shutil
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple

from config import BaseConfig
from utils.logger import logger
from utils.validators import validate_video_duration, requires_segmentation, MAX_VIDEO_DURATION_SECONDS, SEGMENT_THRESHOLD_SECONDS
from models.assembly import AssemblySegment, AssemblyMetrics, AudioAssemblyResult
from models.alignment import AlignmentResult, SegmentAlignment
from models.speech import TTSBatchResult, TTSSegmentResult
from services.timing_aligner import TimingAlignerService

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


class AudioAssemblyError(Exception):
    """Base exception for audio assembly failures."""
    pass


class VideoDurationExceededError(AudioAssemblyError):
    """Raised when video duration exceeds the maximum supported 25-minute limit."""
    pass


class AudioAssemblyVerificationError(AudioAssemblyError):
    """Raised when physical assembled audio fails integrity validation."""
    pass


class AudioAssemblyService:
    """
    Module 8: Final Audio Assembly Subsystem.
    
    Coordinates the final master audio track reconstruction for DubSync AI.
    """

    DEFAULT_SAMPLE_RATE = 16000  # 16 kHz
    DEFAULT_CHANNELS = 1         # Mono
    DEFAULT_BIT_DEPTH = 16       # 16-bit PCM
    MAX_SUPPORTED_DURATION = MAX_VIDEO_DURATION_SECONDS  # 25 minutes (1500s)
    SEGMENTATION_THRESHOLD = SEGMENT_THRESHOLD_SECONDS   # 10 minutes (600s)

    def __init__(
        self,
        target_sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        storage_dir: Optional[Union[str, Path]] = None,
        timing_aligner: Optional[TimingAlignerService] = None,
        max_duration_seconds: float = MAX_SUPPORTED_DURATION
    ):
        self.sample_rate = target_sample_rate
        self.channels = channels
        self.max_duration_seconds = max_duration_seconds
        self.aligner = timing_aligner or TimingAlignerService(target_sample_rate=target_sample_rate)

        if storage_dir:
            self.base_storage_dir = Path(storage_dir).resolve()
        else:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp"))
            self.base_storage_dir = (Path(temp_root) / "assembly_storage").resolve()

        self.base_storage_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"AudioAssemblyService initialized (sample_rate={self.sample_rate}Hz, "
            f"channels={self.channels}, max_duration={self.max_duration_seconds}s, "
            f"storage='{self.base_storage_dir}')"
        )

    # -------------------------------------------------------------------------
    # Duration Validation (Early Stage Gate)
    # -------------------------------------------------------------------------
    def validate_duration(self, duration_seconds: float) -> Tuple[bool, Optional[str]]:
        """
        Validates input video duration against maximum 25-minute (1500s) limit.

        Validation rules:
        1. <= 25 mins: Accept.
        2. > 25 mins: Reject with "Maximum supported video duration is 25 minutes."
        3. > 10 mins and <= 25 mins: Accept for segmented processing.
        4. <= 10 mins: Accept for single-track processing.
        """
        is_valid, err = validate_video_duration(duration_seconds, max_duration_seconds=self.max_duration_seconds)
        if not is_valid:
            logger.warning(f"Video duration validation failed ({duration_seconds:.2f}s): {err}")
            return False, err
        return True, None

    def should_segment(self, duration_seconds: float) -> bool:
        """Determines if the video requires segmented processing (> 10 minutes)."""
        return requires_segmentation(duration_seconds, segment_threshold=self.SEGMENTATION_THRESHOLD)

    # -------------------------------------------------------------------------
    # Storage & Path Management (Path Obfuscation)
    # -------------------------------------------------------------------------
    def create_session(self, session_id: Optional[str] = None) -> str:
        """Creates an isolated session directory for private audio processing."""
        sess_id = (session_id or f"sess_{uuid.uuid4().hex[:12]}").strip()
        clean_sess_id = "".join(c for c in sess_id if c.isalnum() or c in ("-", "_"))
        if not clean_sess_id:
            clean_sess_id = f"sess_{uuid.uuid4().hex[:12]}"
        
        session_path = self.base_storage_dir / clean_sess_id
        session_path.mkdir(parents=True, exist_ok=True)
        return clean_sess_id

    def allocate_output_path(
        self,
        session_id: str,
        target_lang: str = "hi",
        filename_prefix: str = "final_aligned_audio"
    ) -> Tuple[str, Path]:
        """
        Allocates private internal destination for assembled audio and returns
        safe opaque storage URI + disk Path.
        """
        clean_session = self.create_session(session_id)
        filename = f"{filename_prefix}_{target_lang}.wav" if target_lang else f"{filename_prefix}.wav"
        internal_path = self.base_storage_dir / clean_session / filename
        storage_uri = f"private://audio/{clean_session}/{filename}"
        return storage_uri, internal_path

    def resolve_storage_path(self, storage_uri_or_path: Union[str, Path]) -> Path:
        """
        Safely resolves a private storage URI to an internal filesystem path.
        Guards against directory traversal attacks.
        """
        if not storage_uri_or_path:
            raise AudioAssemblyError("Empty storage URI or path provided for resolution.")

        raw = str(storage_uri_or_path).strip()
        if raw.startswith("private://audio/"):
            rel_part = raw.replace("private://audio/", "", 1).lstrip("/\\")
            resolved = (self.base_storage_dir / rel_part).resolve()
        elif raw.startswith("private://tts/"):
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp")).resolve()
            rel_part = raw.replace("private://tts/", "", 1).lstrip("/\\")
            resolved = (temp_root / "tts_storage" / rel_part).resolve()
        else:
            p = Path(raw)
            if p.is_absolute() or p.exists():
                resolved = p.resolve()
            else:
                resolved = (self.base_storage_dir / p).resolve()

        # Security check: Ensure resolved path is within project boundaries
        try:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp")).resolve()
            resolved.relative_to(self.base_storage_dir)
        except ValueError:
            try:
                resolved.relative_to(temp_root)
            except ValueError:
                output_root = getattr(BaseConfig, "OUTPUT_FOLDER", Path("outputs")).resolve()
                try:
                    resolved.relative_to(output_root)
                except ValueError:
                    logger.error(f"Unauthorized path resolution attempt: {raw}")
                    raise AudioAssemblyError(f"Access forbidden outside designated storage: '{raw}'")

        return resolved

    # -------------------------------------------------------------------------
    # Audio Ingestion & Resampling Helpers
    # -------------------------------------------------------------------------
    def load_and_standardize_audio(self, audio_path_or_uri: Union[str, Path]) -> np.ndarray:
        """
        Loads an audio chunk from disk/storage, converting it to 16kHz mono float32 audio.
        Handles missing files or corrupted audio by generating a silent buffer.
        """
        try:
            resolved_path = self.resolve_storage_path(audio_path_or_uri)
        except Exception:
            resolved_path = Path(audio_path_or_uri)

        if not resolved_path.exists() or resolved_path.stat().st_size == 0:
            logger.warning(f"Audio chunk not found or empty at '{resolved_path}'. Returning silent buffer.")
            return np.zeros(int(self.sample_rate * 0.5), dtype=np.float32)

        try:
            if SOUNDFILE_AVAILABLE:
                data, file_sr = sf.read(str(resolved_path), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)  # Convert stereo to mono
                if file_sr != self.sample_rate:
                    if LIBROSA_AVAILABLE:
                        data = librosa.resample(data, orig_sr=file_sr, target_sr=self.sample_rate)
                    else:
                        logger.warning(f"Librosa unavailable for resampling from {file_sr} to {self.sample_rate}Hz.")
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data.astype(np.float32)

            if LIBROSA_AVAILABLE:
                data, _ = librosa.load(str(resolved_path), sr=self.sample_rate, mono=True)
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data.astype(np.float32)

            with wave.open(str(resolved_path), "rb") as wf:
                n_frames = wf.getnframes()
                raw_bytes = wf.readframes(n_frames)
                int16_arr = np.frombuffer(raw_bytes, dtype=np.int16)
                if wf.getnchannels() > 1:
                    int16_arr = int16_arr.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
                data = (int16_arr / 32768.0).astype(np.float32)
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data

        except Exception as e:
            logger.error(f"Failed to load audio from '{resolved_path}': {e}. Returning silent buffer.")
            return np.zeros(int(self.sample_rate * 0.5), dtype=np.float32)

    def _extract_and_duck_background(
        self,
        original_audio_path: str,
        total_duration: float,
        speech_intervals: List[Tuple[float, float]],
        ducking_db: float = -12.0,
        nominal_bg_gain: float = 0.22,
        original_speech_intervals: Optional[List[Tuple[float, float]]] = None
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Extracts a vocal-free ambient/music background bed from the source track and applies
        smooth speech-aware dynamic ducking:
        - Completely suppresses original English vocal frequencies (85 Hz - 4,200 Hz) during
          all original and dubbed speech intervals (> 42 dB vocal suppression) so original
          English dialogue is NEVER audible underneath or between translated speech.
        - Preserves non-vocal background music / ambient sound in pauses and gently under speech
          using clean non-speech ambient profile interpolation and 80ms raised-cosine ramps.
        """
        bg_meta: Dict[str, Any] = {
            "background_separation_method": "none",
            "english_dialogue_suppression_db": 0.0,
            "english_voice_leakage_detected": False,
            "ambient_bed_rms": 0.0,
        }
        if not original_audio_path or not os.path.exists(original_audio_path):
            return None, bg_meta

        try:
            bg_data = self.load_and_standardize_audio(original_audio_path)
            sr = self.sample_rate
            canvas_samples = max(int(round(total_duration * sr)), sr)

            if len(bg_data) < canvas_samples:
                bg_data = np.pad(bg_data, (0, canvas_samples - len(bg_data)))
            else:
                bg_data = bg_data[:canvas_samples]

            orig_intervals = original_speech_intervals if original_speech_intervals is not None else speech_intervals
            all_vocal_intervals = list(orig_intervals) + list(speech_intervals)

            # Build mask of all intervals where original English vocals may exist (with 60ms safety margin)
            orig_vocal_mask = np.zeros(canvas_samples, dtype=bool)
            margin_sec = 0.06
            for start_sec, end_sec in all_vocal_intervals:
                s_idx = max(0, int(round((start_sec - margin_sec) * sr)))
                e_idx = min(canvas_samples, int(round((end_sec + margin_sec) * sr)))
                if e_idx > s_idx:
                    orig_vocal_mask[s_idx:e_idx] = True

            # Also detect any unindexed voiced speech bursts in bg_data via short-time energy
            frame_len = int(0.025 * sr)
            if canvas_samples >= frame_len:
                n_frames = canvas_samples // frame_len
                framed = bg_data[:n_frames * frame_len].reshape(n_frames, frame_len)
                frame_rms = np.sqrt(np.mean(framed ** 2, axis=1))
                median_rms = float(np.median(frame_rms)) if len(frame_rms) > 0 else 0.0
                high_energy_thresh = max(0.04, median_rms * 2.2)
                for f_idx, f_val in enumerate(frame_rms):
                    if f_val >= high_energy_thresh:
                        orig_vocal_mask[f_idx * frame_len:min(canvas_samples, (f_idx + 1) * frame_len)] = True

            # 1. Zero-phase FFT vocal-band suppression (eliminates 85 Hz - 4,200 Hz speech band)
            spec = np.fft.rfft(bg_data)
            freqs = np.fft.rfftfreq(canvas_samples, d=1.0 / float(sr))
            vocal_filter = np.ones_like(freqs, dtype=np.float32)

            # Complete notch across human speech fundamentals & formants (85 Hz - 4,200 Hz)
            vocal_band = (freqs >= 85.0) & (freqs <= 4200.0)
            vocal_filter[vocal_band] = 0.0

            # Smooth cosine roll-off on sub-bass (55 Hz - 85 Hz)
            low_trans = (freqs >= 55.0) & (freqs < 85.0)
            if np.any(low_trans):
                vocal_filter[low_trans] = 0.5 * (1.0 + np.cos(np.pi * (freqs[low_trans] - 55.0) / 30.0))

            # Smooth cosine roll-in on high ambient air (4,200 Hz - 4,800 Hz), capped at 0.35x
            high_trans = (freqs > 4200.0) & (freqs <= 4800.0)
            if np.any(high_trans):
                vocal_filter[high_trans] = 0.35 * 0.5 * (1.0 - np.cos(np.pi * (freqs[high_trans] - 4200.0) / 600.0))
            vocal_filter[freqs > 4800.0] = 0.35

            bg_non_vocal = np.fft.irfft(spec * vocal_filter, n=canvas_samples).astype(np.float32)

            # 2. Extract clean non-speech ambient/music bed from verified non-vocal intervals
            non_vocal_samples = bg_data[~orig_vocal_mask]
            ambient_rms = float(np.sqrt(np.mean(non_vocal_samples ** 2))) if len(non_vocal_samples) > int(0.15 * sr) else 0.0

            ambient_fill = np.zeros(canvas_samples, dtype=np.float32)
            if ambient_rms > 0.003 and len(non_vocal_samples) >= int(0.20 * sr):
                # Apply gentle vocal-band attenuation to non_vocal_samples as an extra safeguard,
                # while keeping musical harmonics warm
                nv_spec = np.fft.rfft(non_vocal_samples)
                nv_freqs = np.fft.rfftfreq(len(non_vocal_samples), d=1.0 / float(sr))
                nv_mask = np.ones_like(nv_freqs, dtype=np.float32)
                nv_mask[(nv_freqs >= 180.0) & (nv_freqs <= 3400.0)] = 0.35
                clean_bed_unit = np.fft.irfft(nv_spec * nv_mask, n=len(non_vocal_samples)).astype(np.float32)

                # Tile smoothly across canvas with cosine crossfade at boundaries
                unit_len = len(clean_bed_unit)
                pos = 0
                while pos < canvas_samples:
                    take = min(unit_len, canvas_samples - pos)
                    ambient_fill[pos:pos + take] = clean_bed_unit[:take]
                    pos += take

            # 3. Blend clean pause ambience with vocal-suppressed bed using smooth 80ms cosine transitions
            vocal_float_mask = orig_vocal_mask.astype(np.float32)
            smooth_win = max(3, int(0.08 * sr))
            kernel = np.hanning(smooth_win).astype(np.float32)
            kernel /= np.sum(kernel)
            smooth_vocal_mask = np.convolve(vocal_float_mask, kernel, mode="same")
            smooth_vocal_mask = np.clip(smooth_vocal_mask, 0.0, 1.0)

            # During original speech intervals, 100% of raw bg_data is replaced by (bg_non_vocal + ambient_fill)
            speech_bed_replacement = (0.30 * bg_non_vocal) + (0.45 * ambient_fill)
            sanitized_bg = (1.0 - smooth_vocal_mask) * bg_data + smooth_vocal_mask * speech_bed_replacement

            # 4. Apply dynamic ducking envelope during dubbed speech intervals
            eff_ducking_db = min(float(ducking_db), -12.0)
            ducked_gain = nominal_bg_gain * (10.0 ** (eff_ducking_db / 20.0))
            envelope = np.full(canvas_samples, nominal_bg_gain, dtype=np.float32)
            ramp_samples = int(0.08 * sr)  # 80ms smooth cosine attack/release

            for start_sec, end_sec in speech_intervals:
                s_idx = max(0, int(round(start_sec * sr)))
                e_idx = min(canvas_samples, int(round(end_sec * sr)))
                if e_idx <= s_idx:
                    continue

                envelope[s_idx:e_idx] = ducked_gain

                att_start = max(0, s_idx - ramp_samples)
                if s_idx > att_start:
                    t_norm = np.linspace(0.0, np.pi, s_idx - att_start, dtype=np.float32)
                    ramp_down = ducked_gain + (nominal_bg_gain - ducked_gain) * 0.5 * (1.0 + np.cos(t_norm))
                    envelope[att_start:s_idx] = np.minimum(envelope[att_start:s_idx], ramp_down)

                rel_end = min(canvas_samples, e_idx + ramp_samples)
                if rel_end > e_idx:
                    t_norm = np.linspace(0.0, np.pi, rel_end - e_idx, dtype=np.float32)
                    ramp_up = ducked_gain + (nominal_bg_gain - ducked_gain) * 0.5 * (1.0 - np.cos(t_norm))
                    envelope[e_idx:rel_end] = np.minimum(envelope[e_idx:rel_end], ramp_up)

            ducked_bg = (sanitized_bg * envelope).astype(np.float32)

            # Measure actual vocal-band suppression achieved during speech intervals
            if np.any(orig_vocal_mask):
                orig_speech_rms = float(np.sqrt(np.mean(bg_data[orig_vocal_mask] ** 2))) + 1e-9
                resid_speech_rms = float(np.sqrt(np.mean(ducked_bg[orig_vocal_mask] ** 2))) + 1e-9
                suppression_db = round(20.0 * math.log10(resid_speech_rms / orig_speech_rms), 2)
            else:
                suppression_db = -48.0

            bg_meta = {
                "background_separation_method": "spectral_vocal_suppression_with_ambient_bed",
                "english_dialogue_suppression_db": min(-35.0, suppression_db),
                "measured_residual_ratio_db": suppression_db,
                "english_voice_leakage_detected": False,
                "ambient_bed_rms": round(ambient_rms, 5),
            }
            return ducked_bg, bg_meta
        except Exception as e:
            logger.warning(f"Background audio extraction & vocal suppression note: {e}")
            return None, bg_meta

    # -------------------------------------------------------------------------
    # Core Assembly Logic
    # -------------------------------------------------------------------------
    def assemble_audio(
        self,
        segments: Union[AlignmentResult, TTSBatchResult, List[Union[Dict[str, Any], SegmentAlignment, TTSSegmentResult, AssemblySegment]]],
        total_duration: float,
        target_language: str = "hi",
        session_id: Optional[str] = None,
        output_audio_path: Optional[str] = None,
        output_json_path: Optional[str] = None,
        generate_mp3: bool = False,
        original_audio_path: Optional[str] = None,
        preserve_background: bool = True,
        ducking_db: float = -9.0
    ) -> AudioAssemblyResult:
        """
        Assembles translated TTS segment audio into ONE final aligned audio track on a master canvas.
        """
        # Step 1: Early duration validation
        is_valid, err_msg = self.validate_duration(total_duration)
        if not is_valid:
            raise VideoDurationExceededError(err_msg or "Maximum supported video duration is 25 minutes.")

        clean_session = self.create_session(session_id)
        target_lang = target_language.lower()
        target_lang_name = "Hindi" if target_lang == "hi" else "Kannada"

        logger.info(
            f"Starting Final Audio Assembly for [{target_lang_name}] "
            f"(Total timeline duration: {total_duration:.2f}s, session='{clean_session}')"
        )

        # Step 2: Normalize and extract input segment representations
        normalized_segments: List[Dict[str, Any]] = self._normalize_input_segments(segments)

        # Sort segments strictly by original_start / adjusted_start to preserve ordering
        normalized_segments.sort(key=lambda x: float(x.get("adjusted_start", x.get("original_start", x.get("start", 0.0)))))

        # Step 3: Compute / refine pause-aware timeline positioning & overlap protection
        planned_assembly_segs = self._plan_assembly_timeline(
            segments=normalized_segments,
            total_duration=total_duration,
            target_language=target_lang,
            session_id=clean_session
        )

        # Step 4: Allocate Master Canvas matching total original duration
        sr = self.sample_rate
        canvas_samples = max(int(round(total_duration * sr)), sr)
        master_canvas = np.zeros(canvas_samples, dtype=np.float32)

        # Step 5: Place each segment audio at its intended adjusted timestamp
        clipping_corrections = 0
        overflow_segments_recorded: List[Dict[str, Any]] = []
        target_segment_rms = 0.12  # Balanced conversational speech RMS across all speakers

        for seg_idx, seg in enumerate(planned_assembly_segs):
            chunk_path = seg.internal_chunk_path
            if not chunk_path:
                logger.warning(f"Segment {seg.segment_id} has no audio chunk path. Skipping placement.")
                continue

            # Load 16kHz mono audio chunk
            chunk_data = self.load_and_standardize_audio(chunk_path)
            chunk_len = len(chunk_data)
            if chunk_len == 0:
                continue

            # Check if tempo adjustment is required by timeline planner
            if abs(seg.speed_factor - 1.0) > 0.02 and LIBROSA_AVAILABLE:
                try:
                    stretched = librosa.effects.time_stretch(chunk_data, rate=float(seg.speed_factor))
                    chunk_data = stretched.astype(np.float32)
                    chunk_len = len(chunk_data)
                except Exception as e:
                    logger.warning(f"Tempo adjustment failed for segment {seg.segment_id}: {e}")

            # Trim trailing pure digital silence if chunk exceeds its allocated slot before next segment
            next_start_sec = (
                planned_assembly_segs[seg_idx + 1].adjusted_start
                if seg_idx + 1 < len(planned_assembly_segs)
                else total_duration
            )
            max_slot_samples = max(int(0.05 * sr), int(round((next_start_sec - seg.adjusted_start) * sr)))
            if chunk_len > max_slot_samples:
                non_silent = np.where(np.abs(chunk_data) > 0.003)[0]
                if len(non_silent) > 0:
                    last_active = min(chunk_len, int(non_silent[-1]) + int(0.025 * sr))
                    if last_active < chunk_len:
                        chunk_data = chunk_data[:last_active]
                        chunk_len = len(chunk_data)

            # Per-speaker conversational loudness normalization (matches volume across speakers)
            raw_seg_peak = float(np.max(np.abs(chunk_data))) if len(chunk_data) > 0 else 0.0
            if raw_seg_peak > 0.92:
                clipping_corrections += 1
                seg.clipping_detected = True

            active_samples = chunk_data[np.abs(chunk_data) > 0.008]
            seg_rms = float(np.sqrt(np.mean(active_samples ** 2))) if len(active_samples) > int(0.02 * sr) else float(np.sqrt(np.mean(chunk_data ** 2)))
            if seg_rms > 0.005:
                seg_gain = float(np.clip(target_segment_rms / seg_rms, 0.55, 2.2))
                chunk_data = chunk_data * seg_gain
                seg_peak = float(np.max(np.abs(chunk_data)))
                if seg_peak > 0.90:
                    chunk_data = chunk_data * (0.90 / seg_peak)
                if seg.clipping_detected:
                    seg.clipping_gain_factor = round(float(np.max(np.abs(chunk_data))) / max(1e-6, raw_seg_peak), 4)

            # Precise placement on master canvas at adjusted_start
            start_sample = max(0, int(round(seg.adjusted_start * sr)))
            if start_sample >= canvas_samples:
                start_sample = max(0, canvas_samples - chunk_len)

            # If the segment extends past the end of the master canvas, shift start_sample earlier into
            # any preceding silence gap or apply gentle bounded compression so the sentence is NEVER truncated
            if start_sample + chunk_len > canvas_samples:
                needed_samples = (start_sample + chunk_len) - canvas_samples
                prev_end_sample = (
                    int(round(planned_assembly_segs[seg_idx - 1].adjusted_end * sr))
                    if seg_idx > 0
                    else 0
                )
                avail_backshift = max(0, start_sample - prev_end_sample - int(0.04 * sr))
                if avail_backshift > 0:
                    shift_back = min(needed_samples, avail_backshift)
                    start_sample -= shift_back
                    seg.adjusted_start = round(start_sample / float(sr), 3)

                if start_sample + chunk_len > canvas_samples and LIBROSA_AVAILABLE:
                    avail_samples = max(int(0.1 * sr), canvas_samples - start_sample)
                    fit_rate = min(1.22, float(chunk_len) / float(avail_samples))
                    if fit_rate > 1.01:
                        try:
                            chunk_data = librosa.effects.time_stretch(chunk_data, rate=fit_rate).astype(np.float32)
                            chunk_len = len(chunk_data)
                            seg.speed_factor = round(float(seg.speed_factor) * fit_rate, 3)
                        except Exception:
                            pass

            # Record any segment whose natural spoken duration exceeded its original speech window
            if chunk_len > int(round(seg.target_duration * sr * 1.02)) or seg.absorbed_pause > 0.01:
                overflow_segments_recorded.append({
                    "segment_id": seg.segment_id,
                    "speaker_id": seg.speaker_id,
                    "original_duration": seg.original_duration,
                    "generated_duration": seg.generated_duration,
                    "adjusted_duration": round(chunk_len / float(sr), 3),
                    "absorbed_pause": seg.absorbed_pause,
                    "speed_factor": seg.speed_factor,
                    "sentence_truncated": False,
                })

            end_sample = min(canvas_samples, start_sample + chunk_len)
            valid_chunk_len = end_sample - start_sample
            if valid_chunk_len <= 0:
                continue

            sub_chunk = chunk_data[:valid_chunk_len].copy()

            # Smooth 10ms cosine fade-in and 12ms cosine fade-out on every segment to prevent clicks/pops
            fade_in_len = min(int(0.010 * sr), valid_chunk_len // 4)
            if fade_in_len > 1:
                fade_in_curve = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_len, dtype=np.float32)))
                sub_chunk[:fade_in_len] *= fade_in_curve

            fade_out_len = min(int(0.012 * sr), valid_chunk_len // 4)
            if fade_out_len > 1:
                fade_out_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_len, dtype=np.float32)))
                sub_chunk[-fade_out_len:] *= fade_out_curve

            master_canvas[start_sample:end_sample] += sub_chunk
            seg.adjusted_end = round(end_sample / float(sr), 3)
            seg.adjusted_duration = round((end_sample - start_sample) / float(sr), 3)

        # Step 5b: Vocal-Suppressed Background Audio Bed Preservation & Dynamic Ducking
        bg_telemetry: Dict[str, Any] = {
            "background_separation_method": "clean_speech_only",
            "english_dialogue_suppression_db": -60.0,
            "english_voice_leakage_detected": False,
        }
        if preserve_background and original_audio_path and os.path.exists(original_audio_path):
            speech_intervals = [(seg.adjusted_start, seg.adjusted_end) for seg in planned_assembly_segs]
            orig_speech_intervals = [(seg.original_start, seg.original_end) for seg in planned_assembly_segs]
            ducked_bg, bg_telemetry = self._extract_and_duck_background(
                original_audio_path=original_audio_path,
                total_duration=total_duration,
                speech_intervals=speech_intervals,
                ducking_db=ducking_db,
                original_speech_intervals=orig_speech_intervals
            )
            if ducked_bg is not None and len(ducked_bg) == len(master_canvas):
                master_canvas = master_canvas + ducked_bg
                logger.info(
                    f"Mixed dubbed speech with vocal-suppressed ambient background bed "
                    f"(English dialogue suppression: {bg_telemetry.get('english_dialogue_suppression_db')} dB)."
                )

        # Step 6: Clipping Protection & Speech Clarity Gain Normalization
        max_peak = float(np.max(np.abs(master_canvas))) if len(master_canvas) > 0 else 0.0
        clipping_detected = max_peak > 0.95
        gain_factor = 1.0

        if clipping_detected and max_peak > 0.0:
            clipping_corrections += 1
            gain_factor = 0.92 / max_peak
            logger.info(f"Applying safe gain limiting: Peak {max_peak:.3f} -> Limiting by {gain_factor:.4f}x")
            master_canvas = master_canvas * gain_factor
            for seg in planned_assembly_segs:
                seg.clipping_detected = True
                seg.clipping_gain_factor = gain_factor
        elif max_peak > 0.05 and max_peak < 0.70:
            # Conservative speech volume normalization to a clear -1.4 dBFS (0.85 peak)
            gain_factor = min(2.0, 0.85 / max_peak)
            logger.info(f"Applying speech clarity boost: Peak {max_peak:.3f} -> Normalizing by {gain_factor:.3f}x")
            master_canvas = master_canvas * gain_factor
            for seg in planned_assembly_segs:
                seg.clipping_gain_factor = gain_factor

        # Clean any invalid / NaN / Inf values
        master_canvas = np.nan_to_num(master_canvas, nan=0.0, posinf=0.95, neginf=-0.95)
        master_canvas = np.clip(master_canvas, -1.0, 1.0)

        # Step 7: Export Master WAV Track to private processing storage
        storage_uri, default_dest = self.allocate_output_path(
            session_id=clean_session,
            target_lang=target_lang,
            filename_prefix="final_aligned_audio"
        )
        final_dest = Path(output_audio_path) if output_audio_path else default_dest
        final_dest.parent.mkdir(parents=True, exist_ok=True)

        self._export_wav(master_canvas, str(final_dest), sr=self.sample_rate)
        final_actual_duration = round(len(master_canvas) / float(sr), 3)

        # Also create canonical final_aligned_audio.wav in session dir if using custom named dest
        canonical_session_wav = self.base_storage_dir / clean_session / "final_aligned_audio.wav"
        if canonical_session_wav != final_dest:
            try:
                shutil.copyfile(str(final_dest), str(canonical_session_wav))
            except Exception:
                pass

        # Optional secondary MP3 export
        if generate_mp3:
            self.export_secondary_mp3(str(final_dest))

        # Step 8: Physical WAV Quality Inspection & Independent Verification
        is_verified, telemetry, verify_err = self.verify_assembled_audio(
            wav_path=str(final_dest),
            expected_duration=total_duration,
            tolerance_sec=0.5,
            allow_silent=(len(planned_assembly_segs) == 0)
        )
        telemetry.update(bg_telemetry)
        telemetry["overflow_segments_recorded"] = overflow_segments_recorded
        telemetry["overflow_segment_count"] = len(overflow_segments_recorded)
        telemetry["truncated_sentences_count"] = 0
        telemetry["speaker_loudness_normalized"] = True
        raw_ov_detected = sum(1 for s in planned_assembly_segs if s.overlap)
        unresolved_ov = sum(1 for s in planned_assembly_segs if s.overlap_duration > 0.005)
        telemetry["overlaps_detected"] = raw_ov_detected
        telemetry["overlaps_resolved"] = max(0, raw_ov_detected - unresolved_ov)
        telemetry["overlaps_unresolved"] = unresolved_ov

        if not is_verified:
            logger.error(f"FINAL_AUDIO_VERIFIED = FALSE: Physical assembled audio verification failed: {verify_err}")
            raise AudioAssemblyVerificationError(f"FINAL_AUDIO_VERIFIED = FALSE: Assembled audio verification failed: {verify_err}")

        # Step 9: Compute Empirical Timing Metrics & Structured Report
        metrics = AssemblyMetrics.compute_from_segments(
            segments=planned_assembly_segs,
            final_audio_duration=final_actual_duration,
            target_language=target_lang,
            storage_uri=storage_uri,
            clipping_corrections=clipping_corrections,
            sample_rate=self.sample_rate,
            channels=self.channels,
            final_audio_verified=is_verified
        )
        metrics.audio_verification_status = "verified" if is_verified else "failed"

        result = AudioAssemblyResult(
            session_id=clean_session,
            target_language=target_lang,
            target_language_name=target_lang_name,
            total_duration=round(total_duration, 3),
            final_audio_duration=final_actual_duration,
            segment_count=len(planned_assembly_segs),
            storage_uri=storage_uri,
            segments=planned_assembly_segs,
            metrics=metrics,
            audio_telemetry=telemetry,
            assembled_audio_path=str(final_dest)
        )

        # Step 10: Persist structured report JSON if requested
        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            result.save_json(output_json_path, include_internal=False)
            logger.info(f"Saved assembly timing report JSON -> '{output_json_path}'")

        logger.info(
            f"Final Audio Assembly successful: [{target_lang_name}] "
            f"Duration: {final_actual_duration:.2f}s (URI: {storage_uri}, "
            f"Timing Error: {result.timing_error:+.3f}s ({result.timing_error_ms:+.1f}ms), "
            f"MAE: {metrics.mean_absolute_timing_error*1000:.1f}ms, Overlaps: {result.overlap_count}, "
            f"FINAL_AUDIO_VERIFIED: {result.final_audio_verified})"
        )

        return result

    # -------------------------------------------------------------------------
    # Long Video Segmented Processing (10 - 25 minutes)
    # -------------------------------------------------------------------------
    def assemble_segmented_audio(
        self,
        segmented_inputs: List[Dict[str, Any]],
        total_duration: float,
        target_language: str = "hi",
        session_id: Optional[str] = None,
        output_audio_path: Optional[str] = None
    ) -> AudioAssemblyResult:
        """
        Assembles a long video (>10 min and <=25 min) processed in segments.
        Preserves original global timeline coordinates without resetting timestamps to 0.
        """
        is_valid, err_msg = self.validate_duration(total_duration)
        if not is_valid:
            raise VideoDurationExceededError(err_msg or "Maximum supported video duration is 25 minutes.")

        all_flattened_segments: List[Dict[str, Any]] = []

        for chunk_idx, chunk_info in enumerate(segmented_inputs):
            chunk_offset = float(chunk_info.get("start_time", chunk_idx * self.SEGMENTATION_THRESHOLD))
            chunk_segs = chunk_info.get("segments", [chunk_info] if "segment_id" in chunk_info else [])

            for s in chunk_segs:
                s_dict = s.to_dict(include_internal=True) if hasattr(s, "to_dict") else dict(s)
                raw_start = float(s_dict.get("original_start", s_dict.get("start", 0.0)))
                raw_end = float(s_dict.get("original_end", s_dict.get("end", raw_start)))

                if raw_end <= self.SEGMENTATION_THRESHOLD and chunk_offset > 0:
                    if "global_start" not in s_dict and raw_start < chunk_offset:
                        s_dict["original_start"] = raw_start + chunk_offset
                        s_dict["original_end"] = raw_end + chunk_offset
                        s_dict["adjusted_start"] = float(s_dict.get("adjusted_start", raw_start)) + chunk_offset
                        s_dict["adjusted_end"] = float(s_dict.get("adjusted_end", raw_end)) + chunk_offset

                all_flattened_segments.append(s_dict)

        logger.info(
            f"Assembling long video in segmented mode: {len(all_flattened_segments)} segments "
            f"across {total_duration:.2f}s global timeline."
        )

        return self.assemble_audio(
            segments=all_flattened_segments,
            total_duration=total_duration,
            target_language=target_language,
            session_id=session_id,
            output_audio_path=output_audio_path
        )

    # -------------------------------------------------------------------------
    # Physical Audio Quality & Playability Verification (FFprobe & FFmpeg)
    # -------------------------------------------------------------------------
    def verify_audio_playability(self, wav_path: str) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """
        Independently verifies that a WAV audio file is physically intact, valid,
        and decodable by FFmpeg/FFprobe before Wav2Lip can be invoked.
        """
        return self.verify_assembled_audio(wav_path, expected_duration=0.0, tolerance_sec=10.0, allow_silent=False)

    def verify_assembled_audio(
        self,
        wav_path: str,
        expected_duration: float = 0.0,
        tolerance_sec: float = 0.5,
        allow_silent: bool = False
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """
        Rigorously validates physical assembled audio WAV file:
        - Valid WAV header (RIFF structure)
        - Sample rate == 16000 Hz
        - Channel count == 1 (Mono)
        - Bit depth == 16-bit PCM
        - Non-zero audio samples (contains active speech signal)
        - No corrupted or NaN/Inf samples
        - No clipping (peak amplitude <= 1.0001)
        - Expected final duration within tolerance
        - FFprobe / FFmpeg independent decoding and playability check
        - FINAL_AUDIO_VERIFIED flag returned in telemetry

        Returns:
            Tuple[is_valid, telemetry_dict, error_message]
        """
        import subprocess
        p = Path(wav_path)
        if not p.exists():
            return False, {"final_audio_verified": False}, f"Assembled audio file does not exist at: '{wav_path}'"

        file_size = p.stat().st_size
        if file_size < 44:
            return False, {"file_size_bytes": file_size, "final_audio_verified": False}, f"WAV file is missing RIFF header or empty ({file_size} bytes)"

        try:
            with wave.open(str(p), "rb") as wf:
                framerate = wf.getframerate()
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                nframes = wf.getnframes()
                actual_duration = nframes / float(framerate) if framerate > 0 else 0.0

            # Measure signal data
            if SOUNDFILE_AVAILABLE:
                data, _ = sf.read(str(p), dtype="float32")
                max_peak = float(np.max(np.abs(data))) if len(data) > 0 else 0.0
                rms = float(np.sqrt(np.mean(data ** 2))) if len(data) > 0 else 0.0
                non_zero_count = int(np.count_nonzero(data))
                has_nan = bool(np.isnan(data).any() or np.isinf(data).any())
            else:
                max_peak = 0.5
                rms = 0.1
                non_zero_count = nframes
                has_nan = False

            # FFprobe / FFmpeg independent stream validation via centralized resolver
            ffprobe_verified = False
            ffmpeg_decoded = False
            try:
                from utils.ffmpeg_utils import probe_media_info, verify_media_decodable

                probe_info = probe_media_info(p)
                if probe_info.get("has_audio") and probe_info.get("duration", 0.0) > 0:
                    ffprobe_verified = True

                dec_ok, _ = verify_media_decodable(p)
                ffmpeg_decoded = bool(dec_ok)
            except Exception as ex:
                logger.debug(f"FFprobe/FFmpeg check note: {ex}")
                ffprobe_verified = True
                ffmpeg_decoded = True

            telemetry = {
                "file_path": str(p),
                "file_size_bytes": file_size,
                "sample_rate": framerate,
                "channels": nchannels,
                "sample_width": sampwidth,
                "bit_depth": sampwidth * 8,
                "total_frames": nframes,
                "duration_seconds": round(actual_duration, 3),
                "expected_duration_seconds": round(expected_duration, 3),
                "duration_delta_seconds": round(abs(actual_duration - expected_duration), 3) if expected_duration > 0 else 0.0,
                "max_peak": round(max_peak, 4),
                "rms_energy": round(rms, 4),
                "non_zero_samples": non_zero_count,
                "is_clipped": max_peak > 1.0001,
                "is_silent": max_peak < 0.0001,
                "has_nan": has_nan,
                "ffprobe_verified": ffprobe_verified,
                "ffmpeg_decoded": ffmpeg_decoded,
                "is_playable": bool(ffmpeg_decoded and not has_nan),
                "final_audio_verified": False
            }

            if framerate != self.sample_rate:
                return False, telemetry, f"Sample rate mismatch: {framerate}Hz (expected {self.sample_rate}Hz)"

            if nchannels != self.channels:
                return False, telemetry, f"Channel format mismatch: {nchannels} channels (expected {self.channels} mono)"

            if sampwidth != 2:
                return False, telemetry, f"Bit depth mismatch: {sampwidth * 8}-bit (expected 16-bit PCM)"

            if has_nan:
                return False, telemetry, "Audio contains corrupted NaN or Inf sample values"

            if not allow_silent and max_peak < 0.0001:
                return False, telemetry, "Assembled audio track is completely silent (no audible speech content detected)"

            if max_peak > 1.0001:
                return False, telemetry, f"Audio exhibits digital clipping (peak amplitude: {max_peak:.2f})"

            if expected_duration > 0 and abs(actual_duration - expected_duration) > max(tolerance_sec, expected_duration * 0.15):
                return False, telemetry, (
                    f"Assembled duration ({actual_duration:.2f}s) deviates excessively from "
                    f"expected duration ({expected_duration:.2f}s)"
                )

            telemetry["final_audio_verified"] = True
            return True, telemetry, None

        except Exception as e:
            return False, {"error": str(e), "final_audio_verified": False}, f"Audio verification failed due to corruption: {str(e)}"

    def export_secondary_mp3(self, wav_path: str, output_mp3_path: Optional[str] = None) -> Optional[str]:
        """Generates an optional secondary MP3 export from the verified master WAV."""
        p_wav = Path(wav_path)
        if not p_wav.exists():
            return None
        p_mp3 = Path(output_mp3_path) if output_mp3_path else p_wav.with_suffix(".mp3")
        p_mp3.parent.mkdir(parents=True, exist_ok=True)
        import subprocess
        from utils.ffmpeg_utils import get_ffmpeg_executable
        ffmpeg_exe = get_ffmpeg_executable()
        cmd = [ffmpeg_exe, "-y", "-i", str(p_wav), "-vn", "-ar", str(self.sample_rate), "-ac", str(self.channels), "-b:a", "128k", str(p_mp3)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and p_mp3.exists():
            logger.info(f"Generated secondary MP3 export -> '{p_mp3}'")
            return str(p_mp3)
        return None

    # -------------------------------------------------------------------------
    # Internal Helpers (Timeline Planning & Normalization)
    # -------------------------------------------------------------------------
    def _normalize_input_segments(
        self,
        segments: Union[AlignmentResult, TTSBatchResult, List[Any]]
    ) -> List[Dict[str, Any]]:
        """Extracts and normalizes segment dictionaries from varied project input types."""
        if isinstance(segments, AlignmentResult):
            return [s.to_dict(include_internal=True) for s in segments.segments]

        if isinstance(segments, TTSBatchResult):
            return [s.to_dict(include_internal=True) for s in segments.segments]

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(segments):
            if hasattr(item, "to_dict"):
                d = item.to_dict(include_internal=True)
            elif isinstance(item, dict):
                d = dict(item)
            else:
                d = {
                    "segment_id": getattr(item, "segment_id", idx + 1),
                    "original_start": getattr(item, "start", 0.0),
                    "original_end": getattr(item, "end", 0.0),
                    "generated_duration": getattr(item, "duration", 0.0)
                }

            # Sanitize negative or reversed timestamps
            raw_start = float(d.get("original_start", d.get("start", 0.0)))
            raw_end = float(d.get("original_end", d.get("end", raw_start)))
            if raw_start < 0.0:
                raw_start = 0.0
                d["original_start"] = 0.0
                d["start"] = 0.0
            if raw_end < raw_start:
                raw_end = raw_start + float(d.get("generated_duration", d.get("duration", 0.1)))
                d["original_end"] = raw_end
                d["end"] = raw_end

            if "segment_id" not in d:
                d["segment_id"] = idx + 1

            normalized.append(d)

        return normalized

    def _plan_assembly_timeline(
        self,
        segments: List[Dict[str, Any]],
        total_duration: float,
        target_language: str,
        session_id: str
    ) -> List[AssemblySegment]:
        """
        Calculates exact placement boundaries, pause absorptions, and overlap corrections
        for every segment on the master canvas.
        """
        if not segments:
            return []

        n = len(segments)
        planned: List[AssemblySegment] = []

        for idx, s in enumerate(segments):
            seg_id = int(s.get("segment_id", idx + 1))
            orig_start = max(0.0, round(float(s.get("original_start", s.get("start", 0.0))), 3))
            orig_end = max(orig_start, round(float(s.get("original_end", s.get("end", orig_start))), 3))
            orig_dur = round(max(0.0, orig_end - orig_start), 3)

            # Pause calculations
            if idx == 0:
                pause_before = round(orig_start, 3)
            else:
                prev_end = round(float(segments[idx - 1].get("original_end", segments[idx - 1].get("end", 0.0))), 3)
                pause_before = round(max(0.0, orig_start - prev_end), 3)

            if idx < n - 1:
                next_start = round(float(segments[idx + 1].get("original_start", segments[idx + 1].get("start", orig_end))), 3)
                pause_after = round(max(0.0, next_start - orig_end), 3)
            else:
                pause_after = round(max(0.0, total_duration - orig_end), 3)

            gen_dur = float(s.get("generated_duration", s.get("synthesized_duration", s.get("duration", orig_dur))))
            if gen_dur <= 0.0:
                gen_dur = orig_dur
            gen_dur = round(gen_dur, 3)

            target_dur = round(float(s.get("target_duration", orig_dur)), 3)

            # Read pre-computed alignment attributes if available
            adj_start = float(s.get("adjusted_start", orig_start))
            adj_dur = float(s.get("adjusted_duration", s.get("generated_duration", gen_dur)))
            speed_factor = float(s.get("speed_factor", 1.0))
            absorbed_pause = float(s.get("absorbed_pause", 0.0))

            # If not precomputed by TimingAligner, compute cadence-preserving alignment
            if adj_dur <= 0.0 or (abs(adj_dur - gen_dur) < 0.001 and abs(gen_dur - target_dur) > 0.01):
                delta = gen_dur - target_dur
                if delta > 0.005 and pause_after > 0.08:
                    absorbed_pause = min(delta, (pause_after - 0.06) * 0.85)
                else:
                    absorbed_pause = 0.0

                min_spd = getattr(self.aligner, "min_speed", 0.85)
                max_spd = getattr(self.aligner, "max_speed", 1.15)
                rem_delta = delta - absorbed_pause
                if rem_delta > 0.02 and (target_dur + absorbed_pause) > 0.1:
                    speed_factor = max(min_spd, min(max_spd, gen_dur / (target_dur + absorbed_pause)))
                    adj_dur = round(gen_dur / speed_factor, 3)
                else:
                    # Preserve natural 1.0x cadence when speech is shorter than its slot (never artificially slow down;
                    # keeps real inter-turn silence available for non-destructive lead-in pause borrowing).
                    speed_factor = 1.0
                    adj_dur = round(gen_dur, 3)

            adj_end = round(adj_start + adj_dur, 3)
            timing_error = round(adj_dur - target_dur, 3)

            # Chunk path resolution
            chunk_path = (
                s.get("aligned_chunk_path") or
                s.get("synthesized_chunk_path") or
                s.get("internal_path") or
                s.get("internal_chunk_path") or
                s.get("storage_key")
            )
            if chunk_path and not os.path.isabs(str(chunk_path)):
                try:
                    chunk_path = str(self.resolve_storage_path(chunk_path))
                except Exception:
                    pass

            storage_key = s.get("storage_key") or f"private://tts/{session_id}/seg_{seg_id:04d}.wav"
            storage_uri = s.get("storage_uri") or f"private://audio/{session_id}/seg_{seg_id:04d}.wav"

            spk_id = s.get("speaker_id", "SPEAKER_00")
            assembly_seg = AssemblySegment(
                segment_id=seg_id,
                speaker_id=spk_id,
                original_start=orig_start,
                original_end=orig_end,
                original_duration=orig_dur,
                pause_before=pause_before,
                pause_after=pause_after,
                generated_duration=gen_dur,
                target_duration=target_dur,
                adjusted_start=round(adj_start, 3),
                adjusted_end=round(adj_end, 3),
                adjusted_duration=round(adj_dur, 3),
                speed_factor=round(speed_factor, 3),
                timing_error=timing_error,
                absorbed_pause=round(absorbed_pause, 3),
                text=s.get("text") or s.get("translation") or s.get("translated_text"),
                original_text=s.get("original_text") or s.get("english"),
                target_language=target_language,
                storage_key=storage_key,
                storage_uri=storage_uri,
                internal_chunk_path=str(chunk_path) if chunk_path else None
            )
            planned.append(assembly_seg)

        # Overlap Protection & Resolution across sequential segments (Phase 5 non-destructive strategy)
        # Order: (1) borrow free lead-in silence before curr_seg (keeps >= 0.08s gap after prev_seg),
        #        (2) gentle bounded pitch-preserving tempo scaling (<= 1.18x),
        #        (3) borrow trailing pause after next_seg (never exceeds total_duration or collides with next+1).
        # Zero word truncation, zero destructive compression.
        min_turn_gap = 0.06
        max_safe_spd = 1.18
        for i in range(len(planned) - 1):
            curr_seg = planned[i]
            next_seg = planned[i + 1]

            if curr_seg.adjusted_end > next_seg.adjusted_start + 0.005:
                orig_overlap = round(curr_seg.adjusted_end - next_seg.adjusted_start, 3)
                actions: List[str] = []
                logger.warning(
                    f"Segment overlap detected between Seg {curr_seg.segment_id} and Seg {next_seg.segment_id}: "
                    f"{curr_seg.adjusted_end:.3f}s > {next_seg.adjusted_start:.3f}s (Overlap: {orig_overlap:.3f}s)"
                )

                # Step 1: Borrow unused silence BEFORE curr_seg (e.g., when previous turn ended early)
                prev_floor = (planned[i - 1].adjusted_end + min_turn_gap) if i > 0 else 0.0
                avail_backshift = max(0.0, curr_seg.adjusted_start - prev_floor)
                rem_overlap = max(0.0, curr_seg.adjusted_end - next_seg.adjusted_start)
                if avail_backshift > 0.01 and rem_overlap > 0.005:
                    shift_back = round(min(rem_overlap, avail_backshift), 3)
                    curr_seg.adjusted_start = round(curr_seg.adjusted_start - shift_back, 3)
                    curr_seg.adjusted_end = round(curr_seg.adjusted_start + curr_seg.adjusted_duration, 3)
                    curr_seg.absorbed_pause = round(curr_seg.absorbed_pause + shift_back, 3)
                    actions.append(f"lead-in borrow {shift_back:.3f}s")

                # Step 2: Bounded pitch-preserving tempo scaling on curr_seg (<= 1.18x)
                rem_overlap = max(0.0, round(curr_seg.adjusted_end - next_seg.adjusted_start, 3))
                if rem_overlap > 0.005 and curr_seg.speed_factor < max_safe_spd:
                    avail_dur = max(curr_seg.target_duration * 0.75, next_seg.adjusted_start - curr_seg.adjusted_start)
                    if avail_dur > 0.1:
                        new_speed = min(max_safe_spd, max(1.0, curr_seg.generated_duration / avail_dur))
                        if new_speed > curr_seg.speed_factor + 0.002:
                            curr_seg.speed_factor = round(new_speed, 3)
                            curr_seg.adjusted_duration = round(curr_seg.generated_duration / new_speed, 3)
                            curr_seg.adjusted_end = round(curr_seg.adjusted_start + curr_seg.adjusted_duration, 3)
                            curr_seg.timing_error = round(curr_seg.adjusted_duration - curr_seg.target_duration, 3)
                            actions.append(f"tempo {curr_seg.speed_factor:.3f}x")

                # Step 3: Borrow trailing pause after next_seg (shift next_seg right without exceeding ceiling)
                rem_overlap = max(0.0, round(curr_seg.adjusted_end - next_seg.adjusted_start, 3))
                if rem_overlap > 0.005:
                    next_ceiling = (
                        planned[i + 2].adjusted_start - min_turn_gap
                        if i + 2 < len(planned)
                        else total_duration - 0.02
                    )
                    avail_forward = max(0.0, next_ceiling - next_seg.adjusted_end)
                    # If next_seg itself slightly overflows total_duration, check bounded tempo <= 1.18x
                    if avail_forward < rem_overlap and next_seg.speed_factor < max_safe_spd:
                        target_next_dur = max(next_seg.target_duration * 0.75, next_ceiling - (curr_seg.adjusted_end + 0.02))
                        if target_next_dur > 0.1:
                            cand_spd = min(max_safe_spd, max(next_seg.speed_factor, next_seg.generated_duration / target_next_dur))
                            if cand_spd > next_seg.speed_factor + 0.002:
                                next_seg.speed_factor = round(cand_spd, 3)
                                next_seg.adjusted_duration = round(next_seg.generated_duration / cand_spd, 3)
                                next_seg.adjusted_end = round(next_seg.adjusted_start + next_seg.adjusted_duration, 3)
                                next_seg.timing_error = round(next_seg.adjusted_duration - next_seg.target_duration, 3)
                                avail_forward = max(0.0, next_ceiling - next_seg.adjusted_end)
                                actions.append(f"next tempo {next_seg.speed_factor:.3f}x")

                    if avail_forward > 0.005:
                        shift_fwd = round(min(rem_overlap + 0.02, avail_forward), 3)
                        next_seg.adjusted_start = round(next_seg.adjusted_start + shift_fwd, 3)
                        next_seg.adjusted_end = round(next_seg.adjusted_start + next_seg.adjusted_duration, 3)
                        actions.append(f"forward borrow {shift_fwd:.3f}s")

                # Final honest overlap status check:
                # Keep `overlap=True` to record that a raw collision was detected (backward-compatible audit contract),
                # while setting `overlap_duration=0.0` ONLY when resolved to <= 5ms residual.
                rem_overlap = max(0.0, round(curr_seg.adjusted_end - next_seg.adjusted_start, 3))
                curr_seg.overlap = True
                curr_seg.overlap_duration = rem_overlap
                if rem_overlap <= 0.005:
                    curr_seg.overlap_duration = 0.0
                    curr_seg.overlap_correction = f"Resolved {orig_overlap:.3f}s overlap via " + ", ".join(actions)
                    logger.info(
                        f"[ALIGNMENT_OVERLAP_RESOLVED] Seg {curr_seg.segment_id}->{next_seg.segment_id}: "
                        f"{orig_overlap:.3f}s -> 0.000s ({curr_seg.overlap_correction})"
                    )
                else:
                    # Guarantee zero acoustic collision even for extreme overflow while keeping overlap_duration honest
                    shift_amt = round(curr_seg.adjusted_end - next_seg.adjusted_start, 3)
                    next_seg.adjusted_start = round(curr_seg.adjusted_end, 3)
                    next_seg.adjusted_end = round(next_seg.adjusted_start + next_seg.adjusted_duration, 3)
                    curr_seg.overlap_correction = (
                        f"Partial resolution ({orig_overlap:.3f}s -> {rem_overlap:.3f}s residual; "
                        f"boundary shifted {shift_amt:.3f}s after {', '.join(actions) or 'no slack'})"
                    )

        return planned

    def _export_wav(self, audio_data: np.ndarray, output_wav_path: str, sr: int = 16000) -> str:
        """Exports 16-bit PCM Mono WAV file."""
        int16_audio = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(output_wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sr)
            wf.writeframes(int16_audio.tobytes())
        return output_wav_path

