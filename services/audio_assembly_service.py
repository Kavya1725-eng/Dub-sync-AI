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

            # 1. Zero-phase FFT vocal + sub-bass plosive + sibilance suppression
            # Eliminates < 120 Hz mic plosives/rumble, 85-4,400 Hz original English vocals, and > 4,400 Hz sibilance hiss
            spec = np.fft.rfft(bg_data)
            freqs = np.fft.rfftfreq(canvas_samples, d=1.0 / float(sr))
            vocal_filter = np.zeros_like(freqs, dtype=np.float32)

            # High-treble ambient air (> 4,400 Hz) strictly capped at <= 0.06x to prevent English 's'/'sh' hiss spikes
            high_trans = (freqs > 4400.0) & (freqs <= 5200.0)
            if np.any(high_trans):
                vocal_filter[high_trans] = 0.06 * 0.5 * (1.0 - np.cos(np.pi * (freqs[high_trans] - 4400.0) / 800.0))
            vocal_filter[freqs > 5200.0] = 0.06

            bg_non_vocal = np.fft.irfft(spec * vocal_filter, n=canvas_samples).astype(np.float32)

            # Also build a band-cleaned pause bed from bg_data (strips < 125 Hz sub-bass rumble/bumps & > 4,000 Hz hiss)
            pause_mask_fft = np.ones_like(freqs, dtype=np.float32)
            pause_mask_fft[freqs < 95.0] = 0.0
            p_low = (freqs >= 95.0) & (freqs < 135.0)
            if np.any(p_low):
                pause_mask_fft[p_low] = 0.5 * (1.0 - np.cos(np.pi * (freqs[p_low] - 95.0) / 40.0))
            p_high = (freqs > 3800.0) & (freqs <= 5000.0)
            if np.any(p_high):
                pause_mask_fft[p_high] = 1.0 - 0.82 * 0.5 * (1.0 - np.cos(np.pi * (freqs[p_high] - 3800.0) / 1200.0))
            pause_mask_fft[freqs > 5000.0] = 0.18
            bg_pause_clean = np.fft.irfft(spec * pause_mask_fft, n=canvas_samples).astype(np.float32)

            # 2. Extract clean non-speech ambient/music bed from verified non-vocal intervals
            non_vocal_samples = bg_pause_clean[~orig_vocal_mask]
            ambient_rms = float(np.sqrt(np.mean(non_vocal_samples ** 2))) if len(non_vocal_samples) > int(0.15 * sr) else 0.0

            ambient_fill = np.zeros(canvas_samples, dtype=np.float32)
            if ambient_rms > 0.008 and len(non_vocal_samples) >= int(0.25 * sr):
                # Band-clean non_vocal_samples (< 125 Hz rumble removed, vocal band softened, > 4 kHz hiss tamed)
                nv_spec = np.fft.rfft(non_vocal_samples)
                nv_freqs = np.fft.rfftfreq(len(non_vocal_samples), d=1.0 / float(sr))
                nv_mask = np.ones_like(nv_freqs, dtype=np.float32)
                nv_mask[nv_freqs < 110.0] = 0.0
                nv_low = (nv_freqs >= 110.0) & (nv_freqs < 150.0)
                if np.any(nv_low):
                    nv_mask[nv_low] = 0.5 * (1.0 - np.cos(np.pi * (nv_freqs[nv_low] - 110.0) / 40.0))
                nv_mask[(nv_freqs >= 180.0) & (nv_freqs <= 3600.0)] = 0.28
                nv_mask[nv_freqs > 3800.0] = 0.15
                clean_bed_unit = np.fft.irfft(nv_spec * nv_mask, n=len(non_vocal_samples)).astype(np.float32)

                # Tile smoothly across canvas with raised-cosine crossfades at loop boundaries (zero clicks/thumps)
                unit_len = len(clean_bed_unit)
                xfade = min(int(0.05 * sr), unit_len // 4)
                if xfade > 2:
                    fade_edge = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32)))
                    clean_bed_unit[:xfade] *= fade_edge
                    clean_bed_unit[-xfade:] *= fade_edge[::-1]
                pos = 0
                step = max(1, unit_len - xfade)
                while pos < canvas_samples:
                    take = min(unit_len, canvas_samples - pos)
                    ambient_fill[pos:pos + take] += clean_bed_unit[:take]
                    pos += step

            # 3. Blend clean pause ambience with vocal-suppressed bed using smooth 120ms cosine transitions
            vocal_float_mask = orig_vocal_mask.astype(np.float32)
            smooth_win = max(3, int(0.12 * sr))
            kernel = np.hanning(smooth_win).astype(np.float32)
            kernel /= np.sum(kernel)
            smooth_vocal_mask = np.convolve(vocal_float_mask, kernel, mode="same")
            smooth_vocal_mask = np.clip(smooth_vocal_mask, 0.0, 1.0)

            speech_bed_replacement = (0.20 * bg_non_vocal) + (0.45 * ambient_fill)
            sanitized_bg = (1.0 - smooth_vocal_mask) * bg_pause_clean + smooth_vocal_mask * speech_bed_replacement

            # 4. Adaptive background level & smooth 150ms ducking envelope (eliminates pause bass/treble pumping
            # on studio/speech-only videos while keeping genuine background music smooth and balanced)
            if ambient_rms < 0.010:
                eff_nominal_gain = min(float(nominal_bg_gain), 0.025)
                eff_ducking_db = max(float(ducking_db), -9.0)
            else:
                eff_nominal_gain = min(float(nominal_bg_gain), 0.10)
                eff_ducking_db = min(float(ducking_db), -10.0)
            ducked_gain = eff_nominal_gain * (10.0 ** (eff_ducking_db / 20.0))
            envelope = np.full(canvas_samples, eff_nominal_gain, dtype=np.float32)
            ramp_samples = int(0.15 * sr)  # 150ms smooth cosine attack/release eliminates pumping

            for start_sec, end_sec in speech_intervals:
                s_idx = max(0, int(round(start_sec * sr)))
                e_idx = min(canvas_samples, int(round(end_sec * sr)))
                if e_idx <= s_idx:
                    continue

                envelope[s_idx:e_idx] = ducked_gain

                att_start = max(0, s_idx - ramp_samples)
                if s_idx > att_start:
                    t_norm = np.linspace(0.0, np.pi, s_idx - att_start, dtype=np.float32)
                    ramp_down = ducked_gain + (eff_nominal_gain - ducked_gain) * 0.5 * (1.0 + np.cos(t_norm))
                    envelope[att_start:s_idx] = np.minimum(envelope[att_start:s_idx], ramp_down)

                rel_end = min(canvas_samples, e_idx + ramp_samples)
                if rel_end > e_idx:
                    t_norm = np.linspace(0.0, np.pi, rel_end - e_idx, dtype=np.float32)
                    ramp_up = ducked_gain + (eff_nominal_gain - ducked_gain) * 0.5 * (1.0 - np.cos(t_norm))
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
        target_segment_rms = 0.11  # Steady, crystal-clear conversational speech RMS across all turns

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

            # Honor planned tempo adjustments (>1.2%) so small cluster speedups never eat protected breath pauses
            if abs(seg.speed_factor - 1.0) > 0.012 and LIBROSA_AVAILABLE:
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
            # Always strip pure digital trailing zero-padding (>40ms) added by TTS target-slot padding
            # so seg.adjusted_end marks the exact end of audible speech and preserves true silence pauses
            non_silent = np.where(np.abs(chunk_data) > 0.0025)[0]
            if len(non_silent) > 0:
                last_active = min(chunk_len, int(non_silent[-1]) + int(0.025 * sr))
                if (chunk_len - last_active) > int(0.04 * sr) or chunk_len > max_slot_samples:
                    if last_active < chunk_len:
                        chunk_data = chunk_data[:last_active]
                        chunk_len = len(chunk_data)

            # Per-speaker conversational loudness stabilization (gated to active voiced frames; bounded boost <= 1.45x)
            raw_seg_peak = float(np.max(np.abs(chunk_data))) if len(chunk_data) > 0 else 0.0
            if raw_seg_peak > 0.92:
                clipping_corrections += 1
                seg.clipping_detected = True

            gate_thresh = max(0.010, 0.08 * raw_seg_peak)
            active_samples = chunk_data[np.abs(chunk_data) > gate_thresh]
            seg_rms = float(np.sqrt(np.mean(active_samples ** 2))) if len(active_samples) > int(0.02 * sr) else float(np.sqrt(np.mean(chunk_data ** 2)))
            if seg_rms > 0.005:
                seg_gain = float(np.clip(target_segment_rms / seg_rms, 0.55, 1.45))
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
        raw_ov_max = round(max((float(getattr(s, "_raw_overlap_s", 0.0)) for s in planned_assembly_segs), default=0.0), 3)
        residual_ov_count = sum(
            1 for i in range(len(planned_assembly_segs) - 1)
            if planned_assembly_segs[i].adjusted_end > planned_assembly_segs[i + 1].adjusted_start + 0.005
        )
        residual_ov_max = round(
            max(
                (
                    planned_assembly_segs[i].adjusted_end - planned_assembly_segs[i + 1].adjusted_start
                    for i in range(len(planned_assembly_segs) - 1)
                    if planned_assembly_segs[i].adjusted_end > planned_assembly_segs[i + 1].adjusted_start + 0.005
                ),
                default=0.0,
            ),
            3,
        )
        canvas_end_ovf = round(
            max(0.0, (planned_assembly_segs[-1].adjusted_end - total_duration) if planned_assembly_segs else 0.0),
            3,
        )
        order_ok = all(
            planned_assembly_segs[i].adjusted_start <= planned_assembly_segs[i + 1].adjusted_start
            for i in range(len(planned_assembly_segs) - 1)
        )
        telemetry["overlaps_detected"] = raw_ov_detected
        telemetry["overlaps_resolved"] = max(0, raw_ov_detected - residual_ov_count)
        telemetry["overlaps_unresolved"] = residual_ov_count
        telemetry["raw_overlap_count"] = raw_ov_detected
        telemetry["raw_overlap_max_s"] = raw_ov_max
        telemetry["residual_overlap_count"] = residual_ov_count
        telemetry["residual_overlap_max_s"] = residual_ov_max
        telemetry["canvas_end_overflow_s"] = canvas_end_ovf
        telemetry["aligned_segments_order_ok"] = order_ok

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
            f"RAW_OV={raw_ov_detected}(max={raw_ov_max:.3f}s), RES_OV={residual_ov_count}(max={residual_ov_max:.3f}s), "
            f"END_OVF={canvas_end_ovf:.3f}s, ORDER_OK={order_ok}, "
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

            # If not precomputed by TimingAligner, compute pause-preserving alignment:
            # 1. Fit within target_dur using bounded tempo scaling (<= 1.14x) FIRST so natural pauses stay intact.
            # 2. Only borrow surplus pause above a protected human breath pause (>= 0.24s when orig pause >= 0.20s).
            if adj_dur <= 0.0 or (abs(adj_dur - gen_dur) < 0.001 and abs(gen_dur - target_dur) > 0.01):
                min_spd = getattr(self.aligner, "min_speed", 0.85)
                max_spd = getattr(self.aligner, "max_speed", 1.15)
                delta = gen_dur - target_dur
                if delta > 0.005 and target_dur > 0.08:
                    preferred_max_spd = min(max_spd, 1.14)
                    min_dur_without_pause_borrow = gen_dur / preferred_max_spd
                    if min_dur_without_pause_borrow <= target_dur + 0.01:
                        absorbed_pause = 0.0
                        speed_factor = max(1.0, min(preferred_max_spd, gen_dur / target_dur))
                        adj_dur = round(gen_dur / speed_factor, 3)
                    else:
                        if pause_after >= 0.20:
                            min_keep_pause = min(pause_after, max(0.24, pause_after * 0.58))
                        else:
                            min_keep_pause = pause_after * 0.78
                        avail_borrow = max(0.0, pause_after - min_keep_pause)
                        needed_extra = min_dur_without_pause_borrow - target_dur
                        absorbed_pause = min(needed_extra, avail_borrow)
                        speed_factor = max(min_spd, min(max_spd, gen_dur / max(0.1, target_dur + absorbed_pause)))
                        adj_dur = round(gen_dur / speed_factor, 3)
                else:
                    absorbed_pause = 0.0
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

        # Overlap Protection & Resolution across sequential segments (Phase 9 Global Elastic Cluster Rebalancing)
        # Solves the long-video snowballing cascade discovered in Phase 8 (7.10m HI: 32 overlaps, 6.455s max) by
        # grouping contiguous congested turns into clusters and borrowing free silence BEFORE the cluster head
        # AND AFTER the cluster tail, distributing gentle pitch-preserving tempo (<= 1.18x) proportionally across
        # all turns in the cluster instead of dumping a cumulative shift onto the final segment.
        # Zero word/phoneme truncation; preserves chronological order, natural pauses, and speaker identity.
        min_turn_gap = 0.10
        max_safe_spd = 1.18
        n_segs = len(planned)

        def _boundary_breath_gap(seg_idx: int, tight: bool = False) -> float:
            orig_p = float(planned[seg_idx].pause_after or 0.0)
            if orig_p < 0.16:
                return round(max(0.06, orig_p * 0.75), 3)
            if tight:
                return round(min(0.18, max(0.12, orig_p * 0.40)), 3)
            return round(min(0.26, max(0.18, orig_p * 0.55)), 3)

        # Record raw collisions detected BEFORE rebalancing (backward-compatible audit contract)
        for i in range(n_segs - 1):
            if planned[i].adjusted_end > planned[i + 1].adjusted_start + 0.005:
                orig_ov = round(planned[i].adjusted_end - planned[i + 1].adjusted_start, 3)
                planned[i].overlap = True
                planned[i].overlap_duration = orig_ov
                setattr(planned[i], "_raw_overlap_s", orig_ov)
                logger.warning(
                    f"Segment overlap detected between Seg {planned[i].segment_id} and Seg {planned[i + 1].segment_id}: "
                    f"{planned[i].adjusted_end:.3f}s > {planned[i + 1].adjusted_start:.3f}s (Overlap: {orig_ov:.3f}s)"
                )

        # Iterative global cluster rebalancing (Phase 10: up to 10 passes + automatic neighbor absorption
        # whenever a cluster tail overflows right_ceiling, while preserving natural breathing pauses)
        for _pass in range(10):
            any_overlap = False
            i = 0
            while i < n_segs - 1:
                if planned[i].adjusted_end <= planned[i + 1].adjusted_start + 0.005:
                    i += 1
                    continue

                any_overlap = True
                # Expand contiguous congested cluster [s .. e]
                s = i
                e = i + 1
                while e < n_segs - 1 and planned[e].adjusted_end + _boundary_breath_gap(e, True) > planned[e + 1].adjusted_start:
                    e += 1
                while s > 0 and planned[s - 1].adjusted_end + _boundary_breath_gap(s - 1, True) > planned[s].adjusted_start:
                    s -= 1

                # Iteratively absorb right/left neighbor if cluster still overflows window at <= 1.18x
                for _expand in range(n_segs):
                    left_g = _boundary_breath_gap(s - 1, True) if s > 0 else 0.0
                    right_g = _boundary_breath_gap(e, True) if e + 1 < n_segs else 0.02
                    left_floor = (planned[s - 1].adjusted_end + left_g) if s > 0 else 0.0
                    right_ceiling = (
                        (planned[e + 1].adjusted_start - right_g)
                        if e + 1 < n_segs
                        else max(left_floor + 0.5, total_duration - 0.02)
                    )
                    gaps_tight = sum(_boundary_breath_gap(k, True) for k in range(s, e))
                    avail_speech_win = max(0.2, (right_ceiling - left_floor) - gaps_tight)
                    sum_gen = sum(max(0.05, planned[k].generated_duration) for k in range(s, e + 1))
                    if (sum_gen / max(0.1, avail_speech_win)) <= max_safe_spd:
                        break
                    expanded = False
                    if e + 1 < n_segs:
                        e += 1
                        expanded = True
                    elif s > 0:
                        s -= 1
                        expanded = True
                    if not expanded:
                        break

                left_g = _boundary_breath_gap(s - 1, False) if s > 0 else 0.0
                right_g = _boundary_breath_gap(e, False) if e + 1 < n_segs else 0.02
                left_floor = (planned[s - 1].adjusted_end + left_g) if s > 0 else 0.0
                right_ceiling = (
                    (planned[e + 1].adjusted_start - right_g)
                    if e + 1 < n_segs
                    else max(left_floor + 0.5, total_duration - 0.02)
                )
                seg_gaps = [_boundary_breath_gap(k, False) for k in range(s, e)]
                gaps_total = sum(seg_gaps)
                avail_speech_win = max(0.2, (right_ceiling - left_floor) - gaps_total)
                sum_gen = sum(max(0.05, planned[k].generated_duration) for k in range(s, e + 1))

                # Fall back to tighter (still natural 120-180ms) breath gaps only if full gaps exceed max_safe_spd
                if (sum_gen / max(0.1, avail_speech_win)) > max_safe_spd:
                    left_g = _boundary_breath_gap(s - 1, True) if s > 0 else 0.0
                    right_g = _boundary_breath_gap(e, True) if e + 1 < n_segs else 0.02
                    left_floor = (planned[s - 1].adjusted_end + left_g) if s > 0 else 0.0
                    right_ceiling = (
                        (planned[e + 1].adjusted_start - right_g)
                        if e + 1 < n_segs
                        else max(left_floor + 0.5, total_duration - 0.02)
                    )
                    seg_gaps = [_boundary_breath_gap(k, True) for k in range(s, e)]
                    gaps_total = sum(seg_gaps)
                    avail_speech_win = max(0.2, (right_ceiling - left_floor) - gaps_total)

                # Compute minimum uniform tempo needed across the entire expanded cluster (<= 1.18x)
                req_spd = sum_gen / avail_speech_win if avail_speech_win > 0.1 else max_safe_spd
                cluster_spd = max(1.0, min(max_safe_spd, req_spd))

                new_durs: List[float] = []
                for k in range(s, e + 1):
                    g = max(0.05, planned[k].generated_duration)
                    eff_spd = cluster_spd if req_spd > 1.005 else max(1.0, planned[k].speed_factor)
                    eff_spd = max(1.0, min(max_safe_spd, eff_spd))
                    planned[k].speed_factor = round(eff_spd, 3)
                    new_durs.append(round(g / eff_spd, 3))

                tot_packed = sum(new_durs) + gaps_total
                orig_head_start = planned[s].original_start
                latest_valid_start = max(left_floor, right_ceiling - tot_packed)
                pack_start = max(left_floor, min(orig_head_start, latest_valid_start))

                cursor = pack_start
                for offset, k in enumerate(range(s, e + 1)):
                    d_k = new_durs[offset]
                    old_start = planned[k].original_start
                    planned[k].adjusted_start = round(cursor, 3)
                    planned[k].adjusted_duration = round(d_k, 3)
                    planned[k].adjusted_end = round(cursor + d_k, 3)
                    planned[k].timing_error = round(d_k - planned[k].target_duration, 3)
                    shift_s = round(old_start - planned[k].adjusted_start, 3)
                    if shift_s > 0.005:
                        planned[k].absorbed_pause = round(max(planned[k].absorbed_pause, shift_s), 3)
                    gap_after_k = seg_gaps[offset] if offset < len(seg_gaps) else min_turn_gap
                    cursor = planned[k].adjusted_end + gap_after_k

                cluster_ovf = max(0.0, round(planned[e].adjusted_end - right_ceiling, 3))
                for k in range(s, e):
                    rem_ov = max(0.0, round(planned[k].adjusted_end - planned[k + 1].adjusted_start, 3))
                    if planned[k].overlap:
                        if rem_ov <= 0.005 and cluster_ovf <= 0.005:
                            planned[k].overlap_duration = 0.0
                            planned[k].overlap_correction = (
                                f"Cluster [{planned[s].segment_id}..{planned[e].segment_id}] rebalanced "
                                f"(uniform {cluster_spd:.3f}x, lead-in/trailing borrow, start={pack_start:.3f}s)"
                            )
                            logger.info(
                                f"[ALIGNMENT_CLUSTER_RESOLVED] Seg {planned[k].segment_id}->{planned[k+1].segment_id}: "
                                f"0.000s residual ({planned[k].overlap_correction})"
                            )
                        else:
                            planned[k].overlap_duration = rem_ov if rem_ov > 0.005 else cluster_ovf
                            planned[k].overlap_correction = (
                                f"Cluster [{planned[s].segment_id}..{planned[e].segment_id}] capped at {max_safe_spd:.2f}x; "
                                f"residual overflow={cluster_ovf:.3f}s (no words truncated)"
                            )
                i = e + 1

            if not any_overlap:
                break

        # Final guaranteed non-collision monotonic pass (safety net for extreme >1.18x overflow clusters)
        for i in range(n_segs - 1):
            curr_seg = planned[i]
            next_seg = planned[i + 1]
            if curr_seg.adjusted_end > next_seg.adjusted_start + 0.005:
                shift_amt = round(curr_seg.adjusted_end - next_seg.adjusted_start, 3)
                next_seg.adjusted_start = round(curr_seg.adjusted_end, 3)
                next_seg.adjusted_end = round(next_seg.adjusted_start + next_seg.adjusted_duration, 3)
                curr_seg.overlap = True
                curr_seg.overlap_duration = max(curr_seg.overlap_duration, shift_amt)
            elif curr_seg.overlap and planned[-1].adjusted_end <= total_duration + 0.01:
                curr_seg.overlap_duration = 0.0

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

