import os
import io
import wave
import struct
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any

from utils.logger import logger
from models.alignment import SpeechRegion, SilenceRegion

try:
    import webrtcvad
    WEBRTC_VAD_AVAILABLE = True
except ImportError:
    webrtcvad = None
    WEBRTC_VAD_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    sf = None
    SOUNDFILE_AVAILABLE = False


class VADError(Exception):
    """Base exception for Voice Activity Detection errors."""
    pass


class VADService:
    """
    Module 3: Pause Detection & Silence Removal (WebRTC VAD + Librosa)
    
    Performs robust speech/silence segmentation using WebRTC VAD frame classification
    and Librosa energy envelope analysis on 16kHz mono audio. Accurately extracts
    speech intervals, silence/pause intervals, and energy profiles.
    """

    SUPPORTED_SAMPLE_RATES = {8000, 16000, 32000, 48000}
    VALID_FRAME_DURATIONS_MS = {10, 20, 30}

    def __init__(
        self,
        mode: int = 2,
        frame_duration_ms: int = 30,
        sample_rate: int = 16000,
        min_speech_duration_ms: int = 80,
        min_silence_duration_ms: int = 180,
        energy_top_db: float = 32.0
    ):
        """
        Initializes the VAD service.

        Args:
            mode: WebRTC VAD aggressiveness mode (0=least aggressive, 3=most aggressive).
            frame_duration_ms: Frame length in ms (10, 20, or 30).
            sample_rate: Target audio sample rate in Hz (default 16000).
            min_speech_duration_ms: Minimum speech duration to retain (filters transient clicks).
            min_silence_duration_ms: Minimum pause duration to qualify as a distinct pause.
            energy_top_db: Energy threshold below peak in dB for Librosa energy analysis.
        """
        self.mode = max(0, min(3, mode))
        self.frame_duration_ms = frame_duration_ms if frame_duration_ms in self.VALID_FRAME_DURATIONS_MS else 30
        self.sample_rate = sample_rate if sample_rate in self.SUPPORTED_SAMPLE_RATES else 16000
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.energy_top_db = energy_top_db

        self._vad = None
        if WEBRTC_VAD_AVAILABLE:
            try:
                self._vad = webrtcvad.Vad(self.mode)
            except Exception as e:
                logger.warning(f"Could not initialize WebRTC VAD instance: {e}")

    def _load_audio(
        self,
        audio_input: Union[str, Path, np.ndarray, bytes]
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Loads audio from file path, bytes, or numpy array.
        
        Returns:
            Tuple[float_audio, int16_audio, duration_seconds]
        """
        if isinstance(audio_input, (str, Path)):
            path_str = str(audio_input)
            if not os.path.exists(path_str):
                raise FileNotFoundError(f"Audio file not found: {path_str}")
            if os.path.getsize(path_str) == 0:
                raise VADError(f"Audio file is empty (0 bytes): {path_str}")

            # Try soundfile first (fastest)
            if SOUNDFILE_AVAILABLE:
                try:
                    data, sr = sf.read(path_str, dtype="float32")
                    if data.ndim > 1:
                        data = np.mean(data, axis=1)  # Convert to mono
                    if sr != self.sample_rate and LIBROSA_AVAILABLE:
                        data = librosa.resample(data, orig_sr=sr, target_sr=self.sample_rate)
                    float_audio = data
                except Exception:
                    float_audio = None
            else:
                float_audio = None

            # Fallback to librosa if soundfile failed
            if float_audio is None and LIBROSA_AVAILABLE:
                try:
                    float_audio, _ = librosa.load(path_str, sr=self.sample_rate, mono=True)
                except Exception as e:
                    logger.warning(f"Librosa load failed for {path_str}: {e}")

            # Fallback to wave module
            if float_audio is None:
                with wave.open(path_str, "rb") as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    raw_bytes = wf.readframes(n_frames)
                    if wf.getsampwidth() == 2:
                        int16_raw = np.frombuffer(raw_bytes, dtype=np.int16)
                    else:
                        int16_raw = np.zeros(n_frames, dtype=np.int16)
                    float_audio = (int16_raw / 32768.0).astype(np.float32)

        elif isinstance(audio_input, np.ndarray):
            if audio_input.dtype == np.int16:
                float_audio = (audio_input / 32768.0).astype(np.float32)
            else:
                float_audio = audio_input.astype(np.float32)
            if float_audio.ndim > 1:
                float_audio = np.mean(float_audio, axis=1)

        elif isinstance(audio_input, bytes):
            int16_arr = np.frombuffer(audio_input, dtype=np.int16)
            float_audio = (int16_arr / 32768.0).astype(np.float32)
        else:
            raise VADError(f"Unsupported audio input type: {type(audio_input)}")

        if len(float_audio) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int16), 0.0

        int16_audio = (np.clip(float_audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        duration_sec = len(float_audio) / float(self.sample_rate)
        return float_audio, int16_audio, duration_sec

    def detect_speech_and_silence(
        self,
        audio_input: Union[str, Path, np.ndarray, bytes],
        sample_rate: Optional[int] = None
    ) -> Tuple[List[SpeechRegion], List[SilenceRegion], float]:
        """
        Detects continuous speech regions and silence/pause gaps in the audio.
        Combines WebRTC VAD frame analysis with Librosa energy contours.

        Returns:
            Tuple[List[SpeechRegion], List[SilenceRegion], total_duration_seconds]
        """
        target_sr = sample_rate or self.sample_rate
        float_audio, int16_audio, total_duration = self._load_audio(audio_input)

        if total_duration <= 0.0 or len(int16_audio) == 0:
            return [], [], 0.0

        # Frame parameters for WebRTC VAD
        frame_len = int(target_sr * self.frame_duration_ms / 1000)
        num_frames = len(int16_audio) // frame_len

        # If audio is shorter than 1 frame (e.g. < 30ms)
        if num_frames == 0:
            is_silent = np.max(np.abs(float_audio)) < 0.01
            if is_silent:
                return [], [SilenceRegion(start=0.0, end=total_duration, duration=total_duration)], total_duration
            else:
                return [SpeechRegion(start=0.0, end=total_duration, duration=total_duration)], [], total_duration

        # 1. Compute frame-by-frame speech flags via WebRTC VAD
        frame_speech_flags = np.zeros(num_frames, dtype=bool)
        noise_floor_threshold = 120  # Int16 amplitude (~ -48 dB)

        for i in range(num_frames):
            start_sample = i * frame_len
            frame_chunk = int16_audio[start_sample:start_sample + frame_len]
            max_amp = np.max(np.abs(frame_chunk))

            if max_amp < noise_floor_threshold:
                frame_speech_flags[i] = False
            elif self._vad is not None:
                try:
                    frame_speech_flags[i] = self._vad.is_speech(frame_chunk.tobytes(), target_sr)
                except Exception:
                    frame_speech_flags[i] = max_amp >= 250
            else:
                frame_speech_flags[i] = max_amp >= 250

        # 2. Compute energy envelope via Librosa (if available) to enhance robustness
        if LIBROSA_AVAILABLE and len(float_audio) >= 512:
            try:
                # Compute RMS energy per frame
                hop_length = frame_len
                rms = librosa.feature.rms(y=float_audio, frame_length=min(1024, len(float_audio)), hop_length=hop_length)[0]
                if len(rms) > 0:
                    max_rms = np.max(rms)
                    if max_rms > 1e-6:
                        db_rms = librosa.amplitude_to_db(rms, ref=max_rms)
                        # Energy mask: frames within energy_top_db of max
                        energy_speech = (db_rms > -self.energy_top_db) & (rms > 0.002)
                        
                        # Blend WebRTC VAD and energy decisions
                        min_len = min(len(frame_speech_flags), len(energy_speech))
                        for idx in range(min_len):
                            # If high energy, treat as speech even if VAD missed unvoiced fricative
                            if energy_speech[idx] and np.max(np.abs(int16_audio[idx*frame_len:(idx+1)*frame_len])) > 300:
                                frame_speech_flags[idx] = True
                            # If near silence, ensure VAD didn't produce false positive
                            elif not energy_speech[idx] and db_rms[idx] < -(self.energy_top_db + 10.0):
                                frame_speech_flags[idx] = False
            except Exception as e:
                logger.debug(f"Librosa energy envelope refinement note: {e}")

        # 3. Post-process frame classifications (smoothing / bridging gaps)
        frame_dur_sec = self.frame_duration_ms / 1000.0
        min_silence_frames = max(1, int(self.min_silence_duration_ms / self.frame_duration_ms))
        min_speech_frames = max(1, int(self.min_speech_duration_ms / self.frame_duration_ms))

        smoothed_flags = np.copy(frame_speech_flags)

        # Bridge micro-silences inside speech (hangover effect)
        silence_count = 0
        silence_start = -1
        for i in range(len(smoothed_flags)):
            if not smoothed_flags[i]:
                if silence_count == 0:
                    silence_start = i
                silence_count += 1
            else:
                if 0 < silence_count < min_silence_frames and silence_start > 0:
                    # Bridge gap
                    smoothed_flags[silence_start:i] = True
                silence_count = 0
                silence_start = -1

        # Remove micro-speech bursts (transient clicks/noise)
        speech_count = 0
        speech_start = -1
        for i in range(len(smoothed_flags)):
            if smoothed_flags[i]:
                if speech_count == 0:
                    speech_start = i
                speech_count += 1
            else:
                if 0 < speech_count < min_speech_frames:
                    smoothed_flags[speech_start:i] = False
                speech_count = 0
                speech_start = -1
        if 0 < speech_count < min_speech_frames:
            smoothed_flags[speech_start:len(smoothed_flags)] = False

        # 4. Extract contiguous speech intervals
        speech_regions: List[SpeechRegion] = []
        in_speech = False
        seg_start = 0.0

        for i in range(len(smoothed_flags)):
            t_current = i * frame_dur_sec
            if smoothed_flags[i] and not in_speech:
                in_speech = True
                seg_start = max(0.0, t_current - 0.02)  # Slight 20ms lead-in padding
            elif not smoothed_flags[i] and in_speech:
                in_speech = False
                seg_end = min(total_duration, t_current + 0.02)  # Slight 20ms tail padding
                if seg_end > seg_start + 0.05:
                    speech_regions.append(SpeechRegion(
                        start=round(seg_start, 3),
                        end=round(seg_end, 3),
                        duration=round(seg_end - seg_start, 3)
                    ))

        if in_speech:
            seg_end = total_duration
            if seg_end > seg_start + 0.05:
                speech_regions.append(SpeechRegion(
                    start=round(seg_start, 3),
                    end=round(seg_end, 3),
                    duration=round(seg_end - seg_start, 3)
                ))

        # 5. Extract contiguous silence intervals
        silence_regions: List[SilenceRegion] = []
        if not speech_regions:
            # Entire audio is silence
            silence_regions.append(SilenceRegion(
                start=0.0,
                end=round(total_duration, 3),
                duration=round(total_duration, 3)
            ))
        else:
            # Check leading silence
            if speech_regions[0].start > 0.05:
                silence_regions.append(SilenceRegion(
                    start=0.0,
                    end=speech_regions[0].start,
                    duration=speech_regions[0].start
                ))

            # Check gaps between consecutive speech regions
            for idx in range(len(speech_regions) - 1):
                gap_start = speech_regions[idx].end
                gap_end = speech_regions[idx + 1].start
                if gap_end - gap_start >= 0.05:
                    silence_regions.append(SilenceRegion(
                        start=gap_start,
                        end=gap_end,
                        duration=gap_end - gap_start
                    ))

            # Check trailing silence
            if total_duration - speech_regions[-1].end > 0.05:
                silence_regions.append(SilenceRegion(
                    start=speech_regions[-1].end,
                    end=round(total_duration, 3),
                    duration=round(total_duration - speech_regions[-1].end, 3)
                ))

        return speech_regions, silence_regions, total_duration

    def detect_speech_regions(
        self,
        audio_input: Union[str, Path, np.ndarray, bytes],
        sample_rate: Optional[int] = None
    ) -> List[Dict[str, float]]:
        """Returns standard list of speech interval dictionaries."""
        speech_regs, _, _ = self.detect_speech_and_silence(audio_input, sample_rate)
        return [r.to_dict() for r in speech_regs]

    def detect_silence_regions(
        self,
        audio_input: Union[str, Path, np.ndarray, bytes],
        sample_rate: Optional[int] = None
    ) -> List[Dict[str, float]]:
        """Returns standard list of silence/pause interval dictionaries."""
        _, silence_regs, _ = self.detect_speech_and_silence(audio_input, sample_rate)
        return [r.to_dict() for r in silence_regs]

    def detect_pauses(self, audio_path: str) -> List[Dict[str, float]]:
        """
        Backwards-compatible wrapper returning detected pause/silence intervals.
        """
        return self.detect_silence_regions(audio_path)

    def get_voice_activity_profile(
        self,
        audio_input: Union[str, Path, np.ndarray, bytes]
    ) -> Dict[str, Any]:
        """
        Returns rich voice activity telemetry and duration summary.
        """
        speech_regs, silence_regs, total_dur = self.detect_speech_and_silence(audio_input)
        total_speech = sum(r.duration for r in speech_regs)
        total_silence = sum(r.duration for r in silence_regs)
        speech_ratio = (total_speech / total_dur) if total_dur > 0 else 0.0

        return {
            "total_duration": round(total_dur, 3),
            "total_speech_duration": round(total_speech, 3),
            "total_silence_duration": round(total_silence, 3),
            "speech_ratio": round(speech_ratio, 3),
            "speech_regions_count": len(speech_regs),
            "silence_regions_count": len(silence_regs),
            "speech_regions": [r.to_dict() for r in speech_regs],
            "silence_regions": [r.to_dict() for r in silence_regs]
        }

    def clean_background_noise(self, input_wav_path: str, output_cleaned_wav_path: str) -> str:
        """
        Applies bandpass filtering and acoustic noise attenuation to enhance speech clarity.
        """
        Path(output_cleaned_wav_path).parent.mkdir(parents=True, exist_ok=True)
        import subprocess
        from utils.ffmpeg_utils import get_ffmpeg_executable

        ffmpeg_exe = get_ffmpeg_executable()
        cmd = [
            ffmpeg_exe, "-y",
            "-i", str(input_wav_path),
            "-af", "highpass=f=80,lowpass=f=7500,afftdn=nf=-25",
            str(output_cleaned_wav_path)
        ]

        logger.info(f"Applying speech noise suppression filter -> '{output_cleaned_wav_path}'")
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            import shutil
            shutil.copy(input_wav_path, output_cleaned_wav_path)

        return output_cleaned_wav_path
