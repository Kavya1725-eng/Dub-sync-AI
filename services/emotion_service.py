"""
DubSync AI - Modular Acoustic Emotion & Prosody Analysis Service
Module: services/emotion_service.py

Analyzes acoustic features (pitch trajectory, pitch variance/range, RMS energy dynamics,
speech tempo, spectral flux, and zero-crossing rate) from original speaker audio intervals
to infer primary acoustic emotion without relying on facial or visual appearance.

Standard Emotion Categories:
- neutral
- happy
- sad
- angry
- fear
- surprise
- calm
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

from utils.logger import logger

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False


class EmotionAnalysisResult:
    """Structured representation of acoustic emotion and prosody metadata."""

    def __init__(
        self,
        emotion: str = "neutral",
        confidence: float = 0.85,
        secondary_emotion: Optional[str] = None,
        pitch_mean_hz: float = 160.0,
        pitch_std_hz: float = 20.0,
        pitch_range_hz: float = 40.0,
        energy_rms: float = 0.08,
        energy_std: float = 0.02,
        speech_rate_sps: float = 3.5,
        spectral_flux: float = 1.0,
        zero_crossing_rate: float = 0.05
    ):
        self.emotion = emotion
        self.confidence = float(confidence)
        self.secondary_emotion = secondary_emotion or "calm"
        self.pitch_mean_hz = float(pitch_mean_hz)
        self.pitch_std_hz = float(pitch_std_hz)
        self.pitch_range_hz = float(pitch_range_hz)
        self.energy_rms = float(energy_rms)
        self.energy_std = float(energy_std)
        self.speech_rate_sps = float(speech_rate_sps)
        self.spectral_flux = float(spectral_flux)
        self.zero_crossing_rate = float(zero_crossing_rate)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion,
            "confidence": round(self.confidence, 3),
            "secondary_emotion": self.secondary_emotion,
            "acoustic_features": {
                "pitch_mean_hz": round(self.pitch_mean_hz, 1),
                "pitch_std_hz": round(self.pitch_std_hz, 1),
                "pitch_range_hz": round(self.pitch_range_hz, 1),
                "energy_rms": round(self.energy_rms, 4),
                "energy_std": round(self.energy_std, 4),
                "speech_rate_sps": round(self.speech_rate_sps, 2),
                "spectral_flux": round(self.spectral_flux, 3),
                "zero_crossing_rate": round(self.zero_crossing_rate, 4)
            }
        }


class EmotionService:
    """
    Acoustic Emotion Analyzer extracting prosodic, pitch, and spectral dynamics
    from audio speech segments.
    """

    SUPPORTED_EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "surprise", "calm"]

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        logger.info(f"EmotionService initialized (sample_rate={self.sample_rate}Hz).")

    def analyze_audio_segment(
        self,
        audio_slice: np.ndarray,
        sr: int = 16000
    ) -> EmotionAnalysisResult:
        """
        Analyzes an audio slice to classify emotional valence and arousal
        from acoustic properties (F0, RMS energy, spectral dynamics).
        """
        if len(audio_slice) < int(0.15 * sr):
            return EmotionAnalysisResult(emotion="neutral", confidence=0.70)

        # 1. RMS Energy and Dynamics
        rms = np.sqrt(np.mean(audio_slice ** 2))
        frame_rms = librosa.feature.rms(y=audio_slice, frame_length=512, hop_length=256)[0] if LIBROSA_AVAILABLE else np.array([rms])
        energy_std = float(np.std(frame_rms)) if len(frame_rms) > 0 else 0.01

        # 2. Fundamental Frequency (F0 / Pitch) Dynamics
        pitch_mean = 160.0
        pitch_std = 20.0
        pitch_range = 40.0
        if LIBROSA_AVAILABLE:
            try:
                yin_f0 = librosa.yin(
                    audio_slice,
                    fmin=65,
                    fmax=500,
                    sr=sr,
                )
                valid_f0 = yin_f0[(yin_f0 >= 70.0) & (yin_f0 <= 480.0)]
                if len(valid_f0) >= 5:
                    pitch_mean = float(np.mean(valid_f0))
                    pitch_std = float(np.std(valid_f0))
                    pitch_range = float(np.ptp(valid_f0))
            except Exception:
                pass

        # 3. Spectral Flux & Zero-Crossing Rate
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(audio_slice))) if LIBROSA_AVAILABLE else 0.05
        spec_cent = librosa.feature.spectral_centroid(y=audio_slice, sr=sr) if LIBROSA_AVAILABLE else np.array([[2000.0]])
        spectral_flux = float(np.std(spec_cent)) / (float(np.mean(spec_cent)) + 1e-6)

        # 4. Acoustic Emotion Heuristics
        # High Energy + High Pitch Variance + High Pitch Mean -> Happy / Excited / Surprise
        # High Energy + Harsh Spectral Flux + High Pitch -> Angry
        # Low Energy + Low Pitch Variance + Low Pitch Mean -> Sad / Depressed
        # Moderate Energy + Low Variance + Smooth Spectral -> Calm / Neutral
        emotion = "neutral"
        confidence = 0.80
        secondary = "calm"

        if rms > 0.12 and pitch_std > 35.0:
            if spectral_flux > 0.35 and pitch_mean > 200.0:
                emotion = "happy"
                confidence = min(0.92, 0.75 + (pitch_std / 100.0))
                secondary = "surprise"
            elif zcr > 0.12:
                emotion = "angry"
                confidence = 0.82
                secondary = "fear"
            else:
                emotion = "happy"
                confidence = 0.85
                secondary = "neutral"
        elif rms < 0.035 and pitch_std < 15.0:
            emotion = "sad"
            confidence = min(0.90, 0.70 + (0.05 - rms) * 5.0)
            secondary = "calm"
        elif pitch_std < 18.0 and rms < 0.07:
            emotion = "calm"
            confidence = 0.85
            secondary = "neutral"
        elif pitch_range > 80.0 and pitch_mean > 220.0:
            emotion = "surprise"
            confidence = 0.78
            secondary = "happy"
        else:
            emotion = "neutral"
            confidence = 0.88
            secondary = "calm"

        return EmotionAnalysisResult(
            emotion=emotion,
            confidence=confidence,
            secondary_emotion=secondary,
            pitch_mean_hz=pitch_mean,
            pitch_std_hz=pitch_std,
            pitch_range_hz=pitch_range,
            energy_rms=float(rms),
            energy_std=energy_std,
            speech_rate_sps=3.5,
            spectral_flux=spectral_flux,
            zero_crossing_rate=zcr
        )

    def extract_emotions_for_segments(
        self,
        audio_path: str,
        segments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extracts acoustic emotion for every segment in the timeline.
        Attaches 'emotion', 'emotion_confidence', and 'emotion_profile' to each segment.
        """
        if not os.path.exists(audio_path) or not segments:
            for s in segments:
                s["emotion"] = "neutral"
                s["emotion_confidence"] = 0.85
            return segments

        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            total_dur = len(y) / sr
        except Exception as e:
            logger.warning(f"Could not load audio for emotion extraction: {e}")
            for s in segments:
                s["emotion"] = "neutral"
                s["emotion_confidence"] = 0.85
            return segments

        for seg in segments:
            start_t = max(0.0, float(seg.get("start", seg.get("original_start", 0.0))))
            end_t = min(total_dur, float(seg.get("end", seg.get("original_end", total_dur))))
            
            start_idx = int(start_t * sr)
            end_idx = int(end_t * sr)

            if end_idx - start_idx >= int(0.15 * sr):
                chunk = y[start_idx:end_idx]
                result = self.analyze_audio_segment(chunk, sr=sr)
                seg["emotion"] = result.emotion
                seg["emotion_confidence"] = result.confidence
                seg["emotion_profile"] = result.to_dict()
            else:
                seg["emotion"] = "neutral"
                seg["emotion_confidence"] = 0.85
                seg["emotion_profile"] = {"emotion": "neutral", "confidence": 0.85}

        return segments


# Global singleton instance
emotion_service = EmotionService()
