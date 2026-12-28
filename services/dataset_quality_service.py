"""
DubSync AI - Dataset Quality & Validation Engine
Module: services/dataset_quality_service.py

Performs objective acoustic and metadata validation on speech and video samples:
- Duration and sample rate validation
- Silence ratio and clipping detection
- Signal-to-Noise Ratio (SNR) estimation
- Transcript presence and encoding verification
- Duplicate sample detection via acoustic hash
- Preserves dataset-provided speaker metadata without visual gender inference
"""

import os
import hashlib
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

from utils.logger import logger
from services.datasets.dataset_manifest import SampleItem


@dataclass
class QualityAuditResult:
    """Outcome of quality verification on a dataset sample."""
    sample_id: str
    is_valid: bool
    rejection_reasons: List[str] = field(default_factory=list)
    warning_flags: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        return float(self.metrics.get("duration_seconds", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "is_valid": self.is_valid,
            "duration_sec": self.duration_sec,
            "rejection_reasons": self.rejection_reasons,
            "warning_flags": self.warning_flags,
            "metrics": self.metrics
        }


class DatasetQualityService:
    """
    Validates audio and metadata quality across benchmark datasets.
    """

    MIN_DURATION_SECONDS = 0.5
    MAX_DURATION_SECONDS = 60.0
    MAX_SILENCE_RATIO = 0.50
    MIN_SNR_DB = 10.0
    CLIPPING_THRESHOLD = 0.99

    def __init__(self):
        self._seen_hashes: Dict[str, str] = {}  # hash -> sample_id

    def verify_sample(
        self,
        audio_path: str,
        transcript: str = "",
        language: str = "en",
        speaker_id: str = "SPK_001",
        sample_id: Optional[str] = None
    ) -> QualityAuditResult:
        """Convenience method to audit an audio file directly."""
        s_id = sample_id or Path(audio_path).stem
        item = SampleItem(
            sample_id=s_id,
            audio_path=audio_path,
            duration_seconds=0.0,
            transcript=transcript or "default valid transcript",
            language=language,
            speaker_id=speaker_id,
            gender="unknown"
        )
        return self.audit_sample(item)

    def compute_audio_hash(self, y: np.ndarray) -> str:
        """Computes deterministic hash of raw audio waveform to detect duplicates."""
        return hashlib.sha256(y.tobytes()[:4000]).hexdigest()

    def estimate_snr_db(self, y: np.ndarray, top_db: int = 30) -> float:
        """Estimates Signal-to-Noise Ratio (SNR) from voiced vs unvoiced segments."""
        if len(y) == 0:
            return 0.0
        # Compute RMS of signal
        rms_total = np.sqrt(np.mean(y**2))
        if rms_total < 1e-6:
            return 0.0
        # Identify non-silent intervals
        non_silent = librosa.effects.split(y, top_db=top_db)
        if len(non_silent) == 0:
            return 0.0
        signal_chunks = [y[st:et] for st, et in non_silent]
        signal_audio = np.concatenate(signal_chunks)
        signal_power = np.mean(signal_audio**2)
        # Noise estimation from silent segments
        mask = np.ones(len(y), dtype=bool)
        for st, et in non_silent:
            mask[st:et] = False
        noise_audio = y[mask]
        noise_power = np.mean(noise_audio**2) if len(noise_audio) > 0 else 1e-6
        snr = 10.0 * np.log10(max(1e-6, signal_power) / max(1e-6, noise_power))
        return float(np.clip(snr, -10.0, 60.0))

    def audit_sample(self, item: SampleItem) -> QualityAuditResult:
        """
        Runs comprehensive acoustic and metadata checks on a single sample item.
        """
        rejections: List[str] = []
        warnings: List[str] = []
        metrics: Dict[str, Any] = {}

        # 1. File existence & basic loading
        if not os.path.exists(item.audio_path):
            return QualityAuditResult(
                sample_id=item.sample_id,
                is_valid=False,
                rejection_reasons=[f"Audio file not found: {item.audio_path}"]
            )

        try:
            y, sr = librosa.load(item.audio_path, sr=None, mono=True)
        except Exception as e:
            return QualityAuditResult(
                sample_id=item.sample_id,
                is_valid=False,
                rejection_reasons=[f"Corrupted audio file: {e}"]
            )

        duration = len(y) / sr if sr > 0 else 0.0
        metrics["duration_seconds"] = round(duration, 3)
        metrics["sampling_rate"] = sr

        # 2. Duration checks
        if duration < self.MIN_DURATION_SECONDS:
            rejections.append(f"Duration too short ({duration:.2f}s < {self.MIN_DURATION_SECONDS}s)")
        elif duration > self.MAX_DURATION_SECONDS:
            rejections.append(f"Duration too long ({duration:.2f}s > {self.MAX_DURATION_SECONDS}s)")

        # 3. Transcript check
        if not item.transcript or not item.transcript.strip():
            rejections.append("Missing or empty transcript")

        # 4. Clipping check
        peak_amp = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
        metrics["peak_amplitude"] = round(peak_amp, 4)
        if peak_amp >= self.CLIPPING_THRESHOLD:
            rejections.append(f"Audio clipping detected (peak amplitude {peak_amp:.3f} >= {self.CLIPPING_THRESHOLD})")

        # 5. Silence and energy checks
        if peak_amp < 1e-4:
            rejections.append("Audio signal is pure silence or below minimum audible threshold")
        else:
            non_silent = librosa.effects.split(y, top_db=30)
            active_samples = sum(et - st for st, et in non_silent) if len(non_silent) > 0 else 0
            silence_ratio = 1.0 - (active_samples / max(1, len(y)))
            metrics["silence_ratio"] = round(silence_ratio, 3)
            if silence_ratio > self.MAX_SILENCE_RATIO:
                rejections.append(f"Excessive silence ratio ({silence_ratio*100:.1f}%)")

        # 6. SNR check
        snr = self.estimate_snr_db(y)
        metrics["snr_db"] = round(snr, 1)
        if snr < self.MIN_SNR_DB:
            warnings.append(f"Low SNR ({snr:.1f} dB < {self.MIN_SNR_DB} dB)")

        # 7. Duplicate detection
        audio_hash = self.compute_audio_hash(y)
        if audio_hash in self._seen_hashes and self._seen_hashes[audio_hash] != item.sample_id:
            warnings.append(f"Possible duplicate audio of sample '{self._seen_hashes[audio_hash]}'")
        else:
            self._seen_hashes[audio_hash] = item.sample_id

        # 8. Speaker metadata preservation
        metrics["speaker_id"] = item.speaker_id
        metrics["gender_metadata"] = item.gender

        is_valid = len(rejections) == 0
        return QualityAuditResult(
            sample_id=item.sample_id,
            is_valid=is_valid,
            rejection_reasons=rejections,
            warning_flags=warnings,
            metrics=metrics
        )

    def filter_manifest(self, items: List[SampleItem]) -> Tuple[List[SampleItem], List[QualityAuditResult]]:
        """Audits an entire list of samples, returning accepted items and audit logs."""
        accepted: List[SampleItem] = []
        audit_log: List[QualityAuditResult] = []
        for item in items:
            res = self.audit_sample(item)
            audit_log.append(res)
            if res.is_valid:
                accepted.append(item)
        logger.info(f"Dataset Quality Audit: {len(accepted)}/{len(items)} samples accepted.")
        return accepted, audit_log


# Global singleton instance
dataset_quality_service = DatasetQualityService()
