"""
DubSync AI - Final Audio Assembly Data Models.
Provides structured data containers, timing reports, telemetry metrics,
and path obfuscation for the Final Audio Assembly Subsystem.
"""

import json
import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class AssemblySegment:
    """
    Structured timing report and alignment status for an individual assembled speech segment.
    External serialization (to_dict) never exposes raw local filesystem paths.
    """
    segment_id: int
    original_start: float
    original_end: float
    original_duration: float
    pause_before: float
    pause_after: float
    generated_duration: float
    target_duration: float
    adjusted_start: float
    adjusted_end: float
    adjusted_duration: float = 0.0
    speed_factor: float = 1.0
    timing_error: float = 0.0
    absorbed_pause: float = 0.0
    overlap: bool = False
    overlap_duration: float = 0.0
    overlap_correction: Optional[str] = None
    clipping_detected: bool = False
    clipping_gain_factor: float = 1.0
    intentional_silence_before: float = 0.0
    intentional_silence_after: float = 0.0
    text: Optional[str] = None
    original_text: Optional[str] = None
    target_language: Optional[str] = None
    storage_key: Optional[str] = None
    storage_uri: Optional[str] = None
    internal_chunk_path: Optional[str] = None
    speaker_id: str = "SPEAKER_00"

    def __post_init__(self):
        if self.original_duration <= 0.0 and self.original_end > self.original_start:
            self.original_duration = round(self.original_end - self.original_start, 3)
        if self.target_duration <= 0.0:
            self.target_duration = self.original_duration
        if self.adjusted_duration <= 0.0:
            self.adjusted_duration = round(self.adjusted_end - self.adjusted_start, 3) if self.adjusted_end > self.adjusted_start else self.generated_duration
        # timing_error defined as: generated_duration - target_duration (or adjusted_duration - target_duration)
        if self.timing_error == 0.0:
            self.timing_error = round(self.adjusted_duration - self.target_duration, 3)
        if self.intentional_silence_before <= 0.0:
            self.intentional_silence_before = self.pause_before
        if self.intentional_silence_after <= 0.0:
            self.intentional_silence_after = max(0.0, self.pause_after - self.absorbed_pause)

    @property
    def timing_error_ms(self) -> float:
        return round(self.timing_error * 1000.0, 1)

    @property
    def is_clipped(self) -> bool:
        return self.clipping_detected

    @property
    def is_overlapping(self) -> bool:
        return self.overlap

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        """
        Serializes segment to structured timing report dict.
        Hides raw host filesystem paths unless explicitly requested for internal use.
        """
        data = {
            "segment_id": self.segment_id,
            "speaker_id": self.speaker_id,
            "original_start": round(self.original_start, 3),
            "original_end": round(self.original_end, 3),
            "original_duration": round(self.original_duration, 3),
            "pause_before": round(self.pause_before, 3),
            "pause_after": round(self.pause_after, 3),
            "generated_duration": round(self.generated_duration, 3),
            "target_duration": round(self.target_duration, 3),
            "adjusted_start": round(self.adjusted_start, 3),
            "adjusted_end": round(self.adjusted_end, 3),
            "adjusted_duration": round(self.adjusted_duration, 3),
            "speed_factor": round(self.speed_factor, 3),
            "timing_error": round(self.timing_error, 3),
            "timing_error_ms": self.timing_error_ms,
            "absorbed_pause": round(self.absorbed_pause, 3),
            "overlap": self.overlap,
            "overlap_duration": round(self.overlap_duration, 3),
            "clipping_detected": self.clipping_detected,
            "clipping_gain_factor": round(self.clipping_gain_factor, 4),
            "intentional_silence_before": round(self.intentional_silence_before, 3),
            "intentional_silence_after": round(self.intentional_silence_after, 3)
        }

        if self.overlap_correction:
            data["overlap_correction"] = self.overlap_correction

        if self.text is not None:
            data["text"] = self.text
            data["translation"] = self.text
            data["translated_text"] = self.text

        if self.original_text is not None:
            data["original_text"] = self.original_text
            data["english"] = self.original_text

        if self.target_language is not None:
            data["target_language"] = self.target_language
            data["target_lang"] = self.target_language

        if self.storage_key:
            data["storage_key"] = self.storage_key

        if self.storage_uri:
            data["storage_uri"] = self.storage_uri

        if include_internal and self.internal_chunk_path:
            data["internal_chunk_path"] = self.internal_chunk_path

        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AssemblySegment":
        return cls(
            segment_id=int(data.get("segment_id", 1)),
            original_start=float(data.get("original_start", data.get("start", 0.0))),
            original_end=float(data.get("original_end", data.get("end", 0.0))),
            original_duration=float(data.get("original_duration", data.get("duration", 0.0))),
            pause_before=float(data.get("pause_before", 0.0)),
            pause_after=float(data.get("pause_after", 0.0)),
            generated_duration=float(data.get("generated_duration", data.get("synthesized_duration", 0.0))),
            target_duration=float(data.get("target_duration", data.get("original_duration", 0.0))),
            adjusted_start=float(data.get("adjusted_start", data.get("original_start", 0.0))),
            adjusted_end=float(data.get("adjusted_end", data.get("original_end", 0.0))),
            adjusted_duration=float(data.get("adjusted_duration", 0.0)),
            speed_factor=float(data.get("speed_factor", 1.0)),
            timing_error=float(data.get("timing_error", 0.0)),
            absorbed_pause=float(data.get("absorbed_pause", 0.0)),
            overlap=bool(data.get("overlap", False) or data.get("overlap_warning", False)),
            overlap_duration=float(data.get("overlap_duration", 0.0)),
            overlap_correction=data.get("overlap_correction"),
            clipping_detected=bool(data.get("clipping_detected", False)),
            clipping_gain_factor=float(data.get("clipping_gain_factor", 1.0)),
            intentional_silence_before=float(data.get("intentional_silence_before", 0.0)),
            intentional_silence_after=float(data.get("intentional_silence_after", 0.0)),
            text=data.get("text") or data.get("translation") or data.get("translated_text"),
            original_text=data.get("original_text") or data.get("english"),
            target_language=data.get("target_language") or data.get("target_lang"),
            storage_key=data.get("storage_key"),
            storage_uri=data.get("storage_uri"),
            internal_chunk_path=data.get("internal_chunk_path") or data.get("synthesized_chunk_path") or data.get("aligned_chunk_path")
        )


@dataclass
class AssemblyMetrics:
    """
    Measurable empirical timing metrics and quality summary for the final assembled audio track.
    Complies with all Timing Report requirements:
    - target_duration
    - generated_duration
    - timing_error (generated_duration - target_duration)
    - timing_error_ms
    - segment_count
    - overlap_count
    - clipped_segment_count
    - unexpected_silence_count
    - sample_rate
    - channels
    """
    total_segments: int = 0
    total_target_duration: float = 0.0
    total_generated_duration: float = 0.0
    total_adjusted_duration: float = 0.0
    total_original_speech_duration: float = 0.0
    total_silence_duration: float = 0.0
    mean_absolute_timing_error: float = 0.0   # MAE in seconds
    mean_absolute_timing_error_ms: float = 0.0
    rmse: float = 0.0                         # RMSE in seconds
    maximum_timing_error: float = 0.0         # Max absolute drift in seconds
    total_timing_drift: float = 0.0           # Cumulative drift in seconds
    drift_percentage: float = 0.0             # Cumulative drift percentage
    number_of_overlaps_detected: int = 0
    max_overlap_duration: float = 0.0
    number_of_clipping_corrections: int = 0
    unexpected_silence_count: int = 0
    speed_adjustment_count: int = 0
    pause_absorbed_count: int = 0
    synchronization_accuracy_score: float = 100.0
    final_audio_duration: float = 0.0
    target_language: str = "hi"
    storage_uri: Optional[str] = None
    audio_verification_status: str = "verified"
    sample_rate: int = 16000
    channels: int = 1
    final_audio_verified: bool = True
    timing_disclaimer: str = (
        "DubSync AI utilizes cadence-preserving pause absorption and bounded tempo scaling. "
        "Acoustic dubbing operates within realistic bounds; perfect frame-accurate phonetic "
        "synchronization is subject to natural linguistic syllable duration variations."
    )

    @property
    def target_duration(self) -> float:
        return round(self.total_target_duration, 3)

    @property
    def generated_duration(self) -> float:
        return round(self.final_audio_duration if self.final_audio_duration > 0 else self.total_generated_duration, 3)

    @property
    def timing_error(self) -> float:
        """Calculated clearly as: generated_duration - target_duration"""
        return round(self.generated_duration - self.target_duration, 3)

    @property
    def timing_error_ms(self) -> float:
        return round(self.timing_error * 1000.0, 1)

    @property
    def segment_count(self) -> int:
        return self.total_segments

    @property
    def overlap_count(self) -> int:
        return self.number_of_overlaps_detected

    @property
    def clipped_segment_count(self) -> int:
        return self.number_of_clipping_corrections

    def to_dict(self) -> Dict[str, Any]:
        return {
            # Canonical Timing Report Fields
            "target_duration": self.target_duration,
            "generated_duration": self.generated_duration,
            "timing_error": self.timing_error,
            "timing_error_ms": self.timing_error_ms,
            "segment_count": self.segment_count,
            "overlap_count": self.overlap_count,
            "clipped_segment_count": self.clipped_segment_count,
            "unexpected_silence_count": self.unexpected_silence_count,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "final_audio_verified": self.final_audio_verified,

            # Extended Metrics
            "total_segments": self.total_segments,
            "total_target_duration": round(self.total_target_duration, 3),
            "total_generated_duration": round(self.total_generated_duration, 3),
            "total_adjusted_duration": round(self.total_adjusted_duration, 3),
            "total_original_speech_duration": round(self.total_original_speech_duration, 3),
            "total_silence_duration": round(self.total_silence_duration, 3),
            "mean_absolute_timing_error": round(self.mean_absolute_timing_error, 3),
            "mean_absolute_timing_error_ms": round(self.mean_absolute_timing_error * 1000.0, 1),
            "rmse": round(self.rmse, 3),
            "maximum_timing_error": round(self.maximum_timing_error, 3),
            "total_timing_drift": round(self.total_timing_drift, 3),
            "drift_percentage": round(self.drift_percentage, 2),
            "number_of_overlaps_detected": self.number_of_overlaps_detected,
            "max_overlap_duration": round(self.max_overlap_duration, 3),
            "number_of_clipping_corrections": self.number_of_clipping_corrections,
            "speed_adjustment_count": self.speed_adjustment_count,
            "pause_absorbed_count": self.pause_absorbed_count,
            "synchronization_accuracy_score": round(self.synchronization_accuracy_score, 2),
            "final_audio_duration": round(self.final_audio_duration, 3),
            "target_language": self.target_language,
            "storage_uri": self.storage_uri,
            "audio_verification_status": self.audio_verification_status,
            "timing_disclaimer": self.timing_disclaimer
        }

    @classmethod
    def compute_from_segments(
        cls,
        segments: List[AssemblySegment],
        final_audio_duration: float = 0.0,
        total_silence_duration: float = 0.0,
        target_language: str = "hi",
        storage_uri: Optional[str] = None,
        clipping_corrections: int = 0,
        sample_rate: int = 16000,
        channels: int = 1,
        final_audio_verified: bool = True
    ) -> "AssemblyMetrics":
        if not segments:
            return cls(
                target_language=target_language,
                storage_uri=storage_uri,
                final_audio_duration=round(final_audio_duration, 3),
                sample_rate=sample_rate,
                channels=channels,
                final_audio_verified=final_audio_verified
            )

        errors = [abs(s.adjusted_duration - s.target_duration) for s in segments]
        squared_errors = [e ** 2 for e in errors]
        mae = sum(errors) / len(errors) if errors else 0.0
        rmse = math.sqrt(sum(squared_errors) / len(squared_errors)) if squared_errors else 0.0
        max_drift = max(errors) if errors else 0.0
        total_drift = sum(errors)

        tot_orig = sum(s.original_duration for s in segments)
        tot_target = sum(s.target_duration for s in segments)
        tot_gen = sum(s.generated_duration for s in segments)
        tot_adj = sum(s.adjusted_duration for s in segments)

        drift_pct = (abs(tot_adj - tot_orig) / tot_orig * 100.0) if tot_orig > 0.0 else 0.0
        avg_dur = tot_orig / len(segments) if segments else 1.0
        sync_score = max(0.0, min(100.0, 100.0 - (mae / max(avg_dur, 1.0) * 100.0)))

        speed_adj_count = sum(1 for s in segments if abs(s.speed_factor - 1.0) > 0.02)
        pause_abs_count = sum(1 for s in segments if s.absorbed_pause > 0.01)
        overlap_count = sum(1 for s in segments if s.overlap)
        max_overlap_dur = max([s.overlap_duration for s in segments], default=0.0)

        # Calculate unexpected silence
        unexpected_silence_count = 0
        for i in range(len(segments) - 1):
            curr_end = segments[i].adjusted_end
            next_start = segments[i + 1].adjusted_start
            gap = next_start - curr_end
            orig_pause = segments[i].pause_after
            if gap >= 2.0 or (gap > (orig_pause - segments[i].absorbed_pause) + 0.5 and gap > 0.5):
                unexpected_silence_count += 1

        silence_dur = total_silence_duration
        if silence_dur <= 0.0 and final_audio_duration > 0.0:
            silence_dur = max(0.0, final_audio_duration - tot_adj)

        return cls(
            total_segments=len(segments),
            total_target_duration=round(tot_target, 3),
            total_generated_duration=round(tot_gen, 3),
            total_adjusted_duration=round(tot_adj, 3),
            total_original_speech_duration=round(tot_orig, 3),
            total_silence_duration=round(silence_dur, 3),
            mean_absolute_timing_error=mae,
            rmse=rmse,
            maximum_timing_error=max_drift,
            total_timing_drift=total_drift,
            drift_percentage=drift_pct,
            number_of_overlaps_detected=overlap_count,
            max_overlap_duration=max_overlap_dur,
            number_of_clipping_corrections=clipping_corrections,
            unexpected_silence_count=unexpected_silence_count,
            speed_adjustment_count=speed_adj_count,
            pause_absorbed_count=pause_abs_count,
            synchronization_accuracy_score=sync_score,
            final_audio_duration=round(final_audio_duration, 3),
            target_language=target_language,
            storage_uri=storage_uri,
            sample_rate=sample_rate,
            channels=channels,
            final_audio_verified=final_audio_verified
        )


@dataclass
class AudioAssemblyResult:
    """
    Complete output container for the Final Audio Assembly Subsystem.
    Contains session metadata, segment reports, global timing metrics,
    physical audio telemetry, and safe opaque storage identifiers.
    """
    session_id: str
    target_language: str
    target_language_name: str
    total_duration: float
    final_audio_duration: float
    segment_count: int
    storage_uri: str
    segments: List[AssemblySegment] = field(default_factory=list)
    metrics: AssemblyMetrics = field(default_factory=AssemblyMetrics)
    audio_telemetry: Dict[str, Any] = field(default_factory=dict)
    assembled_audio_path: Optional[str] = None

    def __post_init__(self):
        if not self.storage_uri and self.session_id:
            self.storage_uri = f"private://audio/{self.session_id}/final_aligned_audio.wav"
        if self.metrics and not self.metrics.storage_uri:
            self.metrics.storage_uri = self.storage_uri

    @property
    def target_duration(self) -> float:
        return round(self.total_duration, 3)

    @property
    def generated_duration(self) -> float:
        return round(self.final_audio_duration, 3)

    @property
    def timing_error(self) -> float:
        return round(self.final_audio_duration - self.total_duration, 3)

    @property
    def timing_error_ms(self) -> float:
        return round((self.final_audio_duration - self.total_duration) * 1000.0, 1)

    @property
    def overlap_count(self) -> int:
        return self.metrics.number_of_overlaps_detected

    @property
    def clipped_segment_count(self) -> int:
        return self.metrics.number_of_clipping_corrections

    @property
    def unexpected_silence_count(self) -> int:
        return self.metrics.unexpected_silence_count

    @property
    def sample_rate(self) -> int:
        return int(self.audio_telemetry.get("sample_rate", self.metrics.sample_rate))

    @property
    def channels(self) -> int:
        return int(self.audio_telemetry.get("channels", self.metrics.channels))

    @property
    def final_audio_verified(self) -> bool:
        return self.metrics.final_audio_verified and self.metrics.audio_verification_status == "verified"

    def get_timing_report(self) -> Dict[str, Any]:
        """Returns the canonical Timing Report structure required by DubSync AI specifications."""
        return {
            "target_duration": self.target_duration,
            "generated_duration": self.generated_duration,
            "timing_error": self.timing_error,
            "timing_error_ms": self.timing_error_ms,
            "segment_count": self.segment_count,
            "overlap_count": self.overlap_count,
            "clipped_segment_count": self.clipped_segment_count,
            "unexpected_silence_count": self.unexpected_silence_count,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "final_audio_verified": self.final_audio_verified
        }

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        """
        Converts assembly result to dictionary for API responses.
        Never exposes raw local host filesystem paths unless include_internal=True.
        """
        data = {
            "session_id": self.session_id,
            "target_language": self.target_language,
            "target_language_name": self.target_language_name,
            "total_duration": round(self.total_duration, 3),
            "final_audio_duration": round(self.final_audio_duration, 3),
            "segment_count": len(self.segments),
            "storage_uri": self.storage_uri,
            "timing_report": self.get_timing_report(),
            "audio_telemetry": self.audio_telemetry,
            "timing_metrics": self.metrics.to_dict(),
            "segments": [s.to_dict(include_internal=include_internal) for s in self.segments]
        }
        if include_internal and self.assembled_audio_path:
            data["assembled_audio_path"] = self.assembled_audio_path
        return data

    def to_segments_report(self) -> List[Dict[str, Any]]:
        """Returns list of segment timing reports."""
        return [s.to_dict(include_internal=False) for s in self.segments]

    def save_json(self, output_path: str, include_internal: bool = False) -> str:
        """Persists structured timing report to JSON file."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_internal=include_internal), f, indent=2, ensure_ascii=False)
        return output_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioAssemblyResult":
        segs = [AssemblySegment.from_dict(s) for s in data.get("segments", [])]
        metrics_data = data.get("timing_metrics", {})
        metrics = AssemblyMetrics(
            total_segments=int(metrics_data.get("total_segments", len(segs))),
            total_target_duration=float(metrics_data.get("total_target_duration", 0.0)),
            total_generated_duration=float(metrics_data.get("total_generated_duration", 0.0)),
            total_adjusted_duration=float(metrics_data.get("total_adjusted_duration", 0.0)),
            total_original_speech_duration=float(metrics_data.get("total_original_speech_duration", 0.0)),
            total_silence_duration=float(metrics_data.get("total_silence_duration", 0.0)),
            mean_absolute_timing_error=float(metrics_data.get("mean_absolute_timing_error", 0.0)),
            mean_absolute_timing_error_ms=float(metrics_data.get("mean_absolute_timing_error_ms", 0.0)),
            rmse=float(metrics_data.get("rmse", 0.0)),
            maximum_timing_error=float(metrics_data.get("maximum_timing_error", 0.0)),
            total_timing_drift=float(metrics_data.get("total_timing_drift", 0.0)),
            drift_percentage=float(metrics_data.get("drift_percentage", 0.0)),
            number_of_overlaps_detected=int(metrics_data.get("number_of_overlaps_detected", metrics_data.get("overlap_count", 0))),
            max_overlap_duration=float(metrics_data.get("max_overlap_duration", 0.0)),
            number_of_clipping_corrections=int(metrics_data.get("number_of_clipping_corrections", metrics_data.get("clipped_segment_count", 0))),
            unexpected_silence_count=int(metrics_data.get("unexpected_silence_count", 0)),
            speed_adjustment_count=int(metrics_data.get("speed_adjustment_count", 0)),
            pause_absorbed_count=int(metrics_data.get("pause_absorbed_count", 0)),
            synchronization_accuracy_score=float(metrics_data.get("synchronization_accuracy_score", 100.0)),
            final_audio_duration=float(metrics_data.get("final_audio_duration", 0.0)),
            target_language=str(metrics_data.get("target_language", data.get("target_language", "hi"))),
            storage_uri=data.get("storage_uri"),
            audio_verification_status=str(metrics_data.get("audio_verification_status", "verified")),
            sample_rate=int(metrics_data.get("sample_rate", 16000)),
            channels=int(metrics_data.get("channels", 1)),
            final_audio_verified=bool(metrics_data.get("final_audio_verified", True)),
            timing_disclaimer=str(metrics_data.get("timing_disclaimer", ""))
        ) if metrics_data else AssemblyMetrics.compute_from_segments(segs, final_audio_duration=float(data.get("final_audio_duration", 0.0)))

        return cls(
            session_id=str(data.get("session_id", "")),
            target_language=str(data.get("target_language", "hi")),
            target_language_name=str(data.get("target_language_name", "Hindi")),
            total_duration=float(data.get("total_duration", 0.0)),
            final_audio_duration=float(data.get("final_audio_duration", 0.0)),
            segment_count=int(data.get("segment_count", len(segs))),
            storage_uri=str(data.get("storage_uri", "")),
            segments=segs,
            metrics=metrics,
            audio_telemetry=data.get("audio_telemetry", {}),
            assembled_audio_path=data.get("assembled_audio_path")
        )
