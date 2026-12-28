import json
import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class SpeechRegion:
    """Represents an active voice interval detected by VAD and energy analysis."""
    start: float
    end: float
    duration: float = 0.0
    confidence: float = 1.0

    def __post_init__(self):
        if self.duration <= 0.0:
            self.duration = round(max(0.0, self.end - self.start), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "confidence": round(self.confidence, 3)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeechRegion":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            duration=float(data.get("duration", 0.0)),
            confidence=float(data.get("confidence", 1.0))
        )


@dataclass
class SilenceRegion:
    """Represents a silence/pause gap between speech regions."""
    start: float
    end: float
    duration: float = 0.0

    def __post_init__(self):
        if self.duration <= 0.0:
            self.duration = round(max(0.0, self.end - self.start), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SilenceRegion":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            duration=float(data.get("duration", 0.0))
        )


@dataclass
class SegmentAlignment:
    """
    Structured timing metadata for an individual speech segment.
    Preserves original start/end, pre/post pause durations, target duration,
    generated duration, and applied duration-adjustment strategy metrics.
    """
    segment_id: int
    original_start: float
    original_end: float
    original_duration: float
    pause_before: float
    pause_after: float
    generated_duration: float
    target_duration: float
    adjusted_duration: float = 0.0
    adjusted_start: float = 0.0
    adjusted_end: float = 0.0
    speed_factor: float = 1.0
    absorbed_pause: float = 0.0
    timing_error: float = 0.0
    status: str = "aligned"
    alignment_status: str = "aligned"
    overlap_warning: bool = False
    overlap_duration: float = 0.0
    speaker_id: str = "SPEAKER_00"
    text: Optional[str] = None
    original_text: Optional[str] = None
    target_language: Optional[str] = None
    synthesized_chunk_path: Optional[str] = None
    aligned_chunk_path: Optional[str] = None
    storage_key: Optional[str] = None
    storage_uri: Optional[str] = None

    def __post_init__(self):
        if self.original_duration <= 0.0 and self.original_end > self.original_start:
            self.original_duration = round(self.original_end - self.original_start, 3)
        if self.target_duration <= 0.0:
            self.target_duration = self.original_duration
        if self.adjusted_duration <= 0.0:
            self.adjusted_duration = self.generated_duration if self.generated_duration > 0.0 else self.target_duration
        if self.adjusted_start <= 0.0 and self.original_start > 0.0:
            self.adjusted_start = self.original_start
        if self.adjusted_end <= 0.0:
            self.adjusted_end = round(self.adjusted_start + self.adjusted_duration, 3)
        if self.timing_error == 0.0:
            self.timing_error = round(self.adjusted_duration - self.target_duration, 3)
        if not self.alignment_status:
            self.alignment_status = self.status

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        """
        Serializes to structured alignment dictionary conforming to DubSync specification.
        Never exposes raw filesystem paths unless include_internal=True.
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
            "adjusted_duration": round(self.adjusted_duration, 3),
            "adjusted_start": round(self.adjusted_start, 3),
            "adjusted_end": round(self.adjusted_end, 3),
            "speed_factor": round(self.speed_factor, 3),
            "absorbed_pause": round(self.absorbed_pause, 3),
            "timing_error": round(self.timing_error, 3),
            "status": self.status,
            "alignment_status": self.alignment_status,
            "overlap_warning": self.overlap_warning,
            "overlap_duration": round(self.overlap_duration, 3)
        }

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

        if include_internal:
            if self.synthesized_chunk_path:
                data["synthesized_chunk_path"] = self.synthesized_chunk_path
            if self.aligned_chunk_path:
                data["aligned_chunk_path"] = self.aligned_chunk_path

        return data

    def to_clean_dict(self) -> Dict[str, Any]:
        """Returns the minimal JSON schema requested in subsystem specifications."""
        return {
            "segment_id": self.segment_id,
            "original_start": round(self.original_start, 3),
            "original_end": round(self.original_end, 3),
            "original_duration": round(self.original_duration, 3),
            "pause_before": round(self.pause_before, 3),
            "pause_after": round(self.pause_after, 3),
            "generated_duration": round(self.generated_duration, 3),
            "target_duration": round(self.target_duration, 3)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SegmentAlignment":
        return cls(
            segment_id=int(data.get("segment_id", 1)),
            speaker_id=str(data.get("speaker_id", "SPEAKER_00")),
            original_start=float(data.get("original_start", data.get("start", 0.0))),
            original_end=float(data.get("original_end", data.get("end", 0.0))),
            original_duration=float(data.get("original_duration", data.get("duration", 0.0))),
            pause_before=float(data.get("pause_before", 0.0)),
            pause_after=float(data.get("pause_after", 0.0)),
            generated_duration=float(data.get("generated_duration", data.get("synthesized_duration", 0.0))),
            target_duration=float(data.get("target_duration", data.get("original_duration", 0.0))),
            adjusted_duration=float(data.get("adjusted_duration", 0.0)),
            adjusted_start=float(data.get("adjusted_start", data.get("original_start", 0.0))),
            adjusted_end=float(data.get("adjusted_end", data.get("original_end", 0.0))),
            speed_factor=float(data.get("speed_factor", 1.0)),
            absorbed_pause=float(data.get("absorbed_pause", 0.0)),
            timing_error=float(data.get("timing_error", 0.0)),
            status=str(data.get("status", "aligned")),
            alignment_status=str(data.get("alignment_status", data.get("status", "aligned"))),
            overlap_warning=bool(data.get("overlap_warning", False)),
            overlap_duration=float(data.get("overlap_duration", 0.0)),
            text=data.get("text") or data.get("translation") or data.get("translated_text"),
            original_text=data.get("original_text") or data.get("english"),
            target_language=data.get("target_language") or data.get("target_lang"),
            synthesized_chunk_path=data.get("synthesized_chunk_path"),
            aligned_chunk_path=data.get("aligned_chunk_path"),
            storage_key=data.get("storage_key"),
            storage_uri=data.get("storage_uri")
        )


@dataclass
class TimingMetrics:
    """
    Measurable timing metrics and empirical error report.
    Reports drift, MAE, RMSE, overlap protection, pause preservation errors,
    and disclaimer regarding bounded temporal synchronization.
    """
    total_segments: int = 0
    total_original_speech_duration: float = 0.0
    total_generated_speech_duration: float = 0.0
    total_adjusted_speech_duration: float = 0.0
    total_silence_duration: float = 0.0
    mean_absolute_error: float = 0.0  # seconds
    root_mean_squared_error: float = 0.0  # seconds
    max_drift: float = 0.0  # seconds
    total_timing_drift: float = 0.0  # seconds
    drift_percentage: float = 0.0  # percentage
    average_pause_preservation_error: float = 0.0
    max_pause_preservation_error: float = 0.0
    overlap_count: int = 0
    max_overlap_duration: float = 0.0
    unexpected_silence_count: int = 0
    speed_adjustment_count: int = 0
    pause_absorbed_count: int = 0
    synchronization_accuracy_score: float = 100.0  # empirical 0-100%
    audio_verification_status: str = "verified"
    storage_uri: Optional[str] = None
    timing_disclaimer: str = (
        "DubSync AI utilizes cadence-preserving pause absorption and bounded tempo scaling. "
        "Acoustic dubbing operates within realistic bounds; perfect frame-accurate phonetic "
        "synchronization is subject to natural linguistic syllable duration variations."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_segments": self.total_segments,
            "total_original_speech_duration": round(self.total_original_speech_duration, 3),
            "total_generated_speech_duration": round(self.total_generated_speech_duration, 3),
            "total_adjusted_speech_duration": round(self.total_adjusted_speech_duration, 3),
            "total_silence_duration": round(self.total_silence_duration, 3),
            "mean_absolute_error_seconds": round(self.mean_absolute_error, 3),
            "mean_absolute_error_ms": round(self.mean_absolute_error * 1000.0, 1),
            "root_mean_squared_error_seconds": round(self.root_mean_squared_error, 3),
            "max_drift_seconds": round(self.max_drift, 3),
            "total_timing_drift_seconds": round(self.total_timing_drift, 3),
            "drift_percentage": round(self.drift_percentage, 2),
            "average_pause_preservation_error": round(self.average_pause_preservation_error, 3),
            "max_pause_preservation_error": round(self.max_pause_preservation_error, 3),
            "overlap_count": self.overlap_count,
            "max_overlap_duration_seconds": round(self.max_overlap_duration, 3),
            "unexpected_silence_count": self.unexpected_silence_count,
            "speed_adjustment_count": self.speed_adjustment_count,
            "pause_absorbed_count": self.pause_absorbed_count,
            "synchronization_accuracy_score": round(self.synchronization_accuracy_score, 2),
            "audio_verification_status": self.audio_verification_status,
            "storage_uri": self.storage_uri,
            "timing_disclaimer": self.timing_disclaimer
        }

    @classmethod
    def compute_from_segments(
        cls,
        segments: List[SegmentAlignment],
        total_silence: float = 0.0,
        original_pauses: Optional[List[float]] = None
    ) -> "TimingMetrics":
        if not segments:
            return cls()

        errors = [abs(s.adjusted_duration - s.target_duration) for s in segments]
        squared_errors = [e ** 2 for e in errors]
        mae = sum(errors) / len(errors) if errors else 0.0
        rmse = math.sqrt(sum(squared_errors) / len(squared_errors)) if squared_errors else 0.0
        max_drift = max(errors) if errors else 0.0
        total_drift = sum(errors)

        tot_orig = sum(s.original_duration for s in segments)
        tot_gen = sum(s.generated_duration for s in segments)
        tot_adj = sum(s.adjusted_duration for s in segments)

        drift_pct = (abs(tot_adj - tot_orig) / tot_orig * 100.0) if tot_orig > 0.0 else 0.0
        sync_score = max(0.0, min(100.0, 100.0 - (mae / max(tot_orig / len(segments), 1.0) * 100.0)))

        speed_adj_count = sum(1 for s in segments if abs(s.speed_factor - 1.0) > 0.02)
        pause_abs_count = sum(1 for s in segments if s.absorbed_pause > 0.01)

        # Overlap and pause preservation calculations
        overlap_count = 0
        max_overlap_dur = 0.0
        pause_errors: List[float] = []
        unexpected_silence_count = 0

        for i in range(len(segments) - 1):
            curr_end = segments[i].adjusted_end
            next_start = segments[i + 1].adjusted_start
            gap = next_start - curr_end

            if gap < -0.005:
                overlap_count += 1
                ov_dur = abs(gap)
                if ov_dur > max_overlap_dur:
                    max_overlap_dur = ov_dur
            else:
                orig_pause = segments[i].pause_after
                pause_err = abs(gap - (orig_pause - segments[i].absorbed_pause))
                pause_errors.append(pause_err)
                if gap >= 2.0 or gap > (orig_pause - segments[i].absorbed_pause) + 0.5:
                    unexpected_silence_count += 1

        avg_pause_err = sum(pause_errors) / len(pause_errors) if pause_errors else 0.0
        max_pause_err = max(pause_errors) if pause_errors else 0.0

        return cls(
            total_segments=len(segments),
            total_original_speech_duration=tot_orig,
            total_generated_speech_duration=tot_gen,
            total_adjusted_speech_duration=tot_adj,
            total_silence_duration=total_silence,
            mean_absolute_error=mae,
            root_mean_squared_error=rmse,
            max_drift=max_drift,
            total_timing_drift=total_drift,
            drift_percentage=drift_pct,
            average_pause_preservation_error=avg_pause_err,
            max_pause_preservation_error=max_pause_err,
            overlap_count=overlap_count,
            max_overlap_duration=max_overlap_dur,
            unexpected_silence_count=unexpected_silence_count,
            speed_adjustment_count=speed_adj_count,
            pause_absorbed_count=pause_abs_count,
            synchronization_accuracy_score=sync_score
        )


@dataclass
class AlignmentResult:
    """
    Complete output container for the Pause-Aware Alignment subsystem.
    Contains speech regions, silence/pause regions, segment timing metadata,
    empirical timing error metrics, and aligned track status.
    """
    session_id: str
    total_duration: float
    total_speech_duration: float
    total_silence_duration: float
    speech_regions: List[SpeechRegion] = field(default_factory=list)
    silence_regions: List[SilenceRegion] = field(default_factory=list)
    segments: List[SegmentAlignment] = field(default_factory=list)
    metrics: TimingMetrics = field(default_factory=TimingMetrics)
    aligned_audio_path: Optional[str] = None
    storage_uri: Optional[str] = None

    def __post_init__(self):
        if not self.storage_uri and self.session_id:
            self.storage_uri = f"private://audio/{self.session_id}/aligned.wav"
        if self.metrics and not self.metrics.storage_uri:
            self.metrics.storage_uri = self.storage_uri

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        data = {
            "session_id": self.session_id,
            "total_duration": round(self.total_duration, 3),
            "total_speech_duration": round(self.total_speech_duration, 3),
            "total_silence_duration": round(self.total_silence_duration, 3),
            "speech_regions_count": len(self.speech_regions),
            "silence_regions_count": len(self.silence_regions),
            "segment_count": len(self.segments),
            "storage_uri": self.storage_uri,
            "speech_regions": [r.to_dict() for r in self.speech_regions],
            "silence_regions": [r.to_dict() for r in self.silence_regions],
            "segments": [s.to_dict(include_internal=include_internal) for s in self.segments],
            "timing_metrics": self.metrics.to_dict()
        }
        if include_internal and self.aligned_audio_path:
            data["aligned_audio_path"] = self.aligned_audio_path
        return data

    def to_segments_json(self) -> List[Dict[str, Any]]:
        """Returns standard list of segment timing metadata matching subsystem output requirements."""
        return [s.to_clean_dict() for s in self.segments]

    def save_json(self, output_path: str, include_internal: bool = False) -> str:
        """Persists structured alignment metadata to JSON file."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_internal=include_internal), f, indent=2, ensure_ascii=False)
        return output_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AlignmentResult":
        speech_regs = [SpeechRegion.from_dict(r) for r in data.get("speech_regions", [])]
        silence_regs = [SilenceRegion.from_dict(r) for r in data.get("silence_regions", [])]
        segs = [SegmentAlignment.from_dict(s) for s in data.get("segments", [])]
        metrics_data = data.get("timing_metrics", {})
        metrics = TimingMetrics(
            total_segments=int(metrics_data.get("total_segments", len(segs))),
            total_original_speech_duration=float(metrics_data.get("total_original_speech_duration", 0.0)),
            total_generated_speech_duration=float(metrics_data.get("total_generated_speech_duration", 0.0)),
            total_adjusted_speech_duration=float(metrics_data.get("total_adjusted_speech_duration", 0.0)),
            total_silence_duration=float(metrics_data.get("total_silence_duration", 0.0)),
            mean_absolute_error=float(metrics_data.get("mean_absolute_error_seconds", 0.0)),
            root_mean_squared_error=float(metrics_data.get("root_mean_squared_error_seconds", 0.0)),
            max_drift=float(metrics_data.get("max_drift_seconds", 0.0)),
            total_timing_drift=float(metrics_data.get("total_timing_drift_seconds", 0.0)),
            drift_percentage=float(metrics_data.get("drift_percentage", 0.0)),
            average_pause_preservation_error=float(metrics_data.get("average_pause_preservation_error", 0.0)),
            max_pause_preservation_error=float(metrics_data.get("max_pause_preservation_error", 0.0)),
            overlap_count=int(metrics_data.get("overlap_count", 0)),
            max_overlap_duration=float(metrics_data.get("max_overlap_duration_seconds", 0.0)),
            unexpected_silence_count=int(metrics_data.get("unexpected_silence_count", 0)),
            speed_adjustment_count=int(metrics_data.get("speed_adjustment_count", 0)),
            pause_absorbed_count=int(metrics_data.get("pause_absorbed_count", 0)),
            synchronization_accuracy_score=float(metrics_data.get("synchronization_accuracy_score", 100.0)),
            audio_verification_status=str(metrics_data.get("audio_verification_status", "verified")),
            storage_uri=data.get("storage_uri"),
            timing_disclaimer=str(metrics_data.get("timing_disclaimer", ""))
        ) if metrics_data else TimingMetrics.compute_from_segments(segs)

        return cls(
            session_id=str(data.get("session_id", "")),
            total_duration=float(data.get("total_duration", 0.0)),
            total_speech_duration=float(data.get("total_speech_duration", 0.0)),
            total_silence_duration=float(data.get("total_silence_duration", 0.0)),
            speech_regions=speech_regs,
            silence_regions=silence_regs,
            segments=segs,
            metrics=metrics,
            aligned_audio_path=data.get("aligned_audio_path"),
            storage_uri=data.get("storage_uri")
        )
