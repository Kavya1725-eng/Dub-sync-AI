import json
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class TTSSegmentInput:
    """
    Input structure for individual speech segment synthesis.
    """
    segment_id: int
    text: str
    target_language: str
    start: float = 0.0
    end: float = 0.0
    original_text: Optional[str] = None
    voice_config: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_lang: str = "hi") -> "TTSSegmentInput":
        from services.tts.exceptions import TTSValidationError

        if not isinstance(data, dict):
            raise TTSValidationError(f"Expected dictionary for segment input, got {type(data).__name__}.")
        if "segment_id" not in data or data.get("segment_id") is None:
            raise TTSValidationError("Missing required 'segment_id' in segment input data.")
        try:
            seg_id = int(data["segment_id"])
        except (ValueError, TypeError) as e:
            raise TTSValidationError(f"Invalid 'segment_id' value: {data.get('segment_id')}") from e

        return cls(
            segment_id=seg_id,
            text=str(data.get("translation") or data.get("translated_text") or data.get("text") or "").strip(),
            target_language=str(data.get("target_language") or data.get("target_lang") or default_lang),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            original_text=data.get("english") or data.get("text"),
            voice_config=data.get("voice_config")
        )


@dataclass
class TTSSegmentResult:
    """
    Synthesized segment output representing audio metadata and preserved boundaries.
    By design, external serialization (to_dict) does NOT expose raw local host paths.
    """
    segment_id: int
    text: str
    target_language: str
    duration: float
    audio_id: str
    storage_key: str
    audio_format: str = "wav"
    sample_rate: int = 16000
    channels: int = 1
    status: str = "completed"
    start: float = 0.0
    end: float = 0.0
    original_text: Optional[str] = None
    error_message: Optional[str] = None
    internal_path: Optional[str] = None
    synthesized_chunk_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def target_duration(self) -> float:
        """Original video segment duration (end - start)."""
        return round(max(0.0, self.end - self.start), 2)

    @property
    def duration_drift(self) -> float:
        """Difference between synthesized audio duration and target duration in seconds."""
        if self.target_duration > 0:
            return round(self.duration - self.target_duration, 2)
        return 0.0

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        """
        Serializes segment to dictionary.
        
        Args:
            include_internal: If False (default), absolute filesystem paths are hidden
                              and only opaque storage keys and IDs are exposed.
        """
        data = {
            "segment_id": self.segment_id,
            "text": self.text,
            "target_language": self.target_language,
            "duration": round(self.duration, 3),
            "audio_id": self.audio_id,
            "storage_key": self.storage_key,
            "audio_format": self.audio_format,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "status": self.status,
            "start": round(self.start, 2),
            "end": round(self.end, 2)
        }

        if self.original_text is not None:
            data["original_text"] = self.original_text
            # Backward-compatibility alias
            data["english"] = self.original_text

        # Backward compatibility aliases
        data["translated_text"] = self.text
        data["target_lang"] = self.target_language

        if self.error_message:
            data["error_message"] = self.error_message

        if include_internal:
            if self.internal_path:
                data["internal_path"] = self.internal_path
            if self.synthesized_chunk_path:
                data["synthesized_chunk_path"] = self.synthesized_chunk_path

        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TTSSegmentResult":
        from services.tts.exceptions import TTSValidationError

        if not isinstance(data, dict):
            raise TTSValidationError(f"Expected dictionary for segment result, got {type(data).__name__}.")
        if "segment_id" not in data or data.get("segment_id") is None:
            raise TTSValidationError("Missing required 'segment_id' in segment result data.")
        try:
            seg_id = int(data["segment_id"])
        except (ValueError, TypeError) as e:
            raise TTSValidationError(f"Invalid 'segment_id' value: {data.get('segment_id')}") from e

        return cls(
            segment_id=seg_id,
            text=str(data.get("text") or data.get("translated_text") or data.get("translation") or ""),
            target_language=str(data.get("target_language") or data.get("target_lang") or "hi"),
            duration=float(data.get("duration", 0.0)),
            audio_id=str(data.get("audio_id", "")),
            storage_key=str(data.get("storage_key", "")),
            audio_format=str(data.get("audio_format", "wav")),
            sample_rate=int(data.get("sample_rate", 16000)),
            channels=int(data.get("channels", 1)),
            status=str(data.get("status", "completed")),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            original_text=data.get("original_text") or data.get("english"),
            error_message=data.get("error_message"),
            internal_path=data.get("internal_path"),
            synthesized_chunk_path=data.get("synthesized_chunk_path")
        )


@dataclass
class TTSBatchResult:
    """
    Container for full batch text-to-speech synthesis metadata and segments.
    """
    session_id: str
    target_language: str
    target_language_name: str
    provider_name: str
    total_duration: float
    processing_time: float
    segment_count: int
    segments: List[TTSSegmentResult] = field(default_factory=list)
    storage_scope: str = "private"

    def to_dict(self, include_internal: bool = False) -> Dict[str, Any]:
        """
        Converts the batch result to dictionary. External callers do not receive raw filesystem paths.
        """
        return {
            "session_id": self.session_id,
            "target_language": self.target_language,
            "target_language_name": self.target_language_name,
            "provider_name": self.provider_name,
            "total_duration": round(self.total_duration, 3),
            "processing_time": round(self.processing_time, 3),
            "segment_count": len(self.segments),
            "storage_scope": self.storage_scope,
            "segments": [s.to_dict(include_internal=include_internal) for s in self.segments]
        }

    def to_segments_list(self, include_internal: bool = False) -> List[Dict[str, Any]]:
        """Returns standard list of segment dictionaries."""
        return [s.to_dict(include_internal=include_internal) for s in self.segments]

    def save_json(self, output_path: str, include_internal: bool = False) -> str:
        """Persists structured metadata to JSON file."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_internal=include_internal), f, indent=2, ensure_ascii=False)
        return output_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TTSBatchResult":
        segments = [
            TTSSegmentResult.from_dict(s)
            for s in data.get("segments", [])
        ]
        return cls(
            session_id=str(data.get("session_id", "")),
            target_language=str(data.get("target_language", "hi")),
            target_language_name=str(data.get("target_language_name", "Hindi")),
            provider_name=str(data.get("provider_name", "unknown")),
            total_duration=float(data.get("total_duration", 0.0)),
            processing_time=float(data.get("processing_time", 0.0)),
            segment_count=int(data.get("segment_count", len(segments))),
            segments=segments,
            storage_scope=str(data.get("storage_scope", "private"))
        )
