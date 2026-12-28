import json
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class WordTimestamp:
    """Represents word-level timing precision."""
    word: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word": self.word,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "probability": round(self.probability, 3)
        }


@dataclass
class TranscriptSegment:
    """
    Standardized Transcript Segment matching required internal structure:
    [
        {
            "segment_id": 1,
            "start": 0.00,
            "end": 2.80,
            "text": "Welcome everyone."
        }
    ]
    """
    segment_id: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = field(default_factory=list)
    translated_text: Optional[str] = None
    synthesized_chunk_path: Optional[str] = None

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 2)

    def to_dict(self, include_words: bool = True) -> Dict[str, Any]:
        data = {
            "segment_id": self.segment_id,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "text": self.text.strip(),
            "duration": self.duration
        }
        if include_words and self.words:
            data["words"] = [w.to_dict() if isinstance(w, WordTimestamp) else w for w in self.words]
        if self.translated_text:
            data["translated_text"] = self.translated_text
        if self.synthesized_chunk_path:
            data["synthesized_chunk_path"] = self.synthesized_chunk_path
        return data


@dataclass
class TranscriptionResult:
    """Container for full ASR transcription metadata and segments."""
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptSegment] = field(default_factory=list)
    accent: str = "universal"
    full_text: str = ""

    def __post_init__(self):
        if not self.full_text and self.segments:
            self.full_text = " ".join(seg.text for seg in self.segments if seg.text)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "language_probability": round(self.language_probability, 3),
            "accent": self.accent,
            "duration": round(self.duration, 2),
            "full_text": self.full_text,
            "segment_count": len(self.segments),
            "segments": [s.to_dict() for s in self.segments]
        }

    def to_segments_list(self) -> List[Dict[str, Any]]:
        """Returns standard list of segment dictionaries."""
        return [s.to_dict() for s in self.segments]

    def save_json(self, output_path: str) -> str:
        """Persists the transcription output as structured JSON."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return output_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TranscriptionResult":
        segments = []
        for s in data.get("segments", []):
            words = [
                WordTimestamp(w["word"], w["start"], w["end"], w.get("probability", 1.0))
                for w in s.get("words", [])
            ]
            segments.append(TranscriptSegment(
                segment_id=s.get("segment_id", 1),
                start=s.get("start", 0.0),
                end=s.get("end", 0.0),
                text=s.get("text", ""),
                words=words,
                translated_text=s.get("translated_text"),
                synthesized_chunk_path=s.get("synthesized_chunk_path")
            ))
        return cls(
            language=data.get("language", "en"),
            language_probability=data.get("language_probability", 1.0),
            duration=data.get("duration", 0.0),
            segments=segments,
            accent=data.get("accent", "universal"),
            full_text=data.get("full_text", "")
        )
