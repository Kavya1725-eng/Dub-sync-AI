import json
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class TranslatedSegment:
    """
    Standardized Translated Segment preserving timestamps, IDs, and bilingual texts:
    {
        "segment_id": 1,
        "start": 0.0,
        "end": 2.8,
        "english": "Welcome everyone.",
        "translation": "सभी का स्वागत है।",
        "target_language": "hi"
    }
    """
    segment_id: int
    start: float
    end: float
    english: str
    translation: str
    target_language: str
    words: List[Dict[str, Any]] = field(default_factory=list)
    synthesized_chunk_path: Optional[str] = None
    speaker_id: Optional[str] = None

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 2)

    def to_dict(self, include_compat: bool = True) -> Dict[str, Any]:
        """
        Serializes segment to dictionary matching expected structure:
        - segment_id
        - start
        - end
        - english
        - translation
        - target_language
        Also includes backward-compatible aliases (text, translated_text, target_lang, duration).
        """
        data = {
            "segment_id": self.segment_id,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "english": self.english,
            "translation": self.translation,
            "target_language": self.target_language
        }
        if self.speaker_id:
            data["speaker_id"] = self.speaker_id
        if include_compat:
            data["text"] = self.english
            data["translated_text"] = self.translation
            data["target_lang"] = self.target_language
            data["duration"] = self.duration
            if self.words:
                data["words"] = self.words
            if self.synthesized_chunk_path:
                data["synthesized_chunk_path"] = self.synthesized_chunk_path
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TranslatedSegment":
        return cls(
            segment_id=int(data.get("segment_id", 1)),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            english=data.get("english") or data.get("text", ""),
            translation=data.get("translation") or data.get("translated_text", ""),
            target_language=data.get("target_language") or data.get("target_lang", "hi"),
            words=data.get("words", []),
            synthesized_chunk_path=data.get("synthesized_chunk_path")
        )


@dataclass
class TranslationResult:
    """Container for full translation session output and segments."""
    source_language: str
    target_language: str
    target_language_name: str
    nllb_code: str
    model_name: str
    duration: float
    segments: List[TranslatedSegment] = field(default_factory=list)
    full_english: str = ""
    full_translation: str = ""

    def __post_init__(self):
        if not self.full_english and self.segments:
            self.full_english = " ".join(seg.english for seg in self.segments if seg.english)
        if not self.full_translation and self.segments:
            self.full_translation = " ".join(seg.translation for seg in self.segments if seg.translation)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_language": self.source_language,
            "target_language": self.target_language,
            "target_language_name": self.target_language_name,
            "nllb_code": self.nllb_code,
            "model_name": self.model_name,
            "duration": round(self.duration, 2),
            "segment_count": len(self.segments),
            "full_english": self.full_english,
            "full_translation": self.full_translation,
            "segments": [s.to_dict() for s in self.segments]
        }

    def to_segments_list(self) -> List[Dict[str, Any]]:
        """Returns standard list of segment dictionaries."""
        return [s.to_dict() for s in self.segments]

    def save_json(self, output_path: str) -> str:
        """Persists the translation output as structured JSON."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return output_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TranslationResult":
        segments = [
            TranslatedSegment.from_dict(s)
            for s in data.get("segments", [])
        ]
        return cls(
            source_language=data.get("source_language", "en"),
            target_language=data.get("target_language", "hi"),
            target_language_name=data.get("target_language_name", "Hindi"),
            nllb_code=data.get("nllb_code", "hin_Deva"),
            model_name=data.get("model_name", ""),
            duration=float(data.get("duration", 0.0)),
            segments=segments,
            full_english=data.get("full_english", ""),
            full_translation=data.get("full_translation", "")
        )
