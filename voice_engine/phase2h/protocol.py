"""Structured local job protocol & request validation for Phase 2H persistent worker.

Wraps the unmodified Phase 2G adapter contract. Zero PostgreSQL or Flask dependencies.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from voice_engine.phase2g.audio_validation import validate_reference_wav, validate_text_input
from voice_engine.phase2g.config import resolve_profile, validate_language


@dataclass
class SynthesisJobRequest:
    text: str
    language: str
    speaker_id: str
    reference_audio: str
    reference_text: str
    output_path: str
    duration_target: Optional[float] = None
    quality_profile: str = "balanced"
    normalize: bool = True
    trim_silence: bool = False
    seed: Optional[int] = None
    job_id: str = field(default_factory=lambda: f"job_{uuid.uuid4().hex[:10]}")
    submitted_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "language": self.language,
            "speaker_id": self.speaker_id,
            "reference_audio": self.reference_audio,
            "output_path": self.output_path,
            "duration_target": self.duration_target,
            "quality_profile": self.quality_profile,
            "normalize": self.normalize,
            "trim_silence": self.trim_silence,
            "seed": self.seed,
            "submitted_at": self.submitted_at,
        }


def validate_job_request(req: SynthesisJobRequest, *, bf16_supported: bool = True, allow_fp32_fallback: bool = False) -> Dict[str, Any]:
    """Validate a job request before enqueueing/executing on GPU.

    Raises typed Phase 2G exceptions on invalid language (incl. Punjabi), empty text,
    missing/bad speaker reference, forbidden profile (C5/C6/C7), or bad output path.
    """
    lang = validate_language(req.language)
    clean_text = validate_text_input(req.text, field_name="text")
    clean_ref_text = validate_text_input(req.reference_text, field_name="reference_text")
    if not isinstance(req.speaker_id, str) or not req.speaker_id.strip():
        from voice_engine.phase2g.exceptions import SpeakerIsolationError
        raise SpeakerIsolationError("speaker_id cannot be empty.")
    ref_meta = validate_reference_wav(req.reference_audio)
    if not req.output_path or not str(req.output_path).strip():
        raise ValueError("output_path cannot be empty.")
    out_p = Path(req.output_path)
    if out_p.suffix.lower() != ".wav":
        raise ValueError(f"output_path must end with '.wav', got: '{out_p.name}'.")
    if req.duration_target is not None:
        if not isinstance(req.duration_target, (int, float)) or req.duration_target <= 0:
            raise ValueError(f"duration_target must be positive seconds, got {req.duration_target!r}.")
    prof, fb = resolve_profile(
        req.quality_profile,
        bf16_supported=bf16_supported,
        allow_fp32_fallback=allow_fp32_fallback,
    )
    return {
        "language": lang,
        "text": clean_text,
        "reference_text": clean_ref_text,
        "reference_meta": ref_meta,
        "profile_id": prof.config_id,
        "precision_fallback_used": fb,
    }


@dataclass
class JobResult:
    job_id: str
    state: str  # QUEUED | RUNNING | SUCCEEDED | FAILED | REJECTED | THERMAL_ABORTED | CANCELLED
    submitted_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    adapter_result: Optional[Dict[str, Any]] = None
    queue_wait_ms: Optional[float] = None
    exec_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "queue_wait_ms": self.queue_wait_ms,
            "exec_ms": self.exec_ms,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "adapter_result": self.adapter_result,
        }
