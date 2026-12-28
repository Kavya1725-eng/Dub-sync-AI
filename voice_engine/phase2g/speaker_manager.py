"""Strict per-speaker reference isolation and CUDA reference-mel caching.

Guarantees:
- Stable speaker IDs keyed with SHA-256 fingerprints of reference WAV & text.
- NEVER silently substitutes one speaker's reference for another.
- Rejects cross-speaker binding drift unless explicitly invalidated first.
- Cleans up temporary WAV files created by `preprocess_ref_audio_text`.
- Explicit cache invalidation (`invalidate(speaker_id)` / `clear()`).
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torchaudio

from voice_engine.phase2g.audio_validation import validate_reference_wav, validate_text_input
from voice_engine.phase2g.config import TARGET_RMS_NORM, TARGET_SAMPLE_RATE
from voice_engine.phase2g.exceptions import ReferenceAudioError, SpeakerIsolationError


@dataclass
class SpeakerProfileEntry:
    speaker_id: str
    reference_audio: str
    audio_sha256: str
    reference_text: str
    text_sha256: str
    audio_meta: Dict[str, Any]
    ref_wav_frames: int
    ref_mel_frames: int
    ref_dur_s: float
    orig_rms: float
    mel_cuda: Optional[torch.Tensor]
    built_at_epoch: float
    hit_count: int = 0

    def public_metadata(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "reference_audio": self.reference_audio,
            "audio_sha256": self.audio_sha256,
            "text_sha256": self.text_sha256,
            "ref_wav_frames": self.ref_wav_frames,
            "ref_mel_frames": self.ref_mel_frames,
            "ref_dur_s": round(self.ref_dur_s, 4),
            "sample_rate": self.audio_meta["sample_rate"],
            "channels": self.audio_meta["channels"],
            "cache_hit_count": self.hit_count,
            "mel_cached_on_cuda": bool(self.mel_cuda is not None and self.mel_cuda.is_cuda),
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_speaker_id(speaker_id: str) -> str:
    if not isinstance(speaker_id, str):
        raise SpeakerIsolationError(f"speaker_id must be a string, got {type(speaker_id).__name__}.")
    sid = speaker_id.strip()
    if not sid:
        raise SpeakerIsolationError("speaker_id cannot be empty.")
    if any(ch in sid for ch in ("/", "\\", "..", "\x00")):
        raise SpeakerIsolationError(f"speaker_id contains invalid characters: '{speaker_id}'.")
    return sid


class SpeakerManager:
    """Manages isolated per-speaker reference validation and CUDA mel caching."""

    def __init__(self, *, hop_length: int = 256, target_sr: int = TARGET_SAMPLE_RATE, target_rms: float = TARGET_RMS_NORM):
        self.hop_length = hop_length
        self.target_sr = target_sr
        self.target_rms = target_rms
        self._cache: Dict[str, SpeakerProfileEntry] = {}
        self._audio_owner: Dict[str, str] = {}  # audio_sha256 -> speaker_id

    def list_speakers(self) -> list[str]:
        return sorted(self._cache.keys())

    def get_entry(self, speaker_id: str) -> Optional[SpeakerProfileEntry]:
        sid = validate_speaker_id(speaker_id)
        return self._cache.get(sid)

    def get_or_build(
        self,
        model: Any,
        speaker_id: str,
        reference_audio: str | Path,
        reference_text: str,
        *,
        device: str = "cuda",
        use_cache: bool = True,
        strict_isolation: bool = True,
    ) -> Tuple[SpeakerProfileEntry, bool, float]:
        """Validate speaker binding and return (entry, cache_hit, build_ms).

        Raises SpeakerIsolationError if:
        - `speaker_id` is invalid/empty,
        - an existing `speaker_id` is silently paired with a different reference WAV/text, or
        - a different `speaker_id` tries to reuse an identical reference WAV already bound to another speaker.
        """
        t0 = time.perf_counter()
        sid = validate_speaker_id(speaker_id)
        ref_txt = validate_text_input(reference_text, field_name="reference_text")
        if reference_audio is None or not str(reference_audio).strip():
            raise SpeakerIsolationError(
                f"Missing reference_audio for speaker '{sid}'. Silent speaker substitution is prohibited."
            )
        audio_meta = validate_reference_wav(reference_audio)
        ref_path = Path(audio_meta["path"])
        audio_sha = _sha256_file(ref_path)
        text_sha = _sha256_text(ref_txt)

        # Strict isolation check: prevent accidental cross-speaker reference substitution
        if strict_isolation:
            existing_owner = self._audio_owner.get(audio_sha)
            if existing_owner is not None and existing_owner != sid:
                raise SpeakerIsolationError(
                    f"Reference audio '{ref_path.name}' is already bound to speaker '{existing_owner}' "
                    f"and cannot be silently reused for '{sid}'."
                )

        existing = self._cache.get(sid)
        if existing is not None:
            same_audio = existing.audio_sha256 == audio_sha
            same_text = existing.text_sha256 == text_sha
            if same_audio and same_text and use_cache and existing.mel_cuda is not None:
                existing.hit_count += 1
                return existing, True, round((time.perf_counter() - t0) * 1000.0, 2)
            if strict_isolation and (not same_audio or not same_text):
                raise SpeakerIsolationError(
                    f"Speaker '{sid}' is already cached with a different reference binding. "
                    "Call invalidate(speaker_id) explicitly before changing its reference audio or transcript."
                )

        # Build CUDA reference mel via verified preprocess_ref_audio_text signature
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text

        tmp_wav_path: Optional[str] = None
        try:
            tmp_wav_path, rp_t = preprocess_ref_audio_text(str(ref_path), ref_txt)
            if rp_t and len(rp_t[-1].encode("utf-8")) == 1:
                rp_t = rp_t + " "
            aud, sr_a = torchaudio.load(tmp_wav_path)
            if aud.shape[0] > 1:
                aud = aud.mean(dim=0, keepdim=True)
            rms = float(torch.sqrt(torch.mean(torch.square(aud))))
            if rms < self.target_rms:
                aud = aud * (self.target_rms / max(rms, 1e-9))
            if sr_a != self.target_sr:
                aud = torchaudio.transforms.Resample(sr_a, self.target_sr)(aud)
            aud_dev = aud.to(device)
            with torch.inference_mode():
                mel = model.ema_model.mel_spec(aud_dev).permute(0, 2, 1).contiguous()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        except (ReferenceAudioError, SpeakerIsolationError):
            raise
        except Exception as exc:
            raise ReferenceAudioError(f"Failed to build reference mel for speaker '{sid}': {exc}") from exc
        finally:
            # Clean up temp WAV created by preprocess_ref_audio_text (delete=False)
            if tmp_wav_path and os.path.exists(tmp_wav_path):
                try:
                    os.remove(tmp_wav_path)
                except OSError:
                    pass

        entry = SpeakerProfileEntry(
            speaker_id=sid,
            reference_audio=str(ref_path),
            audio_sha256=audio_sha,
            reference_text=rp_t,
            text_sha256=text_sha,
            audio_meta=audio_meta,
            ref_wav_frames=int(aud_dev.shape[-1] // self.hop_length),
            ref_mel_frames=int(mel.shape[1]),
            ref_dur_s=float(aud_dev.shape[-1]) / float(self.target_sr),
            orig_rms=rms,
            mel_cuda=mel if use_cache else None,
            built_at_epoch=time.time(),
            hit_count=0,
        )
        if use_cache:
            self._cache[sid] = entry
            self._audio_owner[audio_sha] = sid
        return entry, False, round((time.perf_counter() - t0) * 1000.0, 2)

    def invalidate(self, speaker_id: Optional[str] = None) -> int:
        """Explicitly invalidate one speaker or all cached reference mel tensors."""
        removed = 0
        if speaker_id is None:
            removed = len(self._cache)
            for entry in self._cache.values():
                entry.mel_cuda = None
            self._cache.clear()
            self._audio_owner.clear()
        else:
            sid = validate_speaker_id(speaker_id)
            entry = self._cache.pop(sid, None)
            if entry is not None:
                entry.mel_cuda = None
                self._audio_owner.pop(entry.audio_sha256, None)
                removed = 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return removed

    def clear(self) -> int:
        return self.invalidate(None)
