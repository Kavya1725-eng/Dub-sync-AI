"""
DubSync AI - Persistent Speaker Voice Registry & Acoustic Routing Engine
Module: services/voice_cloning/speaker_voice_registry.py

Maintains persistent, cross-segment speaker voice bindings and acoustic metadata:
- global_speaker_id (e.g. 'SPEAKER_00', 'SPEAKER_01')
- source_speaker_embedding (64-dim MFCC/spectral embedding)
- voice_profile (acoustic properties: F0, spectral centroid, timbre, speaking rate)
- target_language ('hi' or 'kn')
- target_voice_id (e.g. 'hi_female_01', 'hi_female_02', 'kn_male_01', etc.)
- voice_gender / voice_style
- emotion_profile (emotion, emotion_confidence, pitch_variance, energy_dynamics)
- reference_audio_path
- confidence
- created_at / updated_at

CRITICAL REQUIREMENTS:
1. global_speaker_id is strictly independent from visual face_track_id.
2. Voice assignment is determined strictly from acoustic characteristics (F0, spectral centroid,
   MFCC embeddings, timbre), NEVER from visual body or face appearance.
3. Persistent across all video partitions (10m + 10m + 5m) for the complete job lifetime.
"""

import os
import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime, timezone

from services.tts.voice_registry import VoiceProfile, voice_registry
from utils.logger import logger


class SpeakerVoiceRecord:
    """Represents a persistent speaker voice profile and acoustic binding."""

    def __init__(
        self,
        global_speaker_id: str,
        source_speaker_embedding: Optional[List[float]] = None,
        voice_profile: Optional[Dict[str, Any]] = None,
        target_language: str = "hi",
        target_voice_id: str = "hi_female_01",
        voice_gender: str = "female",
        voice_style: str = "conversational",
        emotion_profile: Optional[Dict[str, Any]] = None,
        reference_audio_path: Optional[str] = None,
        confidence: float = 1.0,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None
    ):
        self.global_speaker_id = global_speaker_id
        self.source_speaker_embedding = source_speaker_embedding or []
        self.voice_profile = voice_profile or {}
        self.target_language = target_language.lower()
        self.target_voice_id = target_voice_id
        self.voice_gender = voice_gender.lower() if voice_gender in ("male", "female") else "female"
        self.voice_style = voice_style
        self.emotion_profile = emotion_profile or {"emotion": "neutral", "confidence": 0.85}
        self.reference_audio_path = reference_audio_path
        self.confidence = float(confidence)
        now_iso = datetime.now(timezone.utc).isoformat()
        self.created_at = created_at or now_iso
        self.updated_at = updated_at or now_iso

    def to_dict(self) -> Dict[str, Any]:
        return {
            "global_speaker_id": self.global_speaker_id,
            "source_speaker_embedding_dim": len(self.source_speaker_embedding),
            "source_speaker_embedding": self.source_speaker_embedding,
            "voice_profile": self.voice_profile,
            "target_language": self.target_language,
            "target_voice_id": self.target_voice_id,
            "voice_gender": self.voice_gender,
            "voice_style": self.voice_style,
            "emotion_profile": self.emotion_profile,
            "reference_audio_path": self.reference_audio_path,
            "confidence": round(self.confidence, 3),
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeakerVoiceRecord":
        return cls(
            global_speaker_id=data.get("global_speaker_id", "SPEAKER_00"),
            source_speaker_embedding=data.get("source_speaker_embedding", []),
            voice_profile=data.get("voice_profile", {}),
            target_language=data.get("target_language", "hi"),
            target_voice_id=data.get("target_voice_id", "hi_female_01"),
            voice_gender=data.get("voice_gender", "female"),
            voice_style=data.get("voice_style", "conversational"),
            emotion_profile=data.get("emotion_profile", {}),
            reference_audio_path=data.get("reference_audio_path"),
            confidence=data.get("confidence", 1.0),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at")
        )


class SpeakerVoiceRegistry:
    """
    Central persistent speaker registry managing acoustic speaker identities,
    voice assignments, and cross-segment continuity.
    """

    def __init__(self):
        # job_id -> { speaker_id -> SpeakerVoiceRecord }
        self._jobs: Dict[str, Dict[str, SpeakerVoiceRecord]] = {}

    def register_or_update_speaker(
        self,
        job_id: str,
        speaker_id: str,
        target_language: str = "hi",
        embedding: Optional[Union[np.ndarray, List[float]]] = None,
        f0_mean: float = 0.0,
        spectral_centroid: float = 0.0,
        gender: Optional[str] = None,
        confidence: float = 0.85,
        reference_audio_path: Optional[str] = None,
        emotion_profile: Optional[Dict[str, Any]] = None,
        speaker_index: int = 0,
        voice_override: Optional[str] = None
    ) -> SpeakerVoiceRecord:
        """
        Registers a speaker with their acoustic profile and assigns a deterministic target voice.
        If already registered for this job, updates acoustic profile while preserving assigned voice identity.
        """
        if job_id not in self._jobs:
            self._jobs[job_id] = {}

        now_iso = datetime.now(timezone.utc).isoformat()
        t_lang = "hi" if target_language.lower().startswith("hi") else "kn"

        emb_list = embedding.tolist() if isinstance(embedding, np.ndarray) else (embedding or [])

        # Check user-selected voice-style override first
        assigned_voice_prof = None
        eff_gender = None
        if voice_override:
            v_ov = str(voice_override).strip().lower()
            if v_ov in ("male", "masculine"):
                eff_gender = "male"
            elif v_ov in ("female", "feminine"):
                eff_gender = "female"
            else:
                custom_prof = voice_registry.get_voice(voice_override)
                if custom_prof:
                    assigned_voice_prof = custom_prof
                    eff_gender = custom_prof.gender
                elif "gagan" in v_ov or "madhur" in v_ov or "male" in v_ov:
                    eff_gender = "male"
                elif "sapna" in v_ov or "swara" in v_ov or "female" in v_ov:
                    eff_gender = "female"

        # Acoustic gender determination if not overridden
        if not eff_gender:
            eff_gender = gender.lower() if gender and gender.lower() in ("male", "female") else None
        if not eff_gender:
            if f0_mean > 0:
                if f0_mean < 160.0:
                    eff_gender = "male"
                elif f0_mean > 170.0:
                    eff_gender = "female"
                else:
                    eff_gender = "male" if (spectral_centroid == 0.0 or spectral_centroid < 1950.0) else "female"
            else:
                eff_gender = "female" if (speaker_index % 2 == 1) else "male"

        if speaker_id in self._jobs[job_id]:
            record = self._jobs[job_id][speaker_id]
            if emb_list and not record.source_speaker_embedding:
                record.source_speaker_embedding = emb_list
            if reference_audio_path and not record.reference_audio_path:
                record.reference_audio_path = reference_audio_path
            if emotion_profile:
                record.emotion_profile = emotion_profile
            if voice_override:
                if not assigned_voice_prof:
                    existing_gender_count = sum(
                        1 for sid, r in self._jobs[job_id].items()
                        if sid != speaker_id and r.voice_gender == eff_gender
                    )
                    assigned_voice_prof = voice_registry.get_voice_for_speaker(
                        target_language=t_lang,
                        gender=eff_gender,
                        speaker_index=existing_gender_count,
                        speaker_id=speaker_id
                    )
                if assigned_voice_prof:
                    record.target_voice_id = assigned_voice_prof.voice_id
                    record.voice_gender = eff_gender
                    record.voice_profile["voice_name"] = assigned_voice_prof.name
                    record.voice_profile["routing_basis"] = "user_override"
            record.updated_at = now_iso
            return record

        # Determine unique, non-colliding target voice for this speaker within the job
        if not assigned_voice_prof:
            used_voice_ids = {
                r.target_voice_id
                for sid, r in self._jobs[job_id].items()
                if sid != speaker_id and r.target_voice_id
            }
            gender_pool = voice_registry.get_voices_for_language(t_lang, gender=eff_gender)
            unused_in_gender = [v for v in gender_pool if v.voice_id not in used_voice_ids]

            if unused_in_gender:
                assigned_voice_prof = unused_in_gender[0]
            else:
                # Cycle strictly within the speaker's matched gender pool so a male speaker never
                # receives a female voice and a female speaker never receives a male voice
                existing_gender_count = sum(
                    1 for r in self._jobs[job_id].values() if r.voice_gender == eff_gender
                )
                assigned_voice_prof = voice_registry.get_voice_for_speaker(
                    target_language=t_lang,
                    gender=eff_gender,
                    speaker_index=existing_gender_count,
                    speaker_id=speaker_id
                )

        voice_id = assigned_voice_prof.voice_id if assigned_voice_prof else f"{t_lang}_{eff_gender}_01"

        voice_meta = {
            "f0_mean_hz": round(f0_mean, 2),
            "spectral_centroid_hz": round(spectral_centroid, 2),
            "voice_name": assigned_voice_prof.name if assigned_voice_prof else voice_id,
            "pitch_offset": assigned_voice_prof.pitch_offset if assigned_voice_prof else 0.0,
            "speed_factor": assigned_voice_prof.speed_factor if assigned_voice_prof else 1.0,
            "routing_basis": "user_override" if voice_override else "acoustic_features",
            "voice_generation_mode": "preset_voice_assignment",
        }

        record = SpeakerVoiceRecord(
            global_speaker_id=speaker_id,
            source_speaker_embedding=emb_list,
            voice_profile=voice_meta,
            target_language=t_lang,
            target_voice_id=voice_id,
            voice_gender=eff_gender,
            voice_style="conversational",
            emotion_profile=emotion_profile or {"emotion": "neutral", "confidence": 0.85},
            reference_audio_path=reference_audio_path,
            confidence=confidence,
            created_at=now_iso,
            updated_at=now_iso
        )

        self._jobs[job_id][speaker_id] = record
        logger.info(
            f"[SPEAKER_VOICE_REGISTRY] Registered '{speaker_id}' for Job '{job_id}' -> "
            f"Voice: '{voice_id}' ({eff_gender}, lang={t_lang}, F0={f0_mean:.1f}Hz, Centroid={spectral_centroid:.1f}Hz)"
        )
        return record

    def update_speaker_voice_override(
        self,
        job_id: str,
        speaker_id: str,
        new_voice_id: str,
        target_language: str = "hi"
    ) -> SpeakerVoiceRecord:
        """
        Safely updates the assigned dubbed voice for a speaker in an existing job,
        preserving their persistent acoustic embedding and metadata.
        """
        existing = self.get_speaker(job_id, speaker_id)
        lang = existing.target_language if existing else ("hi" if target_language.lower().startswith("hi") else "kn")
        return self.register_or_update_speaker(
            job_id=job_id,
            speaker_id=speaker_id,
            target_language=lang,
            voice_override=new_voice_id,
        )

    def get_speaker(self, job_id: str, speaker_id: str) -> Optional[SpeakerVoiceRecord]:
        """Retrieves registered speaker record."""
        return self._jobs.get(job_id, {}).get(speaker_id)

    def get_all_speakers_for_job(self, job_id: str) -> Dict[str, SpeakerVoiceRecord]:
        """Retrieves all registered speaker records for a job."""
        return self._jobs.get(job_id, {}).copy()

    get_job_speakers = get_all_speakers_for_job

    def find_matching_speaker_by_embedding(
        self,
        job_id: str,
        query_embedding: Union[np.ndarray, List[float]],
        threshold: float = 0.80
    ) -> Optional[Tuple[str, float]]:
        """
        Finds the closest existing speaker in the job by cosine similarity of acoustic embeddings.
        Ensures speaker identity continuity across segment boundaries.
        """
        if job_id not in self._jobs:
            return None

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return None
        q_vec = q_vec / q_norm

        best_spk = None
        best_sim = -1.0

        for spk_id, record in self._jobs[job_id].items():
            if not record.source_speaker_embedding:
                continue
            r_vec = np.array(record.source_speaker_embedding, dtype=np.float32)
            r_norm = np.linalg.norm(r_vec)
            if r_norm == 0:
                continue
            r_vec = r_vec / r_norm
            sim = float(np.dot(q_vec, r_vec))
            if sim > best_sim:
                best_sim = sim
                best_spk = spk_id

        if best_spk and best_sim >= threshold:
            return best_spk, best_sim
        return None

    def export_job_registry_json(self, job_id: str, output_json_path: str) -> str:
        """Exports the speaker voice registry to JSON."""
        Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
        records = self.get_all_speakers_for_job(job_id)
        data = {
            "job_id": job_id,
            "speaker_count": len(records),
            "speakers": {k: v.to_dict() for k, v in records.items()}
        }
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return output_json_path

    def clear_job(self, job_id: str) -> None:
        """Cleans up in-memory registry after job completion."""
        self._jobs.pop(job_id, None)


# Global singleton instance
speaker_voice_registry = SpeakerVoiceRegistry()
