"""
DubSync AI - Voice Clone & Speaker Mapping Registry
Module: services/voice_cloning/voice_clone_registry.py

Manages global multi-speaker mappings:
SPEAKER_00 -> VOICE_PROFILE_00 -> FACE_TRACK_01
SPEAKER_01 -> VOICE_PROFILE_01 -> FACE_TRACK_02
SPEAKER_02 -> VOICE_PROFILE_02 -> FACE_TRACK_03

Guarantees that speaker voice and face track associations remain invariant
across all 10-minute segments of a 25-minute video.
"""

from typing import Dict, Any, List, Optional
from services.voice_cloning.base_voice_cloning_provider import VoiceProfileData
from services.tts.voice_registry import voice_registry, VoiceProfile
from utils.logger import logger


class VoiceCloneRegistry:
    """
    Registry for global speaker voice profiles, face tracks, and cross-lingual TTS bindings.
    """

    def __init__(self):
        # job_id -> { speaker_id -> mapping_dict }
        self._registry: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def register_speaker(
        self,
        job_id: str,
        speaker_id: str,
        voice_profile: VoiceProfileData,
        face_track_id: Optional[str] = None,
        target_language: str = "hi"
    ) -> Dict[str, Any]:
        """
        Registers a global speaker with their persistent voice profile, face track, and TTS voice ID.
        """
        if job_id not in self._registry:
            self._registry[job_id] = {}

        if speaker_id in self._registry[job_id]:
            # Update face track if newly provided
            if face_track_id:
                self._registry[job_id][speaker_id]["face_track_id"] = face_track_id
            return self._registry[job_id][speaker_id]

        gender = voice_profile.gender or "female"
        target_lang = target_language.lower().strip()
        if target_lang in ("hindi", "hi"):
            lang_code = "hi"
        elif target_lang in ("kannada", "kn"):
            lang_code = "kn"
        else:
            lang_code = "hi"

        # Resolve standard TTS fallback voice for this gender and language
        tts_voices = voice_registry.get_voices_for_language(lang_code, gender=gender)
        assigned_tts_voice_id = tts_voices[0].voice_id if tts_voices else f"{lang_code}_default"

        mapping = {
            "speaker_id": speaker_id,
            "global_speaker_id": f"GLOBAL_{speaker_id}",
            "voice_profile": voice_profile.to_dict(),
            "face_track_id": face_track_id or f"FACE_TRACK_{speaker_id.replace('SPEAKER_', '')}",
            "gender": gender,
            "target_language": lang_code,
            "assigned_tts_voice_id": assigned_tts_voice_id,
            "consent_status": voice_profile.consent_status
        }

        self._registry[job_id][speaker_id] = mapping
        logger.info(
            f"Registered Global Speaker [{speaker_id}] for Job {job_id} -> "
            f"Voice: {mapping['assigned_tts_voice_id']}, Face: {mapping['face_track_id']}, Gender: {gender}"
        )
        return mapping

    def get_speaker_mapping(self, job_id: str, speaker_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve mapping for a specific speaker in a job."""
        return self._registry.get(job_id, {}).get(speaker_id)

    def get_all_speakers_for_job(self, job_id: str) -> Dict[str, Dict[str, Any]]:
        """Retrieve all registered global speaker mappings for a job."""
        return self._registry.get(job_id, {})

    def clear_job(self, job_id: str) -> None:
        """Clear mappings after job completion."""
        self._registry.pop(job_id, None)


# Global singleton
voice_clone_registry = VoiceCloneRegistry()
