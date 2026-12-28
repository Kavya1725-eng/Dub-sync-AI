"""
DubSync AI - Speaker Voice Registry & Mapping Engine
Module: services/tts/voice_registry.py

Maintains a comprehensive registry of male/female target voices for Hindi and Kannada.
Ensures deterministic and consistent speaker-to-voice assignment across the entire video.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from utils.logger import logger


@dataclass
class VoiceProfile:
    """Represents a specific target TTS voice preset or zero-shot speaker profile."""
    voice_id: str
    name: str
    language: str        # 'hi' or 'kn'
    gender: str          # 'male' or 'female'
    provider: str = "indicf5"  # 'indicf5', 'gtts', 'indic_tts', 'xtts', etc.
    pitch_offset: float = 0.0
    speed_factor: float = 1.0
    speaker_wav: Optional[str] = None
    reference_audio: Optional[str] = None
    reference_text: Optional[str] = None
    tts_model: str = "ai4bharat/IndicF5"
    voice_embedding: Optional[List[float]] = None
    confidence: float = 1.0
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "language": self.language,
            "gender": self.gender,
            "provider": self.provider,
            "pitch_offset": self.pitch_offset,
            "speed_factor": self.speed_factor,
            "speaker_wav": self.speaker_wav,
            "reference_audio": self.reference_audio,
            "reference_text": self.reference_text,
            "tts_model": self.tts_model,
            "confidence": self.confidence,
            "description": self.description
        }


class VoiceRegistry:
    """
    Registry of available target voices per language and gender.
    Manages deterministic voice assignment for multi-speaker dubbing.
    """

    VOICES: Dict[str, Dict[str, List[VoiceProfile]]] = {
        "hi": {
            "male": [
                VoiceProfile(
                    voice_id="hi_male_01",
                    name="Aarav (Hindi Male 1)",
                    language="hi",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=0.0,
                    speed_factor=1.0,
                    description="Clear authoritative Hindi male voice"
                ),
                VoiceProfile(
                    voice_id="hi_male_02",
                    name="Vihaan (Hindi Male 2)",
                    language="hi",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=-0.75,
                    speed_factor=0.96,
                    description="Deep warm Hindi male conversational voice"
                ),
                VoiceProfile(
                    voice_id="hi_male_03",
                    name="Rohan (Hindi Male 3)",
                    language="hi",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=0.55,
                    speed_factor=1.04,
                    description="Brisk articulate Hindi male voice"
                )
            ],
            "female": [
                VoiceProfile(
                    voice_id="hi_female_01",
                    name="Ananya (Hindi Female 1)",
                    language="hi",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=0.0,
                    speed_factor=1.0,
                    description="Expressive natural Hindi female voice"
                ),
                VoiceProfile(
                    voice_id="hi_female_02",
                    name="Diya (Hindi Female 2)",
                    language="hi",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=0.75,
                    speed_factor=1.02,
                    description="Gentle melodic Hindi female voice"
                ),
                VoiceProfile(
                    voice_id="hi_female_03",
                    name="Meera (Hindi Female 3)",
                    language="hi",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=-0.55,
                    speed_factor=0.97,
                    description="Warm grounded Hindi female voice"
                )
            ]
        },
        "kn": {
            "male": [
                VoiceProfile(
                    voice_id="kn_male_01",
                    name="Chetan (Kannada Male 1)",
                    language="kn",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=0.0,
                    speed_factor=1.0,
                    description="Standard formal Kannada male voice"
                ),
                VoiceProfile(
                    voice_id="kn_male_02",
                    name="Praveen (Kannada Male 2)",
                    language="kn",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=-0.75,
                    speed_factor=0.96,
                    description="Resonant Kannada male conversational voice"
                ),
                VoiceProfile(
                    voice_id="kn_male_03",
                    name="Karthik (Kannada Male 3)",
                    language="kn",
                    gender="male",
                    provider="indic_tts",
                    pitch_offset=0.55,
                    speed_factor=1.04,
                    description="Crisp upbeat Kannada male voice"
                )
            ],
            "female": [
                VoiceProfile(
                    voice_id="kn_female_01",
                    name="Kavya (Kannada Female 1)",
                    language="kn",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=0.0,
                    speed_factor=1.0,
                    description="Crisp melodic Kannada female voice"
                ),
                VoiceProfile(
                    voice_id="kn_female_02",
                    name="Sahana (Kannada Female 2)",
                    language="kn",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=0.65,
                    speed_factor=1.02,
                    description="Soft expressive Kannada female voice"
                ),
                VoiceProfile(
                    voice_id="kn_female_03",
                    name="Nandini (Kannada Female 3)",
                    language="kn",
                    gender="female",
                    provider="indic_tts",
                    pitch_offset=-0.55,
                    speed_factor=0.97,
                    description="Calm composed Kannada female voice"
                )
            ]
        }
    }

    def __init__(self):
        # Maps (job_id, speaker_id) -> VoiceProfile to maintain strict consistency
        self._assigned_speaker_voices: Dict[str, VoiceProfile] = {}

    def get_voice(self, voice_id: str) -> Optional[VoiceProfile]:
        """Retrieves a specific voice profile by voice_id."""
        for lang_dict in self.VOICES.values():
            for voice_list in lang_dict.values():
                for voice in voice_list:
                    if voice.voice_id == voice_id:
                        return voice
        return None

    def get_voices_for_language(self, language: str, gender: Optional[str] = None) -> List[VoiceProfile]:
        """Retrieves list of registered voice profiles for a language and optional gender."""
        lang = "hi" if language.lower().startswith("hi") else "kn"
        if gender:
            g = "female" if gender.lower().startswith("f") else "male"
            return list(self.VOICES.get(lang, {}).get(g, []))

        all_voices = []
        for g_list in self.VOICES.get(lang, {}).values():
            all_voices.extend(g_list)
        return all_voices

    def assign_voice(
        self,
        speaker_id: str,
        gender: str,
        target_language: str,
        speaker_index: int = 0
    ) -> VoiceProfile:
        """
        Deterministically selects and assigns a voice profile for a speaker.
        
        Args:
            speaker_id: Unique speaker tag (e.g. 'SPEAKER_00', 'SPEAKER_01').
            gender: 'male', 'female', or 'unknown'.
            target_language: 'hi' or 'kn'.
            speaker_index: 0-indexed count of speakers of this gender.

        Returns:
            VoiceProfile assigned for this speaker.
        """
        lang = "hi" if target_language.lower().startswith("hi") else "kn"
        eff_gender = gender.lower()
        if eff_gender not in ("male", "female"):
            # If unknown, map SPEAKER_00 to female/male based on speaker index
            eff_gender = "female" if (speaker_index % 2 == 1) else "male"

        available_voices = self.VOICES.get(lang, {}).get(eff_gender, [])
        if not available_voices:
            # Fallback to any voice in language
            available_voices = self.VOICES.get(lang, {}).get("male", [])

        voice_idx = speaker_index % len(available_voices)
        selected_voice = available_voices[voice_idx]

        logger.info(
            f"Voice Assignment: Speaker '{speaker_id}' (Gender={eff_gender}, Index={speaker_index}) "
            f"-> Voice '{selected_voice.voice_id}' ({selected_voice.name})"
        )
        return selected_voice

    @classmethod
    def get_voice_for_speaker(
        cls,
        *args,
        target_language: Optional[str] = None,
        gender: Optional[str] = None,
        speaker_index: int = 0,
        speaker_id: Optional[str] = None,
        **kwargs
    ) -> VoiceProfile:
        """
        Helper to get a voice profile by language, gender, and speaker index or ID.
        Supports both (target_language, gender, speaker_index) and (speaker_id, target_language, gender).
        """
        if len(args) >= 1:
            if isinstance(args[0], str) and (args[0].startswith("SPEAKER") or args[0].startswith("SPK")):
                speaker_id = args[0]
                if len(args) >= 2:
                    target_language = args[1]
                if len(args) >= 3:
                    gender = str(args[2])
            else:
                target_language = args[0]
                if len(args) >= 2:
                    gender = str(args[1])
                if len(args) >= 3 and isinstance(args[2], int):
                    speaker_index = args[2]

        t_lang = (target_language or "hi").lower()
        lang = "hi" if t_lang.startswith("hi") else "kn"
        
        eff_gender = (gender or "unknown").lower()
        if eff_gender not in ("male", "female"):
            if speaker_id and "_" in speaker_id:
                try:
                    spk_num = int(speaker_id.split("_")[-1])
                    eff_gender = "female" if (spk_num % 2 == 1) else "male"
                    speaker_index = spk_num
                except Exception:
                    eff_gender = "female" if (speaker_index % 2 == 1) else "male"
            else:
                eff_gender = "female" if (speaker_index % 2 == 1) else "male"

        available_voices = cls.VOICES.get(lang, {}).get(eff_gender, [])
        if not available_voices:
            available_voices = cls.VOICES.get(lang, {}).get("male", [])

        idx = speaker_index % len(available_voices) if available_voices else 0
        return available_voices[idx]

    @classmethod
    def assign_voices_for_speakers(
        cls,
        target_language: str,
        speaker_profiles: Dict[str, Any]
    ) -> Dict[str, VoiceProfile]:
        """Assigns voice profiles for all speakers in a dictionary of speaker profiles."""
        assignments: Dict[str, VoiceProfile] = {}
        gender_counts: Dict[str, int] = {"male": 0, "female": 0}
        for spk_id, profile in speaker_profiles.items():
            g = getattr(profile, "gender", "unknown")
            eff_g = g if g in ("male", "female") else "male"
            idx = gender_counts[eff_g]
            gender_counts[eff_g] += 1
            v = cls.get_voice_for_speaker(target_language, g, idx)
            assignments[spk_id] = v
        return assignments


# Global singleton instance
voice_registry = VoiceRegistry()
