"""
Google Cloud Text-to-Speech (Neural2 / WaveNet) Provider.
Enterprise commercial provider for Google Cloud TTS.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSProviderNotConfiguredError, TTSSynthesisError
from utils.logger import logger


class GoogleCloudTTSProvider(BaseTTSProvider):
    """
    Google Cloud Text-to-Speech Provider.

    Voices:
    - Hindi ('hi'): 'hi-IN-Neural2-A' (Female, Default), 'hi-IN-Neural2-B' (Male)
    - Kannada ('kn'): 'kn-IN-Standard-A' (Female, Default), 'kn-IN-Standard-B' (Male)

    Credentials:
    - GOOGLE_APPLICATION_CREDENTIALS (Environment variable or GCP Application Default Credentials)
    """

    DEFAULT_VOICES = {
        "hi": ("hi-IN", "hi-IN-Neural2-A"),
        "kn": ("kn-IN", "kn-IN-Standard-A")
    }

    def __init__(self, target_sample_rate: int = 16000, **kwargs):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)

    @property
    def provider_name(self) -> str:
        return "google"

    def is_available(self) -> bool:
        """Returns True if Google Cloud TTS client library and credentials are available."""
        try:
            from google.cloud import texttospeech
            return bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or os.getenv("GOOGLE_CLOUD_PROJECT"))
        except ImportError:
            return False

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes speech using Google Cloud Text-to-Speech API.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not text or not text.strip():
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)

        lang_code, default_voice = self.DEFAULT_VOICES.get(canonical_lang, ("hi-IN", "hi-IN-Neural2-A"))
        voice_name = (voice_config or {}).get("voice_name") or default_voice

        logger.info(f"Google Cloud TTS synthesizing [{canonical_lang}] with voice '{voice_name}'...")

        try:
            from google.cloud import texttospeech

            client = texttospeech.TextToSpeechClient()
            synthesis_input = texttospeech.SynthesisInput(text=cleaned_text)

            voice = texttospeech.VoiceSelectionParams(
                language_code=lang_code,
                name=voice_name
            )

            speaking_rate = 0.85 if slow else 1.0
            audio_config = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                sample_rate_hertz=self.sample_rate,
                speaking_rate=speaking_rate
            )

            response = client.synthesize_speech(
                input=synthesis_input,
                voice=voice,
                audio_config=audio_config
            )

            with open(str(output_p), "wb") as out:
                out.write(response.audio_content)

            from services.tts.storage import TTSStorageManager
            storage_mgr = TTSStorageManager()
            meta = storage_mgr.get_audio_metadata(output_p)
            meta["status"] = "completed"
            return meta

        except ImportError:
            logger.error("google-cloud-texttospeech is not installed.")
            raise TTSProviderNotConfiguredError(
                "google-cloud-texttospeech library is required for the Google Cloud TTS provider."
            )
        except Exception as e:
            logger.exception(f"Google Cloud TTS synthesis error: {e}")
            raise TTSSynthesisError(f"Google Cloud TTS execution failed: {str(e)}") from e
