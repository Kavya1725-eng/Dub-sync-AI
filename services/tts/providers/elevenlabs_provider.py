"""
ElevenLabs Multilingual Text-to-Speech Provider.
Enterprise commercial provider for lifelike expressive voice dubbing.
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSProviderNotConfiguredError, TTSSynthesisError
from utils.logger import logger


class ElevenLabsTTSProvider(BaseTTSProvider):
    """
    ElevenLabs Multilingual v2 Speech Synthesis Provider.

    Credentials:
    - ELEVENLABS_API_KEY (Environment variable)
    - ELEVENLABS_VOICE_ID (Optional environment variable)
    """

    DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel (default multilingual voice)
    MODEL_ID = "eleven_multilingual_v2"

    def __init__(
        self,
        target_sample_rate: int = 16000,
        api_key: Optional[str] = None,
        voice_id: Optional[str] = None,
        **kwargs
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY")
        self.voice_id = voice_id or os.getenv("ELEVENLABS_VOICE_ID", self.DEFAULT_VOICE_ID)

    @property
    def provider_name(self) -> str:
        return "elevenlabs"

    def is_available(self) -> bool:
        """Returns True if ElevenLabs API key is configured."""
        return bool(self.api_key)

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text using ElevenLabs Multilingual API.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not self.is_available():
            logger.error("ElevenLabs TTS requested but ELEVENLABS_API_KEY is not set.")
            raise TTSProviderNotConfiguredError(
                "ElevenLabs API key not found. Please set 'ELEVENLABS_API_KEY' in your .env file."
            )

        if not text or not text.strip():
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3 = output_p.with_suffix(".temp_elevenlabs.mp3")

        voice_id = (voice_config or {}).get("voice_id") or self.voice_id

        logger.info(f"ElevenLabs TTS synthesizing [{canonical_lang}] using voice_id '{voice_id}'...")

        try:
            import requests

            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            headers = {
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
                "xi-api-key": self.api_key
            }
            payload = {
                "text": cleaned_text,
                "model_id": self.MODEL_ID,
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            }

            response = requests.post(url, json=payload, headers=headers, timeout=30)
            if response.status_code != 200:
                raise TTSSynthesisError(f"ElevenLabs API returned {response.status_code}: {response.text}")

            with open(temp_mp3, "wb") as f:
                f.write(response.content)

            # Convert to 16kHz mono WAV
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(temp_mp3), format="mp3")
            audio = audio.set_frame_rate(self.sample_rate).set_channels(1).set_sample_width(2)
            audio.export(str(output_p), format="wav")

            if temp_mp3.exists():
                temp_mp3.unlink(missing_ok=True)

            from services.tts.storage import TTSStorageManager
            storage_mgr = TTSStorageManager()
            meta = storage_mgr.get_audio_metadata(output_p)
            meta["status"] = "completed"
            return meta

        except Exception as e:
            if temp_mp3.exists():
                temp_mp3.unlink(missing_ok=True)
            logger.exception(f"ElevenLabs TTS error: {e}")
            raise TTSSynthesisError(f"ElevenLabs synthesis failed: {str(e)}") from e
