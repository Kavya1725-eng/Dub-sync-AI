"""
Microsoft Azure Cognitive Services Neural Text-to-Speech Provider.
Enterprise commercial provider for Hindi and Kannada speech synthesis.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSProviderNotConfiguredError, TTSSynthesisError
from utils.logger import logger


class AzureTTSProvider(BaseTTSProvider):
    """
    Microsoft Azure Cognitive Services Speech Provider.

    Target Voices:
    - Hindi ('hi'): 'hi-IN-SwaraNeural' (Female, Default), 'hi-IN-MadhurNeural' (Male)
    - Kannada ('kn'): 'kn-IN-SapnaNeural' (Female), 'kn-IN-GaganNeural' (Male, Default)

    Credentials:
    - AZURE_SPEECH_KEY (Environment variable)
    - AZURE_SPEECH_REGION (Environment variable, e.g. 'centralindia', 'eastus')
    """

    DEFAULT_VOICES = {
        "hi": "hi-IN-SwaraNeural",
        "kn": "kn-IN-GaganNeural"
    }

    def __init__(
        self,
        target_sample_rate: int = 16000,
        subscription_key: Optional[str] = None,
        region: Optional[str] = None,
        **kwargs
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.subscription_key = subscription_key or os.getenv("AZURE_SPEECH_KEY")
        self.region = region or os.getenv("AZURE_SPEECH_REGION", "centralindia")

    @property
    def provider_name(self) -> str:
        return "azure"

    def is_available(self) -> bool:
        """Returns True if Azure credentials are configured in the environment."""
        return bool(self.subscription_key and self.region)

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text using Azure Neural Voices.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not self.is_available():
            logger.error("Azure TTS requested but AZURE_SPEECH_KEY or AZURE_SPEECH_REGION is not configured.")
            raise TTSProviderNotConfiguredError(
                "Azure Speech credentials not found. Please set 'AZURE_SPEECH_KEY' and 'AZURE_SPEECH_REGION' in your .env file."
            )

        if not text or not text.strip():
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)

        voice_name = (voice_config or {}).get("voice_name") or self.DEFAULT_VOICES.get(canonical_lang, "hi-IN-SwaraNeural")

        logger.info(f"Azure TTS synthesizing [{canonical_lang}] using voice '{voice_name}'...")

        try:
            import azure.cognitiveservices.speech as speechsdk

            speech_config = speechsdk.SpeechConfig(
                subscription=self.subscription_key,
                region=self.region
            )
            # Request 16kHz mono 16-bit PCM WAV
            speech_config.set_speech_synthesis_output_format(
                speechsdk.SpeechSynthesisOutputFormat.Rif16Khz16BitMonoPcm
            )
            speech_config.speech_synthesis_voice_name = voice_name

            audio_config = speechsdk.audio.AudioOutputConfig(filename=str(output_p))
            synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

            # Optional SSML for rate control if slow is set
            if slow:
                ssml = (
                    f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{canonical_lang}">'
                    f'<voice name="{voice_name}">'
                    f'<prosody rate="-15%">{cleaned_text}</prosody>'
                    f'</voice></speak>'
                )
                result = synthesizer.speak_ssml_async(ssml).get()
            else:
                result = synthesizer.speak_text_async(cleaned_text).get()

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                from services.tts.storage import TTSStorageManager
                storage_mgr = TTSStorageManager()
                meta = storage_mgr.get_audio_metadata(output_p)
                meta["status"] = "completed"
                return meta
            else:
                cancellation = result.cancellation_details
                logger.error(f"Azure TTS synthesis canceled: {cancellation.reason} - {cancellation.error_details}")
                raise TTSSynthesisError(f"Azure TTS failed: {cancellation.error_details}")

        except ImportError:
            logger.error("Azure Speech SDK ('azure-cognitiveservices-speech') is not installed.")
            raise TTSProviderNotConfiguredError(
                "azure-cognitiveservices-speech library is required to use the Azure TTS provider."
            )
        except Exception as e:
            logger.exception(f"Azure TTS synthesis error: {e}")
            raise TTSSynthesisError(f"Azure TTS synthesis execution error: {str(e)}") from e
