"""
DubSync AI - ASR Providers
"""

from services.providers.asr.base_asr_provider import BaseASRProvider
from services.providers.asr.faster_whisper_provider import FasterWhisperASRProvider

__all__ = ["BaseASRProvider", "FasterWhisperASRProvider"]
