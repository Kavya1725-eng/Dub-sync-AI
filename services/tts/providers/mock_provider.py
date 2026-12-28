"""
Mock Text-to-Speech Provider for deterministic testing, offline environments, and CI/CD.
"""

import math
import wave
import struct
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from utils.logger import logger


class MockTTSProvider(BaseTTSProvider):
    """
    Deterministic Mock TTS Provider.
    Generates synthetic 16kHz mono WAV audio with exact duration based on text length
    or explicit target_duration without making external network calls.
    """

    def __init__(self, target_sample_rate: int = 16000, chars_per_second: float = 12.0, **kwargs):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.chars_per_second = chars_per_second

    @property
    def provider_name(self) -> str:
        return "mock"

    def is_available(self) -> bool:
        return True

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generates deterministic synthetic WAV audio for the given text.
        """
        canonical_lang = self.validate_target_language(target_lang)
        voice_cfg = voice_config or {}

        if not text or not text.strip():
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)

        # Determine target duration
        if "target_duration" in voice_cfg and voice_cfg["target_duration"] > 0:
            duration = float(voice_cfg["target_duration"])
        else:
            # Estimate natural speaking duration: ~10-14 chars/sec
            speed_mult = 1.3 if slow else 1.0
            duration = max(0.8, round(len(cleaned_text) / (self.chars_per_second / speed_mult), 2))

        # Generate a gentle synthetic audio wave (e.g. 440Hz tone modulated for Hindi, 520Hz for Kannada)
        freq = 440.0 if canonical_lang == "hi" else 520.0
        num_samples = int(duration * self.sample_rate)

        try:
            with wave.open(str(output_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                
                frames = bytearray()
                for i in range(num_samples):
                    t = float(i) / self.sample_rate
                    # Gentle amplitude envelope to prevent clicks
                    env = min(1.0, min(t * 10, (duration - t) * 10)) if duration > 0.2 else 1.0
                    val = int(math.sin(2.0 * math.pi * freq * t) * 8000.0 * max(0.0, env))
                    frames.extend(struct.pack("<h", val))
                
                wf.writeframes(frames)

            file_size = output_p.stat().st_size
            return {
                "duration": round(duration, 3),
                "sample_rate": self.sample_rate,
                "channels": 1,
                "audio_format": "wav",
                "size_bytes": file_size,
                "status": "completed"
            }

        except Exception as e:
            logger.error(f"Mock TTS audio generation error: {e}")
            return self.generate_silence(output_path, duration=duration)
