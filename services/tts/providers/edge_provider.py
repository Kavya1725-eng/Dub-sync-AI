"""
DubSync AI - Microsoft Edge Neural TTS Provider
Module: services/tts/providers/edge_provider.py

Provides broadcast-quality, natural neural speech synthesis for Indian Languages:
- Hindi: hi-IN-MadhurNeural (Male), hi-IN-SwaraNeural (Female)
- Kannada: kn-IN-GaganNeural (Male), kn-IN-SapnaNeural (Female)

Features:
1. True multi-speaker acoustic voice differentiation (distinct neural models).
2. Authentic phoneme pronunciation, expressive sentence stress, and natural prosody.
3. Explicit connect & speech-generation timeouts with bounded retries and partial cleanup.
4. Standardized 16kHz mono 16-bit PCM WAV export.
5. Clear fallback to gTTS or explicit TTSSynthesisError on persistent failure (never returns empty audio).
"""

import os
import time
import asyncio
import concurrent.futures
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Callable

import numpy as np
import soundfile as sf

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSLanguageError, TTSSynthesisError
from utils.logger import logger


class EdgeTTSProvider(BaseTTSProvider):
    """
    Microsoft Edge Neural TTS Provider.
    Zero-API-key, high-fidelity neural voice synthesis for Hindi and Kannada.
    """

    DEFAULT_CONNECT_TIMEOUT = 10.0
    DEFAULT_GENERATION_TIMEOUT = 25.0
    DEFAULT_MAX_RETRIES = 2

    VOICE_MAP = {
        "hi": {
            "male": "hi-IN-MadhurNeural",
            "female": "hi-IN-SwaraNeural",
            "default": "hi-IN-MadhurNeural"
        },
        "kn": {
            "male": "kn-IN-GaganNeural",
            "female": "kn-IN-SapnaNeural",
            "default": "kn-IN-GaganNeural"
        }
    }

    # Named voice ID to Edge neural voice shortname
    ID_TO_VOICE = {
        "hi_male_01": "hi-IN-MadhurNeural",
        "hi_male_02": "hi-IN-MadhurNeural",
        "hi_male_03": "hi-IN-MadhurNeural",
        "hi_female_01": "hi-IN-SwaraNeural",
        "hi_female_02": "hi-IN-SwaraNeural",
        "hi_female_03": "hi-IN-SwaraNeural",
        "kn_male_01": "kn-IN-GaganNeural",
        "kn_male_02": "kn-IN-GaganNeural",
        "kn_male_03": "kn-IN-GaganNeural",
        "kn_female_01": "kn-IN-SapnaNeural",
        "kn_female_02": "kn-IN-SapnaNeural",
        "kn_female_03": "kn-IN-SapnaNeural",
        "hi-IN-MadhurNeural": "hi-IN-MadhurNeural",
        "hi-IN-SwaraNeural": "hi-IN-SwaraNeural",
        "kn-IN-GaganNeural": "kn-IN-GaganNeural",
        "kn-IN-SapnaNeural": "kn-IN-SapnaNeural"
    }

    # Native neural prosody conditioning profiles per voice slot (subtle to avoid boomy/shrill timbre shifts)
    VOICE_PROSODY_PROFILES = {
        "_01": ("+0%", "+0Hz"),
        "_02": ("-2%", "+5Hz"),
        "_03": ("+2%", "-5Hz"),
    }

    def __init__(
        self,
        target_sample_rate: int = 16000,
        connect_timeout: Optional[float] = None,
        generation_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self._fallback_provider = None
        self.connect_timeout = float(
            connect_timeout if connect_timeout is not None else os.getenv("TTS_CONNECT_TIMEOUT", self.DEFAULT_CONNECT_TIMEOUT)
        )
        self.generation_timeout = float(
            generation_timeout if generation_timeout is not None else os.getenv("TTS_GENERATION_TIMEOUT", self.DEFAULT_GENERATION_TIMEOUT)
        )
        raw_retries = int(
            max_retries if max_retries is not None else os.getenv("TTS_MAX_RETRIES", self.DEFAULT_MAX_RETRIES)
        )
        self.max_retries = max(0, min(3, raw_retries))

    @property
    def provider_name(self) -> str:
        return "edge_tts"

    def is_available(self) -> bool:
        """Returns True if edge_tts is installed."""
        try:
            import edge_tts
            return True
        except ImportError:
            return False

    def resolve_voice(
        self,
        lang: str,
        voice_config: Optional[Dict[str, Any]] = None,
        gender: Optional[str] = None
    ) -> str:
        """Resolves the best Microsoft Neural voice for the specified language and gender/voice_id."""
        canonical_lang = "hi" if lang.lower().startswith("hi") else "kn"
        cfg = voice_config or {}
        voice_id = cfg.get("voice_id")

        if voice_id and voice_id in self.ID_TO_VOICE:
            return self.ID_TO_VOICE[voice_id]

        if voice_id and ("neural" in str(voice_id).lower() or "gagan" in str(voice_id).lower() or "sapna" in str(voice_id).lower() or "madhur" in str(voice_id).lower() or "swara" in str(voice_id).lower()):
            for v_name in [
                "hi-IN-MadhurNeural", "hi-IN-SwaraNeural",
                "kn-IN-GaganNeural", "kn-IN-SapnaNeural"
            ]:
                if v_name.lower() in str(voice_id).lower() or str(voice_id).lower() in v_name.lower():
                    return v_name

        g = (gender or cfg.get("gender") or "").lower()
        if not g or g == "unknown":
            if voice_id:
                if "female" in str(voice_id).lower() or "sapna" in str(voice_id).lower() or "swara" in str(voice_id).lower():
                    g = "female"
                elif "male" in str(voice_id).lower() or "gagan" in str(voice_id).lower() or "madhur" in str(voice_id).lower():
                    g = "male"
                else:
                    g = "male"
            else:
                g = "male"

        if g.startswith("f"):
            return self.VOICE_MAP[canonical_lang]["female"]
        return self.VOICE_MAP[canonical_lang]["male"]

    def _get_fallback_provider(self) -> BaseTTSProvider:
        if self._fallback_provider is None:
            from services.tts.providers.gtts_provider import GTTSProvider
            self._fallback_provider = GTTSProvider(
                target_sample_rate=self.sample_rate,
                connect_timeout=self.connect_timeout,
                generation_timeout=self.generation_timeout,
                max_retries=min(1, self.max_retries)
            )
        return self._fallback_provider

    async def _async_synthesize(
        self,
        text: str,
        voice: str,
        temp_mp3: Path,
        rate: str = "+0%",
        pitch: str = "+0Hz"
    ) -> None:
        import edge_tts
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            connect_timeout=max(1, int(round(self.connect_timeout))),
            receive_timeout=max(2, int(round(self.generation_timeout))),
        )
        await asyncio.wait_for(
            communicate.save(str(temp_mp3)),
            timeout=self.generation_timeout
        )

    def _run_async_with_timeout(
        self,
        coro_factory: Callable[[], Any],
        timeout_sec: float
    ) -> None:
        """Executes async TTS coroutine safely from sync Flask or background worker threads."""
        async def _guarded():
            return await asyncio.wait_for(coro_factory(), timeout=timeout_sec)

        running_loop = None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None and running_loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(lambda: asyncio.run(_guarded()))
                fut.result(timeout=timeout_sec + 2.0)
        else:
            asyncio.run(_guarded())

    def _cleanup_partial_file(self, path: Path) -> None:
        try:
            if path.exists():
                path.unlink(missing_ok=True)
        except Exception:
            pass

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Synthesizes text using Microsoft Edge Neural TTS and standardizes to 16kHz mono PCM WAV.
        """
        canonical_lang = self.validate_target_language(target_lang)
        if not text or not text.strip():
            logger.warning(f"Empty text provided for EdgeTTS [{canonical_lang}]. Generating silence fallback.")
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3 = output_p.with_suffix(".temp_edge.mp3")

        voice_name = self.resolve_voice(canonical_lang, voice_config=voice_config)
        cfg = voice_config or {}
        req_voice_id = str(cfg.get("voice_id") or "")

        # Native neural prosody differentiation within same-gender slots without caricaturing or bass boom
        rate = "+0%"
        pitch = "+0Hz"
        if req_voice_id.endswith("_02"):
            rate = "-2%"
            pitch = "-5Hz" if "male" in req_voice_id and "female" not in req_voice_id else "+5Hz"
        elif req_voice_id.endswith("_03"):
            rate = "+2%"
            pitch = "+5Hz" if "male" in req_voice_id and "female" not in req_voice_id else "-5Hz"

        logger.info(
            f"[EdgeTTS] Synthesizing [{canonical_lang}] using voice '{voice_name}' "
            f"({len(cleaned_text)} chars, timeout={self.generation_timeout:.1f}s): '{cleaned_text[:40]}...'"
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._cleanup_partial_file(temp_mp3)
            try:
                self._run_async_with_timeout(
                    lambda: self._async_synthesize(cleaned_text, voice_name, temp_mp3, rate, pitch),
                    timeout_sec=self.generation_timeout
                )

                if not temp_mp3.exists() or temp_mp3.stat().st_size == 0:
                    raise TTSSynthesisError(f"EdgeTTS produced empty output for '{cleaned_text[:30]}...'")

                # Convert to 16kHz mono 16-bit PCM WAV using verified FFmpeg
                from utils.ffmpeg_utils import get_ffmpeg_executable
                ffmpeg_exe = get_ffmpeg_executable()
                cmd = [
                    ffmpeg_exe, "-y",
                    "-i", str(temp_mp3),
                    "-acodec", "pcm_s16le",
                    "-ar", str(self.sample_rate),
                    "-ac", "1",
                    str(output_p)
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
                if res.returncode != 0 or not output_p.exists() or output_p.stat().st_size <= 44:
                    import librosa
                    y, sr = librosa.load(str(temp_mp3), sr=self.sample_rate, mono=True)
                    sf.write(str(output_p), y, self.sample_rate, subtype="PCM_16")

                if not output_p.exists() or output_p.stat().st_size <= 44:
                    raise TTSSynthesisError("EdgeTTS WAV conversion resulted in an empty/invalid WAV file.")

                from services.tts.storage import TTSStorageManager
                storage_mgr = TTSStorageManager()
                meta = storage_mgr.get_audio_metadata(output_p)
                if float(meta.get("duration", 0.0)) <= 0.0:
                    raise TTSSynthesisError("EdgeTTS generated 0.0s audio duration.")

                meta["status"] = "completed"
                meta["success"] = True
                meta["tts_model"] = f"Microsoft Edge Neural (via edge-tts client: {voice_name})"
                meta["provider_requested_voice"] = voice_name
                meta["voice_id"] = voice_name
                meta["language"] = canonical_lang

                logger.info(
                    f"[EdgeTTS] Synthesis completed: voice='{voice_name}', duration={meta['duration']:.2f}s, "
                    f"size={meta['size_bytes']} bytes."
                )
                return meta

            except (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError) as te:
                last_error = TTSSynthesisError(
                    f"EdgeTTS timed out after {self.generation_timeout:.1f}s (attempt {attempt + 1}/{self.max_retries + 1})"
                )
                logger.warning(f"[EdgeTTS] {last_error}: {te}")
                self._cleanup_partial_file(temp_mp3)
                self._cleanup_partial_file(output_p)
            except Exception as e:
                last_error = e
                logger.warning(
                    f"[EdgeTTS] Attempt {attempt + 1}/{self.max_retries + 1} failed ({type(e).__name__}: {e})"
                )
                self._cleanup_partial_file(temp_mp3)
                self._cleanup_partial_file(output_p)
            finally:
                self._cleanup_partial_file(temp_mp3)

            if attempt < self.max_retries:
                backoff_sec = min(3.0, 0.5 * (2 ** attempt))
                time.sleep(backoff_sec)

        # Fallback to gTTS once all EdgeTTS retries are exhausted
        logger.warning(f"[EdgeTTS] Exhausted retries ({last_error}); falling back to gTTS.")
        try:
            fallback = self._get_fallback_provider()
            fb_meta = fallback.synthesize(text, canonical_lang, output_path, slow=slow, voice_config=voice_config)
            if (
                fb_meta
                and fb_meta.get("status") != "failed"
                and output_p.exists()
                and output_p.stat().st_size > 44
                and float(fb_meta.get("duration", 0.0)) > 0.0
            ):
                return fb_meta
            raise TTSSynthesisError("Fallback TTS produced empty or failed audio output.")
        except Exception as fb_err:
            self._cleanup_partial_file(output_p)
            err_msg = f"Both EdgeTTS ({last_error}) and fallback TTS ({fb_err}) failed."
            logger.error(f"[EdgeTTS] {err_msg}")
            raise TTSSynthesisError(err_msg) from fb_err
