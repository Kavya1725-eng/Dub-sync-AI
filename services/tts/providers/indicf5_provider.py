"""
DubSync AI — Persistent IndicF5 TTS Provider (Phase 2H Loopback Worker Client)
Module: services/tts/providers/indicf5_provider.py

Communicates with the isolated persistent Phase 2H worker HTTP server running inside
`C:\\Users\\User\\dubsync_voice\\venv` on `http://127.0.0.1:5055`.

Guarantees:
- Hindi ('hi') and Kannada ('kn') ONLY. Punjabi ('pa') is strictly rejected.
- Primary profile 'balanced' (C4: BF16 DiT / FP32 Vocos / NFE=16).
  Explicit fallbacks: 'high' (C3: NFE=24), 'max_quality' (C2: NFE=32).
- Never silently substitutes one speaker's reference for another.
- Resamples 24 kHz worker output cleanly to target_sample_rate (default 16 kHz)
  while preserving -1.0 dBTP peak ceiling and duration.
- Explicit, logged fallback to IndicTTSService ONLY when configured
  (INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=true) — never pretends fallback is IndicF5.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import librosa
import numpy as np
import soundfile as sf

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSLanguageError, TTSSynthesisError
from utils.logger import logger


class IndicF5AuthenticationError(TTSSynthesisError):
    """Raised when IndicF5 worker auth or checkpoint access is rejected."""


class IndicF5WorkerUnavailableError(TTSSynthesisError):
    """Raised when the isolated persistent IndicF5 HTTP worker is unreachable or thermal-halted."""


class IndicF5TTSProvider(BaseTTSProvider):
    """
    Production client for the isolated persistent Phase 2H IndicF5 worker.
    Preserves zero dependency conflict between Flask `.venv` and `dubsync_voice\\venv`.
    """

    MODEL_ID = "ai4bharat/IndicF5"
    REPO_URL = "https://github.com/AI4Bharat/IndicF5"
    APPROVED_PROFILES = {"balanced", "high", "max_quality", "fp32_safe"}

    SUPPORTED_TARGET_LANGUAGES = {
        "hi": {"name": "Hindi", "locale": "hi-IN", "script": "Devanagari", "description": "Standard Hindi"},
        "kn": {"name": "Kannada", "locale": "kn-IN", "script": "Kannada", "description": "Standard Kannada"},
    }

    def __init__(
        self,
        target_sample_rate: int = 16000,
        worker_url: Optional[str] = None,
        quality_profile: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        worker_token: Optional[str] = None,
        allow_fallback: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.worker_url = (worker_url or os.getenv("INDICF5_WORKER_URL", "http://127.0.0.1:5055")).rstrip("/")
        prof = (quality_profile or os.getenv("INDICF5_QUALITY_PROFILE", "balanced")).strip().lower()
        if prof not in self.APPROVED_PROFILES:
            logger.warning(f"[INDICF5] Unrecognized profile '{prof}', defaulting to 'balanced' (C4).")
            prof = "balanced"
        self.quality_profile = prof
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else os.getenv("INDICF5_WORKER_TIMEOUT_SECONDS", "120")
        )
        self.worker_token = (worker_token if worker_token is not None else os.getenv("INDICF5_WORKER_TOKEN", "")).strip() or None
        if allow_fallback is None:
            self.allow_fallback = os.getenv("INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS", "true").lower() == "true"
        else:
            self.allow_fallback = bool(allow_fallback)
        self._fallback_provider: Optional[BaseTTSProvider] = None

    @property
    def provider_name(self) -> str:
        return "indicf5"

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json; charset=utf-8"}
        if self.worker_token:
            h["Authorization"] = f"Bearer {self.worker_token}"
        return h

    def get_worker_health(self, timeout: float = 3.0) -> Dict[str, Any]:
        """Probe loopback persistent IndicF5 worker /health endpoint."""
        req = urllib.request.Request(f"{self.worker_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("health", data)
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
                return body.get("health", {"state": "UNHEALTHY", "http_status": exc.code, "error": body.get("error")})
            except Exception:
                return {"state": "UNHEALTHY", "http_status": exc.code}
        except Exception as exc:
            return {"state": "OFFLINE", "error": f"{type(exc).__name__}: {exc}"}

    def invalidate_speaker(self, speaker_id: Optional[str] = None) -> None:
        """Explicitly invalidate cached speaker reference mel on the persistent worker."""
        try:
            body = json.dumps({"speaker_id": speaker_id}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.worker_url}/speakers/invalidate",
                data=body,
                headers=self._headers(),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0):
                pass
        except Exception:
            pass

    def is_available(self) -> bool:
        h = self.get_worker_health(timeout=2.5)
        return h.get("state") in ("READY", "BUSY") and bool(h.get("model_loaded"))

    def health_check(self) -> Dict[str, Any]:
        h = self.get_worker_health(timeout=2.5)
        return {
            "provider_name": self.provider_name,
            "available": h.get("state") in ("READY", "BUSY") and bool(h.get("model_loaded")),
            "supported_languages": list(self.SUPPORTED_TARGET_LANGUAGES.keys()),
            "sample_rate": self.sample_rate,
            "worker_url": self.worker_url,
            "quality_profile": self.quality_profile,
            "allow_fallback": self.allow_fallback,
            "worker_health": h,
        }

    def _get_fallback_provider(self) -> BaseTTSProvider:
        if self._fallback_provider is None:
            from services.tts.indic_tts_service import IndicTTSService
            self._fallback_provider = IndicTTSService(target_sample_rate=self.sample_rate)
        return self._fallback_provider

    def _resample_if_needed(self, src_24k_wav: Path, dst_wav: Path, target_sr: int) -> Dict[str, Any]:
        data, sr = sf.read(str(src_24k_wav), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1).astype(np.float32)
        if not np.all(np.isfinite(data)) or data.size == 0:
            raise TTSSynthesisError("IndicF5 worker returned empty or non-finite audio samples.")
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        # Re-check peak safety after resampling
        peak = float(np.max(np.abs(data)))
        ceil = 10.0 ** (-1.0 / 20.0)
        if peak > ceil:
            data = (data * (ceil / peak)).astype(np.float32)
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_wav), data, target_sr, subtype="PCM_16")
        return {
            "duration": round(len(data) / float(target_sr), 4),
            "sample_rate": target_sr,
            "channels": 1,
            "size_bytes": int(dst_wav.stat().st_size),
        }

    def _execute_fallback(
        self,
        text: str,
        canonical_lang: str,
        output_path: str,
        slow: bool,
        voice_config: Optional[Dict[str, Any]],
        reason: str,
    ) -> Dict[str, Any]:
        if not self.allow_fallback:
            raise IndicF5WorkerUnavailableError(f"IndicF5 unavailable and fallback disabled: {reason}")
        logger.warning(f"[INDICF5_FALLBACK] Using IndicTTS fallback ({canonical_lang}): {reason}")
        fb = self._get_fallback_provider()
        res = fb.synthesize(
            text=text,
            target_lang=canonical_lang,
            output_path=output_path,
            slow=slow,
            voice_config=voice_config,
        )
        res["provider"] = "indic_tts_fallback"
        res["real_provider"] = "indic_tts"
        res["is_fallback"] = True
        res["fallback_reason"] = reason
        res["requested_provider"] = "indicf5"
        return res

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        canonical_lang = self.validate_target_language(target_lang)
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            return self.generate_silence(output_path, duration=0.4)

        cfg = voice_config or {}
        speaker_id = str(cfg.get("speaker_id") or "SPEAKER_00").strip()
        ref_audio = reference_audio_path or cfg.get("reference_audio") or cfg.get("reference_audio_path")
        ref_txt = (
            reference_text
            or cfg.get("reference_text_phonetic")
            or cfg.get("reference_text")
            or cfg.get("reference_transcript")
        )
        duration_target = cfg.get("target_duration")
        profile = str(cfg.get("indicf5_profile") or self.quality_profile).strip().lower()

        if not ref_audio or not os.path.exists(str(ref_audio)):
            return self._execute_fallback(
                cleaned_text, canonical_lang, output_path, slow, cfg,
                reason=f"Missing authorized reference_audio for speaker '{speaker_id}'. Silent substitution prohibited.",
            )
        if not ref_txt or not str(ref_txt).strip():
            return self._execute_fallback(
                cleaned_text, canonical_lang, output_path, slow, cfg,
                reason=f"Missing verified reference_text for speaker '{speaker_id}'.",
            )

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw_24k_p = out_p.with_suffix(".indicf5_24k.wav")

        payload = {
            "text": cleaned_text,
            "language": canonical_lang,
            "speaker_id": speaker_id,
            "reference_audio": str(Path(ref_audio).resolve()),
            "reference_text": str(ref_txt),
            "output_path": str(raw_24k_p.resolve()),
            "duration_target": float(duration_target) if duration_target else None,
            "quality_profile": profile,
            "normalize": True,
            "trim_silence": False,
            "timeout_seconds": self.timeout_seconds,
        }

        t0 = time.time()
        payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        transient_types = (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)
        body = None
        last_conn_exc: Optional[Exception] = None
        for attempt in range(2):
            req = urllib.request.Request(
                f"{self.worker_url}/synthesize",
                data=payload_bytes,
                headers=self._headers(),
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds + 5.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                last_conn_exc = None
                break
            except urllib.error.HTTPError as exc:
                err_msg = f"HTTP {exc.code}"
                try:
                    err_body = json.loads(exc.read().decode("utf-8"))
                    err_msg = err_body.get("error") or err_msg
                except Exception:
                    pass
                if exc.code == 400:
                    raise TTSSynthesisError(f"IndicF5 rejected request ({speaker_id}, {canonical_lang}): {err_msg}") from exc
                return self._execute_fallback(
                    cleaned_text, canonical_lang, output_path, slow, cfg,
                    reason=f"IndicF5 worker error (speaker={speaker_id}, len={len(cleaned_text)}, elapsed={time.time()-t0:.1f}s): {err_msg}",
                )
            except Exception as exc:
                last_conn_exc = exc
                is_transient = isinstance(exc, transient_types) or (
                    isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), transient_types)
                )
                if is_transient and attempt == 0:
                    time.sleep(1.5)
                    h = self.get_worker_health(timeout=3.0)
                    if h.get("state") in ("READY", "BUSY") and h.get("model_loaded"):
                        logger.warning(
                            f"[INDICF5_RETRY] Transient reset ({type(exc).__name__}) for speaker={speaker_id} "
                            f"len={len(cleaned_text)}; worker healthy ({h.get('state')}), retrying once."
                        )
                        continue
                break

        if last_conn_exc is not None or body is None:
            return self._execute_fallback(
                cleaned_text, canonical_lang, output_path, slow, cfg,
                reason=(
                    f"IndicF5 worker unreachable at {self.worker_url} "
                    f"(speaker={speaker_id}, len={len(cleaned_text)}, elapsed={time.time()-t0:.1f}s): "
                    f"{type(last_conn_exc).__name__}: {last_conn_exc}"
                ),
            )

        job = body.get("job") or {}
        ar = job.get("adapter_result") or {}
        if not body.get("success") or job.get("state") != "SUCCEEDED" or not raw_24k_p.exists():
            return self._execute_fallback(
                cleaned_text, canonical_lang, output_path, slow, cfg,
                reason=f"IndicF5 job did not succeed: {job.get('error_message') or 'missing output WAV'}",
            )

        try:
            audio_meta = self._resample_if_needed(raw_24k_p, out_p, self.sample_rate)
        finally:
            if raw_24k_p.exists():
                try:
                    raw_24k_p.unlink()
                except OSError:
                    pass

        timings = ar.get("timings") or {}
        dur_fit = ar.get("duration_fit") or {}
        gpu_post = (ar.get("gpu") or {}).get("post") or {}
        return {
            **audio_meta,
            "audio_format": "wav",
            "status": "completed",
            "provider": "indicf5",
            "real_provider": "indicf5",
            "model_name": self.MODEL_ID,
            "device": "cuda",
            "actual_inference_device": "cuda",
            "voice_generation_mode": "speaker_conditioned_tts",
            "speaker_id": speaker_id,
            "config_selected": ar.get("config_selected"),
            "precision": ar.get("precision"),
            "nfe_step": ar.get("nfe_step"),
            "isolated_tts_rtf": timings.get("isolated_tts_rtf"),
            "generation_time_seconds": round(time.time() - t0, 3),
            "tp_dbtp": (ar.get("audio") or {}).get("limiter", {}).get("tp_dbtp"),
            "overflow_detected": dur_fit.get("overflow_detected", False),
            "overflow_s": dur_fit.get("overflow_s", 0.0),
            "pause_borrowed": dur_fit.get("pause_borrowed", False),
            "gpu_temp_c": gpu_post.get("temp_c"),
            "is_fallback": False,
            "reference_audio_used": str(ref_audio),
        }

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": "IndicF5",
            "provider_key": "indicf5",
            "repository": self.REPO_URL,
            "huggingface_model": self.MODEL_ID,
            "architecture": "Flow-Matching DiT (F5-TTS) + Vocos (Persistent Phase 2H Worker)",
            "supported_languages": list(self.SUPPORTED_TARGET_LANGUAGES.keys()),
            "worker_url": self.worker_url,
            "quality_profile": self.quality_profile,
            "sample_rate": 24000,
            "export_sample_rate": self.sample_rate,
            "requires_reference_audio": True,
            "requires_reference_transcript": True,
            "gated": True,
            "license": "AI4Bharat Research & Evaluation License (Commercial with Permission)",
        }
