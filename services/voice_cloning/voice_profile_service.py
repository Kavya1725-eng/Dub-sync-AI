"""
DubSync AI - Voice Profile Service
Module: services/voice_cloning/voice_profile_service.py

Manages speaker acoustic profiling, speaker embedding extraction,
and cross-segment voice identity persistence for long videos (up to 25 mins).
Ensures that each detected speaker (e.g. SPEAKER_00, SPEAKER_01) receives a
consistent voice profile generated ONCE for the whole video.
"""

import os
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timezone

import soundfile as sf
import librosa

from services.voice_cloning.base_voice_cloning_provider import VoiceProfileData
from utils.logger import logger


class VoiceConsentRequiredError(Exception):
    """Raised when voice cloning is requested without explicit user consent authorization."""
    pass


class VoiceProfileService:
    """
    Constructs and persists speaker acoustic profiles.
    Extracts acoustic features (F0 mean, spectral centroids, energy, MFCC embedding)
    and binds them to persistent global speaker profiles.
    Strictly distinguishes:
    1. preset_voice_assignment
    2. speaker_conditioned_tts
    3. actual_voice_cloning
    Enforces strict consent and public-figure authorization gating.
    """

    VOICE_GENERATION_MODES = (
        "preset_voice_assignment",
        "speaker_conditioned_tts",
        "actual_voice_cloning",
    )

    def __init__(self, profiles_dir: Optional[str] = None):
        self.profiles_dir = Path(profiles_dir or "storage/voice_profiles")
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._active_profiles: Dict[str, VoiceProfileData] = {}

    def extract_acoustic_embedding(self, audio_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extracts acoustic properties, reference quality telemetry (active speech duration & SNR),
        and volume-normalized 32-dim MFCC speaker embedding from reference audio.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        if len(y) < 1600:  # < 0.1s
            y = np.pad(y, (0, 1600 - len(y)))

        # Measure active speech duration & SNR
        try:
            speech_intervals = librosa.effects.split(y, top_db=28, frame_length=512, hop_length=160)
            active_samples = sum(int(e - s) for s, e in speech_intervals)
        except Exception:
            active_samples = len(y)
        active_speech_duration_sec = round(float(active_samples) / float(sr), 2)

        abs_y = np.abs(y)
        sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
        noise_floor = float(np.percentile(abs_y, 15)) + 1e-8
        estimated_snr_db = round(20.0 * float(np.log10(sig_rms / noise_floor)), 2)

        reference_quality_ok = (active_speech_duration_sec >= 1.0) and (estimated_snr_db >= 8.0)
        fallback_reason = None
        if not reference_quality_ok:
            fallback_reason = "reference_audio_too_short_or_noisy"

        # Extract pitch (F0) within human fundamental range (65-360 Hz) using median to avoid harmonic outliers
        valid_f0 = np.array([], dtype=np.float32)
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y,
                fmin=65.0,
                fmax=360.0,
                sr=sr
            )
            if f0 is not None and voiced_flag is not None and voiced_probs is not None:
                valid_f0 = f0[voiced_flag & (voiced_probs >= 0.45) & (f0 >= 70.0) & (f0 <= 350.0)]
        except Exception:
            valid_f0 = np.array([], dtype=np.float32)
        if len(valid_f0) < 5:
            try:
                yin_f0 = librosa.yin(y, fmin=65, fmax=360, sr=sr)
                valid_f0 = yin_f0[(yin_f0 >= 70.0) & (yin_f0 <= 350.0)]
            except Exception:
                valid_f0 = np.array([], dtype=np.float32)
        mean_pitch = float(np.median(valid_f0)) if len(valid_f0) > 0 else 150.0

        # Estimate vocal register gender from median fundamental frequency
        estimated_gender = "female" if mean_pitch >= 165.0 else "male"

        # Extract unit-RMS normalized 32-dim MFCC embedding (excluding c0 energy)
        y_norm = (y / sig_rms).astype(np.float32)
        mfcc_full = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=33)
        mfcc = mfcc_full[1:33, :] if mfcc_full.shape[0] > 32 else mfcc_full[:32, :]
        embedding = np.mean(mfcc, axis=1)
        emb_norm = float(np.linalg.norm(embedding))
        if emb_norm > 0:
            embedding = embedding / emb_norm

        metrics = {
            "duration_sec": round(len(y) / sr, 2),
            "active_speech_duration_sec": active_speech_duration_sec,
            "estimated_snr_db": estimated_snr_db,
            "reference_quality_ok": reference_quality_ok,
            "fallback_reason": fallback_reason,
            "mean_pitch_hz": round(mean_pitch, 1),
            "estimated_gender": estimated_gender,
            "sample_rate": sr,
        }

        return embedding, metrics

    def create_global_voice_profile(
        self,
        job_id: str,
        speaker_id: str,
        reference_audio_path: str,
        target_language: str = "hi",
        consent_status: str = "authorized",
        requested_mode: str = "preset_voice_assignment",
        is_public_figure: bool = False,
        gender_hint: Optional[str] = None
    ) -> VoiceProfileData:
        """
        Creates a single global voice profile for a speaker in a job.
        Strictly requires consent_status == 'authorized' and blocks unauthorized
        public-figure cloning. Falls back safely from actual_voice_cloning to
        preset_voice_assignment if reference audio is too short or noisy.
        """
        norm_consent = str(consent_status).lower().strip()
        if norm_consent != "authorized":
            msg = (
                f"Voice cloning requires explicit consent authorization ('authorized') for speaker '{speaker_id}'. "
                f"Received status: '{consent_status}'. Unauthorized voice cloning is blocked."
            )
            logger.error(f"[VOICE_CONSENT_GATE] {msg}")
            raise VoiceConsentRequiredError(msg)

        mode = requested_mode if requested_mode in self.VOICE_GENERATION_MODES else "preset_voice_assignment"
        if is_public_figure and mode == "actual_voice_cloning":
            msg = (
                f"Actual voice cloning of a public figure or protected identity ('{speaker_id}') "
                f"requires documented explicit authorization and is blocked by policy."
            )
            logger.error(f"[VOICE_CONSENT_GATE] {msg}")
            raise VoiceConsentRequiredError(msg)

        profile_key = f"{job_id}_{speaker_id}"
        if profile_key in self._active_profiles:
            logger.info(f"Reusing existing global voice profile for {speaker_id} in Job {job_id}")
            return self._active_profiles[profile_key]

        embedding, metrics = self.extract_acoustic_embedding(reference_audio_path)
        norm_hint = str(gender_hint or "").strip().lower()
        gender = norm_hint if norm_hint in ("male", "female") else metrics.get("estimated_gender", "male")
        metrics["estimated_gender"] = gender

        effective_mode = mode
        if mode in ("actual_voice_cloning", "speaker_conditioned_tts") and not metrics.get("reference_quality_ok", False):
            effective_mode = "preset_voice_assignment"
            metrics["mode_downgrade_reason"] = metrics.get("fallback_reason") or "reference_audio_too_short_or_noisy"
            logger.warning(
                f"[VOICE_PROFILE] Downgrading '{speaker_id}' from '{mode}' to 'preset_voice_assignment': "
                f"{metrics['mode_downgrade_reason']} (active={metrics['active_speech_duration_sec']}s, SNR={metrics['estimated_snr_db']}dB)."
            )

        metrics["voice_generation_mode"] = effective_mode
        metrics["requested_voice_generation_mode"] = mode

        voice_id = f"VP_{speaker_id}_{gender.upper()}_{target_language.upper()}"

        profile = VoiceProfileData(
            speaker_id=speaker_id,
            voice_id=voice_id,
            language=target_language,
            gender=gender,
            reference_audio_path=reference_audio_path,
            sample_rate=metrics.get("sample_rate", 16000),
            embedding=embedding.tolist(),
            consent_status=consent_status,
            metadata=metrics
        )

        self._active_profiles[profile_key] = profile
        logger.info(
            f"Created Global Voice Profile: [{speaker_id}] -> {voice_id} "
            f"(Mode: {effective_mode}, Pitch: {metrics['mean_pitch_hz']}Hz, Gender: {gender}, Consent: {consent_status})"
        )
        return profile

    def evaluate_voice_similarity(
        self,
        reference_audio_path: str,
        generated_audio_path: str,
        mode: str = "preset_voice_assignment"
    ) -> Dict[str, Any]:
        """
        Compares acoustic speaker similarity (MFCC cosine similarity & F0 register concordance)
        between reference audio and generated dubbed speech while explicitly labeling mode.
        """
        ref_emb, ref_metrics = self.extract_acoustic_embedding(reference_audio_path)
        gen_emb, gen_metrics = self.extract_acoustic_embedding(generated_audio_path)

        cosine_sim = float(np.clip(np.dot(ref_emb, gen_emb), -1.0, 1.0)) if (np.any(ref_emb) and np.any(gen_emb)) else 0.0
        f0_diff_hz = abs(float(ref_metrics.get("mean_pitch_hz", 0.0)) - float(gen_metrics.get("mean_pitch_hz", 0.0)))

        return {
            "voice_generation_mode": mode,
            "is_true_voice_cloning": (mode == "actual_voice_cloning"),
            "acoustic_cosine_similarity": round(cosine_sim, 4),
            "reference_mean_f0_hz": ref_metrics.get("mean_pitch_hz", 0.0),
            "generated_mean_f0_hz": gen_metrics.get("mean_pitch_hz", 0.0),
            "f0_difference_hz": round(f0_diff_hz, 2),
            "reference_quality_ok": ref_metrics.get("reference_quality_ok", False),
        }

    def get_profile(self, job_id: str, speaker_id: str) -> Optional[VoiceProfileData]:
        """Retrieves an existing cached profile for a speaker."""
        return self._active_profiles.get(f"{job_id}_{speaker_id}")

    def clear_job_profiles(self, job_id: str) -> None:
        """Cleans up in-memory profiles after job completion."""
        keys_to_remove = [k for k in self._active_profiles if k.startswith(f"{job_id}_")]
        for k in keys_to_remove:
            self._active_profiles.pop(k, None)


# Global singleton
voice_profile_service = VoiceProfileService()
