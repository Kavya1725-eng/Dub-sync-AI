"""
DubSync AI - Speaker Embedding, Classification & Profile Builder
Module: services/speaker_classifier.py

Analyzes acoustic embeddings, pitch (F0), and formant spectral distributions across speech intervals
for each speaker ID to classify voice profiles ('male_voice', 'female_voice', 'unknown_voice').
Strictly audio-only: never infers demographic traits from visual or body appearance.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import soundfile as sf
import librosa

from services.device_manager import device_manager
from utils.logger import logger


class SpeakerProfile:
    """Represents the persistent acoustic and voice configuration profile for a speaker."""

    def __init__(
        self,
        speaker_id: str,
        gender: str = "unknown",
        gender_confidence: float = 0.5,
        voice_type: str = "unknown",
        voice_profile: Optional[str] = None,
        target_voice: Optional[str] = None,
        reference_audio: Optional[str] = None,
        segments: Optional[List[int]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        embedding_available: bool = False,
        language: str = "en",
        target_language: str = "hi"
    ):
        self.speaker_id = speaker_id
        self.gender = gender.lower() if gender else "unknown"
        if self.gender not in ("male", "female", "unknown"):
            self.gender = "unknown"
        self.gender_confidence = float(gender_confidence)
        
        # Standardized voice_profile: 'male_voice', 'female_voice', 'unknown_voice'
        if voice_profile:
            self.voice_profile = voice_profile
        else:
            self.voice_profile = f"{self.gender}_voice" if self.gender in ("male", "female") else "unknown_voice"

        self.voice_type = voice_type if voice_type in ("male", "female") else self.gender
        self.target_voice = target_voice
        self.reference_audio = reference_audio
        self.segments = segments or []
        self.metrics = metrics or {}
        self.embedding = embedding
        self.embedding_available = embedding_available or (embedding is not None and len(embedding) > 0)
        self.language = language
        self.target_language = target_language

    @property
    def confidence(self) -> float:
        return self.gender_confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "gender": self.gender,
            "gender_confidence": round(self.gender_confidence, 3),
            "confidence": round(self.gender_confidence, 3),
            "voice_profile": self.voice_profile,
            "voice_type": self.voice_type,
            "embedding_available": self.embedding_available,
            "language": self.language,
            "target_language": self.target_language,
            "target_voice": self.target_voice,
            "reference_audio": self.reference_audio,
            "segments": self.segments,
            "metrics": self.metrics
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeakerProfile":
        return cls(
            speaker_id=data.get("speaker_id", "SPEAKER_00"),
            gender=data.get("gender", "unknown"),
            gender_confidence=data.get("gender_confidence", data.get("confidence", 0.5)),
            voice_type=data.get("voice_type", "unknown"),
            voice_profile=data.get("voice_profile"),
            target_voice=data.get("target_voice"),
            reference_audio=data.get("reference_audio"),
            segments=data.get("segments", []),
            metrics=data.get("metrics", {}),
            embedding_available=data.get("embedding_available", False),
            language=data.get("language", "en"),
            target_language=data.get("target_language", "hi")
        )


class SpeakerClassifierService:
    """
    Computes acoustic speaker embeddings, fundamental frequency (F0),
    and spectral centroids to classify voice profiles with calibrated confidence.
    """

    MALE_F0_THRESHOLD = 155.0    # Typical adult male F0: 85 - 155 Hz
    FEMALE_F0_THRESHOLD = 175.0  # Typical adult female F0: 175 - 260+ Hz
    MIN_VOICED_FRAMES = 10
    MIN_CONFIDENCE_THRESHOLD = 0.60

    def __init__(self, device: Optional[Any] = None):
        if device is not None:
            self.device = str(device)
        else:
            self.device = str(device_manager.get_device())
        # Acoustic feature extraction (Librosa MFCC/YIN/spectral) executes on CPU DSP kernels.
        self.actual_inference_device = "cpu"
        self.cpu_fallback_reason = "librosa_dsp_acoustic_feature_extraction"
        logger.info(f"SpeakerClassifierService initialized (configured_device={self.device}, dsp_execution=cpu)")

    def extract_speaker_embedding(self, audio_slice: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Extracts 64-dimensional volume-invariant normalized acoustic speaker embedding
        combining MFCC[1:20] (excluding c0 amplitude), Delta-MFCCs, Spectral Centroid,
        and Spectral Contrast.
        """
        if len(audio_slice) < int(0.15 * sr):
            return np.zeros(64, dtype=np.float32)

        rms = float(np.sqrt(np.mean(audio_slice ** 2)))
        slice_norm = (audio_slice / (rms + 1e-6)).astype(np.float32) if rms > 1e-6 else audio_slice

        mfcc_full = librosa.feature.mfcc(y=slice_norm, sr=sr, n_mfcc=20)
        mfcc = mfcc_full[1:20, :] if mfcc_full.shape[0] > 1 else mfcc_full  # 19 dims
        if mfcc.shape[1] >= 3:
            w = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
            w = max(3, w)
            delta = librosa.feature.delta(mfcc, width=w)
        else:
            delta = np.zeros_like(mfcc)
        spec_cent = librosa.feature.spectral_centroid(y=slice_norm, sr=sr)
        try:
            spec_contrast = librosa.feature.spectral_contrast(y=slice_norm, sr=sr, n_bands=4)
            contrast_mean = np.mean(spec_contrast, axis=1)  # 5 dims
        except Exception:
            contrast_mean = np.zeros(5, dtype=np.float32)

        feat = np.concatenate([
            np.mean(mfcc, axis=1),        # 19
            np.std(mfcc, axis=1),         # 19
            np.mean(delta, axis=1),       # 19
            np.mean(spec_cent, axis=1),   # 1
            np.std(spec_cent, axis=1),    # 1
            contrast_mean,                # 5 -> total 64 dims
        ])
        norm = np.linalg.norm(feat)
        return (feat / norm).astype(np.float32) if norm > 0 else np.zeros(64, dtype=np.float32)

    def classify_speaker_segments(
        self,
        audio_path: str,
        diarization_segments: List[Dict[str, Any]],
        output_dir: Optional[str] = None,
        target_language: str = "hi"
    ) -> Dict[str, SpeakerProfile]:
        """
        Groups segment intervals by speaker_id, extracts aggregated acoustic features & embeddings,
        and constructs a SpeakerProfile for each detected speaker.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found for speaker classification: {audio_path}")

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        total_audio_duration = len(y) / sr

        # Group segment intervals by speaker
        speaker_map: Dict[str, List[Dict[str, Any]]] = {}
        for idx, seg in enumerate(diarization_segments):
            spk_id = seg.get("speaker_id", "SPEAKER_00")
            if spk_id not in speaker_map:
                speaker_map[spk_id] = []
            speaker_map[spk_id].append({
                "segment_index": idx,
                "start": max(0.0, float(seg.get("start", 0.0))),
                "end": min(total_audio_duration, float(seg.get("end", total_audio_duration)))
            })

        profiles: Dict[str, SpeakerProfile] = {}

        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        for spk_id, segs in speaker_map.items():
            f0_values: List[float] = []
            spectral_centroids: List[float] = []
            audio_slices: List[np.ndarray] = []
            embeddings_list: List[np.ndarray] = []

            # For long videos (10-25 min) with dozens of segments per speaker, sample up to 12
            # longest segments capped at <=45s active speech so YIN/PYIN remains fast while preserving
            # full segment index list and speaking duration metadata across all turns.
            if len(segs) > 12:
                segs_by_dur = sorted(
                    segs,
                    key=lambda s: max(0.0, float(s["end"]) - float(s["start"])),
                    reverse=True,
                )
                sample_segs: List[Dict[str, Any]] = []
                acc_sample_sec = 0.0
                for s_cand in segs_by_dur:
                    s_dur = max(0.0, float(s_cand["end"]) - float(s_cand["start"]))
                    if len(sample_segs) >= 12 or (sample_segs and acc_sample_sec + s_dur > 45.0):
                        break
                    sample_segs.append(s_cand)
                    acc_sample_sec += s_dur
                sample_segs.sort(key=lambda s: s["start"])
            else:
                sample_segs = segs

            for seg in sample_segs:
                start_samp = int(seg["start"] * sr)
                end_samp = int(seg["end"] * sr)
                if end_samp - start_samp < int(0.15 * sr):
                    continue

                slice_audio = y[start_samp:end_samp]
                audio_slices.append(slice_audio)

                # Extract embedding
                emb = self.extract_speaker_embedding(slice_audio, sr)
                if np.any(emb):
                    embeddings_list.append(emb)

                # Extract F0 (pitch) strictly within human vocal fundamental range (65-360 Hz)
                # and gated to voiced low-ZCR frames so harmonics/sibilants never misclassify male as female
                slice_f0_added = False
                try:
                    f0, voiced_flag, voiced_probs = librosa.pyin(
                        slice_audio,
                        fmin=65.0,
                        fmax=360.0,
                        sr=sr
                    )
                    if f0 is not None and voiced_flag is not None and voiced_probs is not None:
                        valid_mask = voiced_flag & (voiced_probs >= 0.45) & (f0 >= 70.0) & (f0 <= 350.0)
                        voiced_f0 = f0[valid_mask]
                        if len(voiced_f0) >= self.MIN_VOICED_FRAMES:
                            f0_values.extend(voiced_f0.tolist())
                            slice_f0_added = True
                except Exception as e:
                    logger.debug(f"pyin F0 extraction note for slice: {e}")

                # Robust voiced-gated YIN fallback if pyin missed voiced frames
                if not slice_f0_added:
                    try:
                        yin_f0 = librosa.yin(slice_audio, fmin=65, fmax=360, sr=sr)
                        rms_frames = librosa.feature.rms(y=slice_audio)[0]
                        zcr_frames = librosa.feature.zero_crossing_rate(y=slice_audio)[0]
                        n_f = min(len(yin_f0), len(rms_frames), len(zcr_frames))
                        if n_f > 0:
                            yin_sub = yin_f0[:n_f]
                            rms_thresh = max(0.004, float(np.percentile(rms_frames[:n_f], 35)) * 0.75)
                            voiced_gate = (
                                (yin_sub >= 70.0)
                                & (yin_sub <= 350.0)
                                & (rms_frames[:n_f] >= rms_thresh)
                                & (zcr_frames[:n_f] < 0.20)
                            )
                            valid_yin = yin_sub[voiced_gate]
                            if len(valid_yin) >= self.MIN_VOICED_FRAMES:
                                f0_values.extend(valid_yin.tolist())
                    except Exception as ye:
                        logger.debug(f"yin fallback note for slice: {ye}")

                # Extract spectral centroid
                try:
                    sc = librosa.feature.spectral_centroid(y=slice_audio, sr=sr)
                    if sc.size > 0:
                        spectral_centroids.append(float(np.median(sc)))
                except Exception:
                    pass

            # Aggregate statistics
            mean_f0 = float(np.median(f0_values)) if f0_values else 0.0
            mean_sc = float(np.median(spectral_centroids)) if spectral_centroids else 0.0
            avg_embedding = np.mean(embeddings_list, axis=0) if embeddings_list else np.zeros(64, dtype=np.float32)

            gender, confidence = self._estimate_gender_from_acoustics(mean_f0, mean_sc, len(f0_values))
            voice_prof = f"{gender}_voice" if gender in ("male", "female") else "unknown_voice"

            # Save high-SNR reference audio slice if requested (up to 5 cleanest slices, max 8.0s)
            ref_audio_path = None
            ref_slice_texts: List[str] = []
            ref_slice_ranges: List[List[float]] = []
            if output_dir and audio_slices:
                scored_items = []
                for sl_audio, sl_seg in zip(audio_slices, segs):
                    score = float(np.sqrt(np.mean(sl_audio ** 2))) * min(len(sl_audio), 3 * sr)
                    scored_items.append((score, sl_audio, sl_seg))
                scored_items.sort(key=lambda it: it[0], reverse=True)
                chosen: List[np.ndarray] = []
                chosen_segs: List[Dict[str, Any]] = []
                acc_samples = 0
                for _, sl, sl_seg in scored_items[:5]:
                    chosen.append(sl)
                    chosen_segs.append(sl_seg)
                    acc_samples += len(sl)
                    if acc_samples >= 8 * sr:
                        break
                # Keep reference slices ordered chronologically to match concatenated audio
                paired = sorted(zip(chosen, chosen_segs), key=lambda pair: float(pair[1].get("start", 0.0)))
                chosen = [p[0] for p in paired]
                chosen_segs = [p[1] for p in paired]
                combined_ref = np.concatenate(chosen)[:8 * sr]
                ref_filename = f"{spk_id}_reference.wav"
                ref_audio_path = str(Path(output_dir) / ref_filename)
                sf.write(ref_audio_path, combined_ref, sr, subtype="PCM_16")
                ref_slice_texts = [str(s.get("text", "")).strip() for s in chosen_segs if str(s.get("text", "")).strip()]
                ref_slice_ranges = [[round(float(s.get("start", 0.0)), 3), round(float(s.get("end", 0.0)), 3)] for s in chosen_segs]

            profile = SpeakerProfile(
                speaker_id=spk_id,
                gender=gender,
                gender_confidence=confidence,
                voice_profile=voice_prof,
                voice_type=gender if gender != "unknown" else "male",
                segments=[s["segment_index"] for s in segs],
                reference_audio=ref_audio_path,
                embedding=avg_embedding.tolist() if np.any(avg_embedding) else None,
                embedding_available=bool(np.any(avg_embedding)),
                language="en",
                target_language=target_language,
                metrics={
                    "median_f0_hz": round(mean_f0, 2),
                    "spectral_centroid_hz": round(mean_sc, 2),
                    "voiced_frames_count": len(f0_values),
                    "total_speaking_duration": round(sum(s["end"] - s["start"] for s in segs), 2),
                    "embedding_dim": 64 if np.any(avg_embedding) else 0,
                    "is_uncertain": bool(confidence < 0.62),
                    "actual_inference_device": self.actual_inference_device,
                    "cpu_fallback_reason": self.cpu_fallback_reason,
                    "ref_source_text_en": " ".join(ref_slice_texts).strip(),
                    "ref_slice_ranges_s": ref_slice_ranges,
                }
            )
            profiles[spk_id] = profile
            logger.info(
                f"Classified Speaker '{spk_id}': Profile={voice_prof} "
                f"(Conf: {confidence:.2f}, F0: {mean_f0:.1f}Hz, Centroid: {mean_sc:.1f}Hz, Embedding: {profile.embedding_available})"
            )

        # Relative multi-speaker pitch differentiation check:
        # Only differentiate two same-classified speakers into male + female when one genuinely sits
        # in the male/low-boundary register (<= 168 Hz) AND the other sits in the female/high-boundary
        # register (>= 168 Hz) with >= 22 Hz separation (preserves male+male and female+female pairs).
        if len(profiles) == 2:
            spk_keys = list(profiles.keys())
            p0, p1 = profiles[spk_keys[0]], profiles[spk_keys[1]]
            f0_0 = float(p0.metrics.get("median_f0_hz", 0.0) or 0.0)
            f0_1 = float(p1.metrics.get("median_f0_hz", 0.0) or 0.0)
            if f0_0 > 0.0 and f0_1 > 0.0 and p0.gender == p1.gender and abs(f0_0 - f0_1) >= 22.0:
                if f0_0 < f0_1 and f0_0 <= 168.0 and f0_1 >= 168.0:
                    p0.gender, p0.voice_profile, p0.voice_type, p0.gender_confidence = "male", "male_voice", "male", max(p0.gender_confidence, 0.75)
                    p1.gender, p1.voice_profile, p1.voice_type, p1.gender_confidence = "female", "female_voice", "female", max(p1.gender_confidence, 0.75)
                    logger.info(f"Differentiated speakers by register: '{spk_keys[0]}'=male ({f0_0:.1f}Hz), '{spk_keys[1]}'=female ({f0_1:.1f}Hz)")
                elif f0_1 < f0_0 and f0_1 <= 168.0 and f0_0 >= 168.0:
                    p1.gender, p1.voice_profile, p1.voice_type, p1.gender_confidence = "male", "male_voice", "male", max(p1.gender_confidence, 0.75)
                    p0.gender, p0.voice_profile, p0.voice_type, p0.gender_confidence = "female", "female_voice", "female", max(p0.gender_confidence, 0.75)
                    logger.info(f"Differentiated speakers by register: '{spk_keys[1]}'=male ({f0_1:.1f}Hz), '{spk_keys[0]}'=female ({f0_0:.1f}Hz)")

        # Write speaker_profiles.json if output_dir provided
        if output_dir:
            json_path = Path(output_dir) / "speaker_profiles.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({k: v.to_dict() for k, v in profiles.items()}, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved speaker profiles to: {json_path}")

        return profiles

    def _estimate_gender_from_acoustics(
        self,
        f0: float,
        spectral_centroid: float,
        num_frames: int
    ) -> Tuple[str, float]:
        """
        Classifies voice profile strictly from acoustic F0 pitch and spectral formants.
        """
        if num_frames < self.MIN_VOICED_FRAMES or f0 <= 0:
            return "unknown", 0.50

        # Male vocal range: 80 - 150 Hz
        if f0 < self.MALE_F0_THRESHOLD:
            distance = (self.MALE_F0_THRESHOLD - f0) / self.MALE_F0_THRESHOLD
            conf = min(0.98, max(0.65, 0.70 + 0.30 * distance))
            return "male", conf

        # Female vocal range: 180 - 300+ Hz
        if f0 > self.FEMALE_F0_THRESHOLD:
            distance = (f0 - self.FEMALE_F0_THRESHOLD) / 100.0
            conf = min(0.98, max(0.65, 0.70 + 0.30 * distance))
            return "female", conf

        # Ambiguous boundary zone: 155 - 175 Hz — resolve deterministically via combined F0 + formant
        # centroid rather than falling back to 'unknown' (which causes arbitrary speaker_index % 2 flips)
        f0_score = (f0 - 165.0) / 10.0  # [-1.0 .. +1.0] centered at 165 Hz
        sc_score = ((spectral_centroid - 1950.0) / 350.0) if spectral_centroid > 0 else 0.0
        combined_score = 0.70 * f0_score + 0.30 * float(np.clip(sc_score, -1.5, 1.5))
        conf = round(min(0.74, 0.61 + 0.09 * min(1.5, abs(combined_score))), 3)
        if combined_score >= 0.0:
            return "female", conf
        return "male", conf

    def reconcile_speaker_turns_by_embedding(
        self,
        audio_path: str,
        diarization_segments: List[Dict[str, Any]],
        similarity_threshold: float = 0.82
    ) -> List[Dict[str, Any]]:
        """
        Preserves speaker identity across time by comparing 64-dimensional acoustic embeddings.
        If a speaker speaks at 0-5s and again at 20-30s under a different or split label,
        this reconciles them to the canonical speaker ID.
        """
        if not os.path.exists(audio_path) or not diarization_segments:
            return diarization_segments

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        seg_embeddings: List[Optional[np.ndarray]] = []

        for seg in diarization_segments:
            start_samp = int(float(seg.get("start", 0)) * sr)
            end_samp = int(float(seg.get("end", 0)) * sr)
            if end_samp - start_samp >= int(0.2 * sr):
                slice_audio = y[start_samp:end_samp]
                emb = self.extract_speaker_embedding(slice_audio, sr)
                seg_embeddings.append(emb if np.any(emb) else None)
            else:
                seg_embeddings.append(None)

        canonical_speakers: Dict[str, np.ndarray] = {}
        reconciled = []

        for idx, seg in enumerate(diarization_segments):
            seg_copy = dict(seg)
            emb = seg_embeddings[idx]
            original_spk = seg_copy.get("speaker_id", "SPEAKER_00")

            if emb is not None:
                best_match = None
                best_sim = -1.0

                for canon_spk, canon_emb in canonical_speakers.items():
                    sim = float(np.dot(emb, canon_emb))
                    if sim > best_sim:
                        best_sim = sim
                        best_match = canon_spk

                if best_match and best_sim >= similarity_threshold:
                    seg_copy["speaker_id"] = best_match
                    seg_copy["reconciled_confidence"] = round(best_sim, 3)
                    seg_copy["is_uncertain"] = False
                elif best_match and best_sim < 0.65:
                    # Similarity to all existing speakers is ambiguous: keep original label but mark uncertain
                    canonical_speakers[original_spk] = emb
                    seg_copy["speaker_id"] = original_spk
                    seg_copy["reconciled_confidence"] = round(best_sim, 3)
                    seg_copy["is_uncertain"] = True
                else:
                    canonical_speakers[original_spk] = emb
                    seg_copy["speaker_id"] = original_spk
                    seg_copy["is_uncertain"] = bool(seg_copy.get("is_uncertain", False))
            
            reconciled.append(seg_copy)

        return reconciled


# Global singleton instance
speaker_classifier_service = SpeakerClassifierService()

