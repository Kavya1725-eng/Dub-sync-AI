"""
DubSync AI - Speaker Diarization Subsystem
Module: services/diarization_service.py

Integrates pyannote.audio speaker diarization with GPU-first scheduling and
robust acoustic speaker clustering fallback.

Features:
1. GPU-First execution with torch.device('cuda') when available.
2. Supports HuggingFace pretrained pipelines (pyannote/speaker-diarization-community-1 or 3.1).
3. Robust local acoustic feature clustering fallback (MFCCs, Delta-MFCCs, Spectral Centroid,
   Agglomerative Clustering with silhouette score optimization) for offline / zero-token operation.
4. Produces normalized speaker segments with: speaker_id, start, end, duration, confidence.
5. Reconciles overlapping intervals with ASR word/segment boundaries.
"""

import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
import torch

from utils.logger import logger
from services.device_manager import DeviceManager

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    sf = None
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False


@dataclass
class SpeakerSegment:
    """Standardized speaker interval definition."""
    speaker_id: str
    start: float
    end: float
    duration: float
    confidence: float = 1.0
    is_uncertain: bool = False
    uncertainty_reason: Optional[str] = None
    overlap_detected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "confidence": round(self.confidence, 3),
            "is_uncertain": bool(self.is_uncertain),
            "uncertainty_reason": self.uncertainty_reason,
            "overlap_detected": bool(self.overlap_detected),
        }


class DiarizationError(Exception):
    """Base exception for speaker diarization failures."""
    pass


class SpeakerDiarizationService:
    """
    Orchestrates speaker diarization across input audio tracks.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        model_name: str = "pyannote/speaker-diarization-community-1",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ):
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        self.model_name = model_name
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.device = DeviceManager.get_device()
        self._pipeline = None

    def _init_pyannote_pipeline(self) -> Optional[Any]:
        """Attempts to load pyannote.audio pipeline if library and token are present."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from pyannote.audio import Pipeline
            if self.hf_token:
                logger.info(f"[DIARIZATION] Loading pyannote pipeline '{self.model_name}' on device '{self.device}'...")
                pipeline = Pipeline.from_pretrained(self.model_name, use_auth_token=self.hf_token)
                if pipeline is not None and self.device.type == "cuda":
                    pipeline.to(torch.device("cuda"))
                self._pipeline = pipeline
                return self._pipeline
        except Exception as e:
            logger.info(f"[DIARIZATION] PyAnnote pipeline initialization note (using acoustic clustering): {e}")

        return None

    def get_provider_status(self) -> Dict[str, Any]:
        """
        Inspects neural diarization package/token availability and reports active backend
        plus evaluated alternatives with licensing and VRAM context.
        """
        import importlib.util

        try:
            pyannote_installed = importlib.util.find_spec("pyannote.audio") is not None
        except Exception:
            pyannote_installed = False
        try:
            speechbrain_installed = importlib.util.find_spec("speechbrain") is not None
        except Exception:
            speechbrain_installed = False
        has_token = bool(self.hf_token)

        if pyannote_installed and has_token:
            active_backend = "pyannote_neural_cuda" if self.device.type == "cuda" else "pyannote_neural_cpu"
            fallback_reason = None
        else:
            active_backend = "vocal_band_acoustic_clustering"
            if not pyannote_installed and not has_token:
                fallback_reason = "pyannote_not_installed_and_hf_token_missing"
            elif not pyannote_installed:
                fallback_reason = "pyannote_package_not_installed"
            else:
                fallback_reason = "hf_token_not_configured"

        return {
            "active_backend": active_backend,
            "configured_model": self.model_name,
            "pyannote_installed": pyannote_installed,
            "speechbrain_installed": speechbrain_installed,
            "hf_token_configured": has_token,
            "device": self.device.type if active_backend.startswith("pyannote") else "cpu",
            "fallback_reason": fallback_reason,
            "evaluated_alternatives": [
                {
                    "name": "pyannote/speaker-diarization-community-1",
                    "license": "MIT (code) / CC-BY-4.0 (weights, HF gated)",
                    "status": "ready" if (pyannote_installed and has_token) else "blocked_missing_runtime_or_token",
                },
                {
                    "name": "speechbrain/spkrec-ecapa-voxceleb",
                    "license": "Apache-2.0 (Commercially permitted)",
                    "status": "ready" if speechbrain_installed else "blocked_missing_package",
                },
                {
                    "name": "WeSpeaker ResNet34 / VoxCeleb",
                    "license": "Apache-2.0 (code) / CC-BY-4.0 (weights)",
                    "status": "not_installed",
                },
                {
                    "name": "Vocal-Band Harmonic Acoustic Clustering",
                    "license": "BSD-3-Clause / Internal DSP (Commercially permitted)",
                    "status": "active",
                },
            ],
        }

    def diarize(
        self,
        audio_path: Union[str, Path],
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        """
        Executes speaker diarization on the provided audio track.
        If pyannote is available and authenticated, uses neural diarization on GPU.
        Otherwise, executes local acoustic feature clustering across speech intervals.

        Returns:
            List[SpeakerSegment]: Chronologically ordered speaker intervals.
        """
        path = Path(audio_path).resolve()
        if not path.exists() or path.stat().st_size == 0:
            raise DiarizationError(f"Audio file not found or empty: {path}")

        pyannote_pipe = self._init_pyannote_pipeline()
        if pyannote_pipe is not None:
            try:
                return self._diarize_pyannote(str(path))
            except Exception as e:
                logger.warning(f"[DIARIZATION] PyAnnote execution failed ({e}), falling back to acoustic clustering.")

        return self._diarize_acoustic_clustering(str(path), asr_segments)

    def _diarize_pyannote(self, audio_path: str) -> List[SpeakerSegment]:
        """Runs pyannote neural diarization pipeline on CUDA/CPU."""
        logger.info(f"[DIARIZATION] Executing PyAnnote diarization on '{audio_path}' (device={self.device})...")
        diarization_params = {}
        if self.min_speakers:
            diarization_params["min_speakers"] = self.min_speakers
        if self.max_speakers:
            diarization_params["max_speakers"] = self.max_speakers

        diarization = self._pipeline(audio_path, **diarization_params)
        segments: List[SpeakerSegment] = []

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start = float(turn.start)
            end = float(turn.end)
            duration = max(0.01, end - start)
            segments.append(
                SpeakerSegment(
                    speaker_id=str(speaker),
                    start=start,
                    end=end,
                    duration=duration,
                    confidence=0.95
                )
            )

        segments.sort(key=lambda s: s.start)
        return self._merge_adjacent_same_speaker(segments)

    @staticmethod
    def _extract_vocal_band_audio(chunk: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Strips sub-bass music (<95 Hz) and upper accompaniment (>3800 Hz) via zero-phase FFT
        bandpass filtering (30 Hz raised-cosine transition bands), then selects active top-70%
        energy frames so background music during intra-turn pauses does not skew speaker timbre.
        """
        if len(chunk) < 64:
            return chunk.astype(np.float32)

        x = chunk.astype(np.float32)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), d=1.0 / float(sr))

        gain = np.zeros_like(freqs, dtype=np.float32)
        low_cut, high_cut, roll = 95.0, 3800.0, 30.0
        pass_mask = (freqs >= low_cut) & (freqs <= high_cut)
        gain[pass_mask] = 1.0

        low_trans = (freqs >= (low_cut - roll)) & (freqs < low_cut)
        if np.any(low_trans):
            t_low = (freqs[low_trans] - (low_cut - roll)) / roll
            gain[low_trans] = 0.5 * (1.0 - np.cos(np.pi * t_low))

        high_trans = (freqs > high_cut) & (freqs <= (high_cut + roll))
        if np.any(high_trans):
            t_high = (freqs[high_trans] - high_cut) / roll
            gain[high_trans] = 0.5 * (1.0 + np.cos(np.pi * t_high))

        filtered = np.fft.irfft(spec * gain, n=len(x)).astype(np.float32)

        if len(filtered) >= int(0.45 * sr):
            frame_len = min(400, len(filtered))
            n_frames = len(filtered) // frame_len
            if n_frames >= 8:
                frames = filtered[:n_frames * frame_len].reshape(n_frames, frame_len)
                frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
                thresh = float(np.percentile(frame_rms, 30))
                kept = frames[frame_rms >= thresh]
                if len(kept) >= 6:
                    return kept.reshape(-1).astype(np.float32)

        return filtered

    def _diarize_acoustic_clustering(
        self,
        audio_path: str,
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        """
        Volume-invariant, vocal-band acoustic speaker diarization:
        1. Keeps coherent ASR turns <=4.5s unsplit and uses non-overlapping sub-windows for longer
           turns or VAD islands so shared samples never inflate spurious cluster scores.
        2. Strips sub-bass/high music via _extract_vocal_band_audio and normalizes to unit RMS.
        3. Extracts vocal-tract MFCC[1:20] + Delta-MFCC + spectral centroid + rolloff + contrast +
           modest log-F0 contour features.
        4. Clusters embeddings with single-speaker dispersion guards, regularized scaling, parsimony-
           penalized silhouette optimization, and raw centroid merge verification.
        """
        logger.info(f"[DIARIZATION] Executing local acoustic speaker clustering on '{audio_path}'...")

        if not LIBROSA_AVAILABLE:
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=100.0, duration=100.0, confidence=1.0)]

        try:
            y, sr = librosa.load(audio_path, sr=16000, mono=True)
            total_duration = librosa.get_duration(y=y, sr=sr)
        except Exception as e:
            raise DiarizationError(f"Failed to load audio for acoustic diarization: {e}")

        # Generate non-overlapping analysis windows aligned to ASR segments or voiced speech regions
        intervals: List[Tuple[float, float, Dict[str, Any]]] = []

        def _append_subwindows(s_t: float, e_t: float, prefix: str) -> None:
            dur = e_t - s_t
            if dur < 0.20:
                return
            if prefix == "asr":
                if dur <= 6.50:
                    intervals.append((s_t, e_t, {"source": prefix}))
                else:
                    w_size = 3.25
                    w_step = w_size
                    cur = s_t
                    while cur + 0.50 <= e_t:
                        w_end = min(e_t, cur + w_size)
                        if (e_t - w_end) < 0.50:
                            w_end = e_t
                        intervals.append((cur, w_end, {"source": f"{prefix}_sub"}))
                        if w_end >= e_t:
                            break
                        cur += w_step
            else:
                if dur <= 1.35:
                    intervals.append((s_t, e_t, {"source": prefix}))
                else:
                    w_size, w_step = 1.0, 1.0
                    cur = s_t
                    while cur + 0.45 <= e_t:
                        w_end = min(e_t, cur + w_size)
                        if (e_t - w_end) < 0.45:
                            w_end = e_t
                        intervals.append((cur, w_end, {"source": f"{prefix}_sub"}))
                        if w_end >= e_t:
                            break
                        cur += w_step

        if asr_segments:
            for seg in asr_segments:
                s_t = max(0.0, float(seg.get("start", seg.get("original_start", 0.0))))
                e_t = min(total_duration, float(seg.get("end", seg.get("original_end", s_t))))
                _append_subwindows(s_t, e_t, "asr")
        else:
            try:
                voiced_spans = librosa.effects.split(y, top_db=28, frame_length=512, hop_length=160)
            except Exception:
                voiced_spans = np.array([[0, len(y)]])

            for s_idx, e_idx in voiced_spans:
                s_t = float(s_idx) / float(sr)
                e_t = float(e_idx) / float(sr)
                _append_subwindows(s_t, e_t, "vad")

        if not intervals:
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=total_duration, duration=total_duration, confidence=1.0)]

        # Extract volume-invariant vocal-tract embeddings for each window
        embeddings: List[np.ndarray] = []
        valid_intervals: List[Tuple[float, float, Dict[str, Any]]] = []
        noise_floor_rms = float(np.percentile(np.abs(y), 15)) if len(y) > 0 else 0.001

        for start_t, end_t, meta in intervals:
            start_sample = int(start_t * sr)
            end_sample = min(len(y), int(end_t * sr))
            chunk = y[start_sample:end_sample]

            if len(chunk) < int(0.15 * sr):
                continue

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < 0.004:
                continue

            # Strip sub-bass/upper-band music and pause fill before vocal-tract extraction
            chunk_vocal = self._extract_vocal_band_audio(chunk, sr=sr)
            v_rms = float(np.sqrt(np.mean(chunk_vocal ** 2)))
            if v_rms < 1e-6:
                chunk_vocal = chunk
                v_rms = rms

            # Volume-invariant normalization so speaking volume shifts never split a speaker
            chunk_norm = (chunk_vocal / (v_rms + 1e-6)).astype(np.float32)

            # Extract MFCCs excluding c0 log-energy to decouple amplitude from vocal-tract timbre
            mfcc_full = librosa.feature.mfcc(y=chunk_norm, sr=sr, n_mfcc=20)
            mfcc = mfcc_full[1:20, :] if mfcc_full.shape[0] > 1 else mfcc_full

            if mfcc.shape[1] >= 3:
                w = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
                w = max(3, w)
                delta = librosa.feature.delta(mfcc, width=w)
            else:
                delta = np.zeros_like(mfcc)

            spec_cent = librosa.feature.spectral_centroid(y=chunk_norm, sr=sr)
            spec_roll = librosa.feature.spectral_rolloff(y=chunk_norm, sr=sr, roll_percent=0.85)
            try:
                spec_contrast = librosa.feature.spectral_contrast(y=chunk_norm, sr=sr, n_bands=5)
                contrast_mean = np.mean(spec_contrast, axis=1)
            except Exception:
                contrast_mean = np.zeros(6, dtype=np.float32)

            # Voiced-gated log-F0 feature (prevents unvoiced sibilants from inflating pitch while
            # clearly separating male vs. female vocal registers on shared studio microphones)
            win_f0_hz = 0.0
            try:
                yin_f0 = librosa.yin(chunk_norm, fmin=65, fmax=360, sr=sr)
                rms_f = librosa.feature.rms(y=chunk_norm)[0]
                zcr_f = librosa.feature.zero_crossing_rate(y=chunk_norm)[0]
                n_f = min(len(yin_f0), len(rms_f), len(zcr_f))
                if n_f > 0:
                    yin_sub = yin_f0[:n_f]
                    rms_gate = max(0.05, float(np.percentile(rms_f[:n_f], 35)) * 0.75)
                    valid_yin = yin_sub[
                        (yin_sub >= 70.0)
                        & (yin_sub <= 350.0)
                        & (rms_f[:n_f] >= rms_gate)
                        & (zcr_f[:n_f] < 0.20)
                    ]
                    if len(valid_yin) >= 5:
                        win_f0_hz = float(np.median(valid_yin))
                log_f0_feat = (
                    np.array([math.log2(win_f0_hz / 160.0) * 1.2], dtype=np.float32)
                    if win_f0_hz > 0.0
                    else np.array([0.0], dtype=np.float32)
                )
            except Exception:
                log_f0_feat = np.array([0.0], dtype=np.float32)

            feat = np.concatenate([
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.mean(delta, axis=1),
                np.mean(spec_cent, axis=1) / 4000.0,
                np.mean(spec_roll, axis=1) / 8000.0,
                contrast_mean / 40.0,
                log_f0_feat,
            ]).astype(np.float32)

            norm = float(np.linalg.norm(feat))
            if norm > 0:
                feat = feat / norm

            snr_est = 20.0 * math.log10((rms + 1e-6) / (noise_floor_rms + 1e-6))
            meta_copy = dict(meta)
            meta_copy["dur"] = end_t - start_t
            meta_copy["snr_db"] = snr_est
            meta_copy["f0_hz"] = win_f0_hz
            embeddings.append(feat)
            valid_intervals.append((start_t, end_t, meta_copy))

        if len(embeddings) <= 1:
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=total_duration, duration=total_duration, confidence=0.85)]

        emb_matrix = np.array(embeddings, dtype=np.float32)

        # Cluster embeddings & compute per-window assignment confidence
        labels, confidences, uncertainty_reasons = self._cluster_embeddings_with_confidence(emb_matrix, valid_intervals)

        # Build speaker segments
        raw_segments: List[SpeakerSegment] = []
        for (st, et, _), lbl, conf, u_reason in zip(valid_intervals, labels, confidences, uncertainty_reasons):
            spk_id = f"SPEAKER_{lbl:02d}"
            raw_segments.append(
                SpeakerSegment(
                    speaker_id=spk_id,
                    start=st,
                    end=et,
                    duration=et - st,
                    confidence=conf,
                    is_uncertain=(conf < 0.65),
                    uncertainty_reason=u_reason if conf < 0.65 else None,
                    overlap_detected=False,
                )
            )

        raw_segments.sort(key=lambda s: s.start)
        merged = self._merge_adjacent_same_speaker(raw_segments)
        smoothed = self._smooth_diarization_turns(merged, min_turn_duration=0.35, collar_tolerance=0.25)
        logger.info(
            f"[DIARIZATION] Identified {len(set(s.speaker_id for s in smoothed))} unique speaker(s) "
            f"across {len(smoothed)} smoothed segment(s) (uncertain={sum(1 for s in smoothed if s.is_uncertain)})."
        )
        return smoothed

    def _cluster_embeddings(self, emb_matrix: np.ndarray) -> List[int]:
        """Clusters speaker feature vectors using single-speaker guard + whitened silhouette optimization."""
        labels, _, _ = self._cluster_embeddings_with_confidence(emb_matrix, None)
        return labels

    def _cluster_embeddings_with_confidence(
        self,
        emb_matrix: np.ndarray,
        intervals_meta: Optional[List[Tuple[float, float, Dict[str, Any]]]] = None,
    ) -> Tuple[List[int], List[float], List[Optional[str]]]:
        """
        Clusters speaker feature vectors and computes calibrated per-window assignment confidence
        and uncertainty reasons from cluster centroid cosine margins and duration/SNR.
        """
        n = len(emb_matrix)
        if n <= 1:
            return [0] * n, [0.90] * n, [None] * n

        try:
            from sklearn.cluster import AgglomerativeClustering
            from sklearn.metrics import silhouette_score

            # Detect genuine bimodal male+female F0 registers so two speakers sharing the same
            # microphone EQ never collapse into a single speaker
            win_f0_arr = np.array(
                [float(m[2].get("f0_hz", 0.0) or 0.0) for m in intervals_meta] if intervals_meta else [0.0] * n,
                dtype=np.float32,
            )
            win_dur_arr = np.array(
                [float(m[2].get("dur", 1.0) or 1.0) for m in intervals_meta] if intervals_meta else [1.0] * n,
                dtype=np.float32,
            )
            reliable_f0 = win_f0_arr[(win_f0_arr >= 70.0) & (win_dur_arr >= 0.40)]
            male_reg_cnt = int(np.sum(reliable_f0 <= 155.0))
            female_reg_cnt = int(np.sum(reliable_f0 >= 180.0))
            has_bimodal_registers = (
                (male_reg_cnt >= 2 and female_reg_cnt >= 2)
                or (n <= 5 and male_reg_cnt >= 1 and female_reg_cnt >= 1 and (float(np.max(reliable_f0)) - float(np.min(reliable_f0))) >= 45.0)
            ) if len(reliable_f0) >= 2 else False

            # Check raw L2 cosine dispersion BEFORE regularized standardization (upper tail avoids
            # collapsing asymmetric 70%/30% multi-speaker tracks to median=within-dominant-speaker distance):
            sim_matrix = np.clip(emb_matrix @ emb_matrix.T, -1.0, 1.0)
            triu_idx = np.triu_indices(n, k=1)
            pairwise_dist = 1.0 - sim_matrix[triu_idx]
            p96_dist = float(np.percentile(pairwise_dist, 96)) if len(pairwise_dist) > 0 else 0.0

            if (self.min_speakers is None or self.min_speakers <= 1) and p96_dist < 0.022 and not has_bimodal_registers:
                return [0] * n, [0.95] * n, [None] * n

            # Regularized feature standardization prevents near-constant noise dimensions from dominating
            std = np.maximum(np.std(emb_matrix, axis=0), 0.015)
            X_norm = (emb_matrix - np.mean(emb_matrix, axis=0)) / std

            best_labels = [0] * n
            best_score = -1.0

            # Determine speaker bounds (silhouette score requires at least 2 clusters)
            min_k = max(2, self.min_speakers or 2)
            max_k = min(n - 1, self.max_speakers or 6)

            def _clusters_have_distinct_registers(lbls: np.ndarray, uid_a: int, uid_b: int) -> bool:
                fa = win_f0_arr[(lbls == uid_a) & (win_f0_arr >= 70.0)]
                fb = win_f0_arr[(lbls == uid_b) & (win_f0_arr >= 70.0)]
                if len(fa) == 0 or len(fb) == 0:
                    return False
                ma, mb = float(np.median(fa)), float(np.median(fb))
                low_m, high_m = (ma, mb) if ma < mb else (mb, ma)
                return low_m <= 158.0 and high_m >= 178.0 and (high_m - low_m) >= 35.0

            def _raw_centroids_separated(lbls: np.ndarray, min_sep: float = 0.006) -> bool:
                u_ids = sorted(set(int(v) for v in lbls))
                if len(u_ids) < 2:
                    return False
                r_centroids = []
                for uid in u_ids:
                    c = np.mean(emb_matrix[lbls == uid], axis=0)
                    c_n = float(np.linalg.norm(c))
                    r_centroids.append(c / (c_n + 1e-8))
                for i in range(len(r_centroids)):
                    for j in range(i + 1, len(r_centroids)):
                        if (1.0 - float(np.dot(r_centroids[i], r_centroids[j]))) < min_sep:
                            if not _clusters_have_distinct_registers(lbls, u_ids[i], u_ids[j]):
                                return False
                return True

            if max_k >= min_k:
                for k in range(min_k, max_k + 1):
                    clustering = AgglomerativeClustering(
                        n_clusters=k,
                        metric="cosine",
                        linkage="average"
                    )
                    candidate_labels = clustering.fit_predict(X_norm)
                    if len(np.unique(candidate_labels)) < 2:
                        continue
                    bincounts = np.bincount(candidate_labels)
                    if np.min(bincounts) < 2 and n >= k * 3:
                        continue
                    score = float(silhouette_score(X_norm, candidate_labels, metric="cosine"))
                    is_balanced_pair = (k == 2 and n >= 10 and int(np.min(bincounts)) >= int(0.10 * n))
                    k_min_sep = (0.0032 if (is_balanced_pair and score >= 0.115) else (0.0045 if k == 2 else 0.006))
                    if not _raw_centroids_separated(candidate_labels, min_sep=k_min_sep) and k > (self.min_speakers or 0):
                        continue
                    eff_score = score - 0.020 * (k - 2)
                    if score >= 0.07 and eff_score > best_score:
                        best_score = eff_score
                        best_labels = candidate_labels

            # Iterative post-clustering raw L2 centroid merge pass to collapse false music/prosody splits
            labels_arr = np.array(best_labels, dtype=int)
            forced_min = max(1, int(self.min_speakers or 1))
            while len(set(labels_arr.tolist())) > forced_min:
                u_ids = sorted(set(labels_arr.tolist()))
                if len(u_ids) == 2:
                    bc_min = min(int(np.sum(labels_arr == uid)) for uid in u_ids)
                    is_bal_2 = (n >= 10 and bc_min >= int(0.10 * n) and best_score >= 0.115)
                    merge_thresh = 0.0032 if is_bal_2 else 0.0045
                else:
                    merge_thresh = 0.006
                r_centroids = {}
                for uid in u_ids:
                    c = np.mean(emb_matrix[labels_arr == uid], axis=0)
                    r_centroids[uid] = c / (float(np.linalg.norm(c)) + 1e-8)
                closest_pair = None
                closest_dist = 1.0
                for i in range(len(u_ids)):
                    for j in range(i + 1, len(u_ids)):
                        if _clusters_have_distinct_registers(labels_arr, u_ids[i], u_ids[j]):
                            continue
                        d_ij = 1.0 - float(np.dot(r_centroids[u_ids[i]], r_centroids[u_ids[j]]))
                        if d_ij < closest_dist:
                            closest_dist = d_ij
                            closest_pair = (u_ids[i], u_ids[j])
                if closest_pair is not None and closest_dist < merge_thresh:
                    keep_id, merge_id = closest_pair
                    labels_arr[labels_arr == merge_id] = keep_id
                else:
                    break
            best_labels = labels_arr.tolist()

            # Remap labels chronologically 0..K by first appearance
            label_map: Dict[int, int] = {}
            remapped: List[int] = []
            curr_id = 0
            for lbl in best_labels:
                if int(lbl) not in label_map:
                    label_map[int(lbl)] = curr_id
                    curr_id += 1
                remapped.append(label_map[int(lbl)])

            # Compute per-window calibrated confidence from cluster centroid cosine margin
            unique_ids = sorted(set(remapped))
            confidences: List[float] = []
            reasons: List[Optional[str]] = []

            if len(unique_ids) == 1:
                for idx in range(n):
                    dur = float(intervals_meta[idx][2].get("dur", 1.0)) if intervals_meta else 1.0
                    base_c = 0.94 if dur >= 0.6 else 0.78
                    confidences.append(round(base_c, 3))
                    reasons.append(None)
                return remapped, confidences, reasons

            # L2 normalize X_norm row-wise for clean centroid cosine margin computation
            x_norms = np.linalg.norm(X_norm, axis=1, keepdims=True) + 1e-8
            X_unit = X_norm / x_norms
            centroids: Dict[int, np.ndarray] = {}
            remapped_arr = np.array(remapped)
            for uid in unique_ids:
                c_vec = np.mean(X_unit[remapped_arr == uid], axis=0)
                c_norm = np.linalg.norm(c_vec) + 1e-8
                centroids[uid] = c_vec / c_norm

            for idx in range(n):
                own_id = remapped[idx]
                sim_own = float(np.dot(X_unit[idx], centroids[own_id]))
                other_sims = [float(np.dot(X_unit[idx], c)) for cid, c in centroids.items() if cid != own_id]
                sim_other = max(other_sims) if other_sims else 0.0
                margin = sim_own - sim_other  # positive means closer to own cluster than any other

                dur = float(intervals_meta[idx][2].get("dur", 1.0)) if intervals_meta else 1.0
                snr_db = float(intervals_meta[idx][2].get("snr_db", 15.0)) if intervals_meta else 15.0

                raw_conf = 0.52 + 0.55 * margin
                u_reason: Optional[str] = None
                if margin < 0.18:
                    u_reason = "low_speaker_margin"
                if dur < 0.45:
                    raw_conf -= 0.12
                    u_reason = u_reason or "short_utterance_turn"
                if snr_db < 6.0:
                    raw_conf -= 0.10
                    u_reason = u_reason or "high_background_noise"

                clamped_conf = round(float(np.clip(raw_conf, 0.35, 0.98)), 3)
                confidences.append(clamped_conf)
                reasons.append(u_reason if clamped_conf < 0.65 else None)

            return remapped, confidences, reasons

        except Exception as e:
            logger.warning(f"Clustering optimization note: {e}. Falling back to single speaker.")
            return [0] * n, [0.70] * n, ["clustering_fallback"] * n

    def _merge_adjacent_same_speaker(self, segments: List[SpeakerSegment], gap_tolerance: float = 0.5) -> List[SpeakerSegment]:
        """Merges contiguous or near-contiguous intervals assigned to the same speaker."""
        if not segments:
            return []

        merged: List[SpeakerSegment] = [segments[0]]
        for seg in segments[1:]:
            last = merged[-1]
            if seg.speaker_id == last.speaker_id and (seg.start - last.end) <= gap_tolerance:
                # Weighted confidence by duration
                d_last = max(0.01, last.duration)
                d_seg = max(0.01, seg.duration)
                w_conf = round((last.confidence * d_last + seg.confidence * d_seg) / (d_last + d_seg), 3)
                is_unc = w_conf < 0.65
                merged[-1] = SpeakerSegment(
                    speaker_id=last.speaker_id,
                    start=last.start,
                    end=max(last.end, seg.end),
                    duration=max(last.end, seg.end) - last.start,
                    confidence=w_conf,
                    is_uncertain=is_unc,
                    uncertainty_reason=(last.uncertainty_reason or seg.uncertainty_reason) if is_unc else None,
                    overlap_detected=bool(last.overlap_detected or seg.overlap_detected),
                )
            else:
                if seg.start < last.end - 0.02:
                    last.overlap_detected = True
                    seg.overlap_detected = True
                merged.append(seg)

        return merged

    def _smooth_diarization_turns(
        self,
        segments: List[SpeakerSegment],
        min_turn_duration: float = 0.35,
        collar_tolerance: float = 0.25
    ) -> List[SpeakerSegment]:
        """
        Applies turn smoothing:
        1. Eliminates short jitter turns (< min_turn_duration) between identical speakers.
        2. Absorbs spurious isolated blips into dominant neighboring speaker intervals.
        """
        if len(segments) <= 2:
            return segments

        smoothed: List[SpeakerSegment] = []
        i = 0
        while i < len(segments):
            curr = segments[i]
            # Check if brief spike between two segments of the same speaker
            if i > 0 and i < len(segments) - 1:
                prev_seg = smoothed[-1]
                next_seg = segments[i + 1]
                if prev_seg.speaker_id == next_seg.speaker_id and curr.duration < min_turn_duration:
                    avg_c = round((prev_seg.confidence + next_seg.confidence) / 2.0, 3)
                    smoothed[-1] = SpeakerSegment(
                        speaker_id=prev_seg.speaker_id,
                        start=prev_seg.start,
                        end=next_seg.end,
                        duration=next_seg.end - prev_seg.start,
                        confidence=avg_c,
                        is_uncertain=(avg_c < 0.65),
                        uncertainty_reason=(prev_seg.uncertainty_reason or next_seg.uncertainty_reason) if avg_c < 0.65 else None,
                        overlap_detected=bool(prev_seg.overlap_detected or curr.overlap_detected or next_seg.overlap_detected),
                    )
                    i += 2
                    continue

            smoothed.append(curr)
            i += 1

        return self._merge_adjacent_same_speaker(smoothed, gap_tolerance=collar_tolerance)

    def assign_speakers_to_asr_segments(
        self,
        asr_segments: List[Dict[str, Any]],
        diarization_segments: List[SpeakerSegment]
    ) -> List[Dict[str, Any]]:
        """
        Assigns exclusive, high-confidence speaker IDs to each ASR segment based on temporal overlap.
        When an ASR segment contains word timestamps spanning multiple speaker turns (even brief
        2-word interruptions), splits the segment into distinct single-speaker utterances and propagates
        speaker confidence, uncertainty flags, and overlap detection.
        """
        if not diarization_segments:
            for s in asr_segments:
                s["speaker_id"] = "SPEAKER_00"
                s["speaker_confidence"] = 0.70
                s["is_uncertain"] = False
                s["overlap_detected"] = False
            return asr_segments

        def get_speaker_and_meta(s_t: float, e_t: float) -> Tuple[str, float, bool, Optional[str], bool]:
            # Compute overlap duration with each diarization turn
            overlaps: Dict[str, float] = {}
            best_seg: Optional[SpeakerSegment] = None
            max_ov = 0.0
            active_turn_speakers = set()

            for d in diarization_segments:
                ov = min(e_t, d.end) - max(s_t, d.start)
                if ov > 0.0:
                    active_turn_speakers.add(d.speaker_id)
                    overlaps[d.speaker_id] = overlaps.get(d.speaker_id, 0.0) + ov
                    if ov > max_ov:
                        max_ov = ov
                        best_seg = d

            overlap_flag = len(active_turn_speakers) > 1 or bool(best_seg and best_seg.overlap_detected)

            if overlaps and best_seg is not None:
                tot_ov = sum(overlaps.values())
                top_spk = max(overlaps.items(), key=lambda x: x[1])[0]
                dom_ratio = overlaps[top_spk] / tot_ov if tot_ov > 0 else 1.0
                comb_conf = round(float(best_seg.confidence) * dom_ratio, 3)
                is_unc = bool(best_seg.is_uncertain or comb_conf < 0.65)
                reason = best_seg.uncertainty_reason or ("overlapping_speakers" if overlap_flag and dom_ratio < 0.75 else ("low_speaker_margin" if is_unc else None))
                return top_spk, comb_conf, is_unc, reason, overlap_flag

            # Nearest fallback if between pauses
            mid_t = (s_t + e_t) / 2.0
            nearest = min(diarization_segments, key=lambda d: min(abs(mid_t - d.start), abs(mid_t - d.end)))
            return nearest.speaker_id, round(min(0.75, nearest.confidence), 3), True, "nearest_speaker_fallback", overlap_flag

        output_segments: List[Dict[str, Any]] = []
        seg_counter = 1

        for asr_seg in asr_segments:
            words = asr_seg.get("words", [])
            a_start = float(asr_seg.get("start", asr_seg.get("original_start", 0.0)))
            a_end = float(asr_seg.get("end", asr_seg.get("original_end", a_start + 0.1)))

            if words and len(words) >= 2:
                word_chunks = []
                current_chunk_spk = None
                current_chunk_words = []

                for w in words:
                    w_dict = w.to_dict() if hasattr(w, "to_dict") else dict(w)
                    w_s = float(w_dict.get("start", a_start))
                    w_e = float(w_dict.get("end", a_end))
                    w_spk, _, _, _, _ = get_speaker_and_meta(w_s, w_e)

                    if current_chunk_spk is None:
                        current_chunk_spk = w_spk
                        current_chunk_words = [w_dict]
                    elif w_spk == current_chunk_spk:
                        current_chunk_words.append(w_dict)
                    else:
                        if len(current_chunk_words) >= 2:
                            word_chunks.append((current_chunk_spk, current_chunk_words))
                            current_chunk_spk = w_spk
                            current_chunk_words = [w_dict]
                        else:
                            current_chunk_words.append(w_dict)
                            current_chunk_spk = w_spk

                if current_chunk_words:
                    word_chunks.append((current_chunk_spk, current_chunk_words))

                valid_split_chunks = (
                    len(word_chunks) > 1
                    and all(
                        len(cw) >= 2
                        and (float(cw[-1].get("end", a_end)) - float(cw[0].get("start", a_start))) >= 0.40
                        for _, cw in word_chunks
                    )
                )
                if valid_split_chunks:
                    for spk, chunk_w in word_chunks:
                        c_start = float(chunk_w[0].get("start", a_start))
                        c_end = float(chunk_w[-1].get("end", a_end))
                        c_text = " ".join(w.get("word", "") for w in chunk_w).strip()
                        if not c_text:
                            continue
                        _, c_conf, c_unc, c_reason, c_ov = get_speaker_and_meta(c_start, c_end)
                        output_segments.append({
                            "segment_id": seg_counter,
                            "speaker_id": spk,
                            "start": round(c_start, 2),
                            "end": round(c_end, 2),
                            "duration": round(c_end - c_start, 2),
                            "text": c_text,
                            "words": chunk_w,
                            "speaker_confidence": c_conf,
                            "is_uncertain": c_unc,
                            "uncertainty_reason": c_reason,
                            "overlap_detected": c_ov,
                        })
                        seg_counter += 1
                    continue

            # Single speaker assignment for segment
            best_speaker, seg_conf, seg_unc, seg_reason, seg_ov = get_speaker_and_meta(a_start, a_end)
            seg_copy = dict(asr_seg)
            seg_copy["segment_id"] = seg_counter
            seg_copy["speaker_id"] = best_speaker
            seg_copy["speaker_confidence"] = seg_conf
            seg_copy["is_uncertain"] = seg_unc
            seg_copy["uncertainty_reason"] = seg_reason
            seg_copy["overlap_detected"] = seg_ov
            output_segments.append(seg_copy)
            seg_counter += 1

        return output_segments

    def diarize_and_align_asr(
        self,
        audio_path: Union[str, Path],
        asr_segments: List[Dict[str, Any]],
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        End-to-end convenience method: executes diarization and assigns speaker IDs to ASR segments.
        Optionally writes diarization summary JSON.
        """
        import json
        diar_segments = self.diarize(audio_path, asr_segments)
        aligned = self.assign_speakers_to_asr_segments(asr_segments, diar_segments)
        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "speaker_count": len(set(s.get("speaker_id", "SPEAKER_00") for s in aligned)),
                    "speakers": sorted(list(set(s.get("speaker_id", "SPEAKER_00") for s in aligned))),
                    "segments": [s.to_dict() if hasattr(s, "to_dict") else s for s in diar_segments]
                }, f, indent=2)
        return aligned

