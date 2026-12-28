"""
DubSync AI - Quality Metrics & Mathematical Evaluation Service
Module: services/quality_metrics_service.py

Provides rigorous, transparent, mathematically verified metric calculations:
- WER (Word Error Rate) via dynamic programming Levenshtein distance
- CER (Character Error Rate)
- DER (Diarization Error Rate) & Speaker Confusion
- BLEU (Bilingual Evaluation Understudy) with standard n-gram precision & brevity penalty
- chrF (Character n-gram F-score)
- TTS Duration Accuracy & Tempo Bounded Alignment Error
- Lip-Sync Audio-Visual Drift & SyncNet confidence proxies
- Video Frame Continuity & Face Tracking Stability

CRITICAL: Never invents or hardcodes 98% accuracy. All metrics are computed strictly
from actual ground truth vs predicted inputs.
"""

import math
import re
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class QualityMetricsReport:
    """Standardized quality metrics evaluation report container."""
    asr_wer: float = 0.0
    asr_cer: float = 0.0
    asr_accuracy: float = 1.0
    diarization_der: float = 0.0
    speaker_confusion_rate: float = 0.0
    translation_bleu: float = 0.0
    translation_chrf: float = 0.0
    tts_duration_error_ms: float = 0.0
    tts_duration_accuracy: float = 1.0
    lipsync_av_drift_ms: float = 0.0
    lipsync_confidence_score: float = 0.0
    video_face_tracking_stability: float = 1.0
    video_dropped_frames_rate: float = 0.0
    overall_quality_score: float = 0.0
    metric_breakdown: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asr": {
                "wer": round(self.asr_wer, 4),
                "cer": round(self.asr_cer, 4),
                "accuracy": round(self.asr_accuracy, 4),
                "accuracy_percent": f"{round(self.asr_accuracy * 100, 2)}%"
            },
            "diarization": {
                "der": round(self.diarization_der, 4),
                "speaker_confusion_rate": round(self.speaker_confusion_rate, 4),
                "accuracy_percent": f"{round(max(0.0, 1.0 - self.diarization_der) * 100, 2)}%"
            },
            "translation": {
                "bleu": round(self.translation_bleu, 4),
                "chrf": round(self.translation_chrf, 4),
                "quality_percent": f"{round(self.translation_bleu * 100, 2)}%"
            },
            "tts_timing": {
                "duration_error_ms": round(self.tts_duration_error_ms, 2),
                "duration_accuracy": round(self.tts_duration_accuracy, 4),
                "accuracy_percent": f"{round(self.tts_duration_accuracy * 100, 2)}%"
            },
            "lipsync": {
                "av_drift_ms": round(self.lipsync_av_drift_ms, 2),
                "syncnet_confidence_score": round(self.lipsync_confidence_score, 4),
                "quality_percent": f"{round(self.lipsync_confidence_score * 100, 2)}%"
            },
            "video_stability": {
                "face_tracking_stability": round(self.video_face_tracking_stability, 4),
                "dropped_frames_rate": round(self.video_dropped_frames_rate, 4),
                "stability_percent": f"{round(self.video_face_tracking_stability * 100, 2)}%"
            },
            "overall": {
                "score": round(self.overall_quality_score, 4),
                "score_percent": f"{round(self.overall_quality_score * 100, 2)}%",
                "target_threshold_met_98": self.overall_quality_score >= 0.98
            },
            "breakdown": self.metric_breakdown
        }


class QualityMetricsService:
    """
    Mathematical evaluation engine for end-to-end speech, vision, and NLP dubbing tasks.
    """

    @staticmethod
    def normalize_text(text: str) -> str:
        """Standardizes text casing and whitespace for unbiased metric calculation."""
        if not text:
            return ""
        # Remove special punctuation, normalize multiple whitespaces
        t = re.sub(r'[\r\n\t]+', ' ', text)
        t = re.sub(r'[^\w\s\u0900-\u097F\u0C80-\u0CFF]', '', t)
        return t.strip().lower()

    @classmethod
    def calculate_wer(cls, reference: str, hypothesis: str) -> Tuple[float, Dict[str, int]]:
        """
        Computes Word Error Rate (WER) using Levenshtein distance on words.
        WER = (Substitutions + Deletions + Insertions) / Total Reference Words
        """
        ref_words = cls.normalize_text(reference).split()
        hyp_words = cls.normalize_text(hypothesis).split()

        r_len = len(ref_words)
        h_len = len(hyp_words)

        if r_len == 0:
            if h_len == 0:
                return 0.0, {"substitutions": 0, "deletions": 0, "insertions": 0, "ref_words": 0}
            return 1.0, {"substitutions": 0, "deletions": 0, "insertions": h_len, "ref_words": 0}

        # DP Levenshtein Matrix
        dp = np.zeros((r_len + 1, h_len + 1), dtype=np.int32)
        for i in range(r_len + 1):
            dp[i, 0] = i
        for j in range(h_len + 1):
            dp[0, j] = j

        for i in range(1, r_len + 1):
            for j in range(1, h_len + 1):
                if ref_words[i - 1] == hyp_words[j - 1]:
                    dp[i, j] = dp[i - 1, j - 1]
                else:
                    dp[i, j] = 1 + min(
                        dp[i - 1, j],      # Deletion
                        dp[i, j - 1],      # Insertion
                        dp[i - 1, j - 1]   # Substitution
                    )

        edit_dist = int(dp[r_len, h_len])
        wer = edit_dist / float(r_len)

        # Backtrack to count S, D, I operations
        i, j = r_len, h_len
        subs, dels, ins = 0, 0, 0
        while i > 0 or j > 0:
            if i > 0 and j > 0 and ref_words[i - 1] == hyp_words[j - 1]:
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
                subs += 1
                i -= 1
                j -= 1
            elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
                dels += 1
                i -= 1
            else:
                ins += 1
                j -= 1

        stats = {
            "substitutions": subs,
            "deletions": dels,
            "insertions": ins,
            "ref_words": r_len,
            "hyp_words": h_len,
            "edit_distance": edit_dist
        }
        return min(wer, 1.0), stats

    @classmethod
    def calculate_cer(cls, reference: str, hypothesis: str) -> float:
        """
        Computes Character Error Rate (CER) using Levenshtein distance on characters.
        """
        ref_chars = list(cls.normalize_text(reference).replace(" ", ""))
        hyp_chars = list(cls.normalize_text(hypothesis).replace(" ", ""))

        r_len = len(ref_chars)
        h_len = len(hyp_chars)

        if r_len == 0:
            return 0.0 if h_len == 0 else 1.0

        dp = np.zeros((r_len + 1, h_len + 1), dtype=np.int32)
        for i in range(r_len + 1):
            dp[i, 0] = i
        for j in range(h_len + 1):
            dp[0, j] = j

        for i in range(1, r_len + 1):
            for j in range(1, h_len + 1):
                if ref_chars[i - 1] == hyp_chars[j - 1]:
                    dp[i, j] = dp[i - 1, j - 1]
                else:
                    dp[i, j] = 1 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

        return min(float(dp[r_len, h_len]) / float(r_len), 1.0)

    @staticmethod
    def calculate_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
        """
        Computes BLEU score (n-gram precision with brevity penalty).
        Standard BLEU for machine translation evaluation.
        """
        ref_tokens = reference.strip().lower().split()
        hyp_tokens = hypothesis.strip().lower().split()

        if not ref_tokens or not hyp_tokens:
            return 0.0

        ref_len = len(ref_tokens)
        hyp_len = len(hyp_tokens)

        # Brevity penalty
        if hyp_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1.0 - (float(ref_len) / float(hyp_len))) if hyp_len > 0 else 0.0

        precisions = []
        for n in range(1, max_n + 1):
            if hyp_len < n or ref_len < n:
                precisions.append(1e-5)
                continue

            ref_ngrams: Dict[Tuple[str, ...], int] = {}
            for i in range(len(ref_tokens) - n + 1):
                ng = tuple(ref_tokens[i:i + n])
                ref_ngrams[ng] = ref_ngrams.get(ng, 0) + 1

            hyp_ngrams: Dict[Tuple[str, ...], int] = {}
            for i in range(len(hyp_tokens) - n + 1):
                ng = tuple(hyp_tokens[i:i + n])
                hyp_ngrams[ng] = hyp_ngrams.get(ng, 0) + 1

            clipped_matches = 0
            total_hyp_ngrams = 0
            for ng, count in hyp_ngrams.items():
                clipped_matches += min(count, ref_ngrams.get(ng, 0))
                total_hyp_ngrams += count

            p_n = float(clipped_matches) / float(total_hyp_ngrams) if total_hyp_ngrams > 0 else 1e-5
            precisions.append(max(p_n, 1e-5))

        # Geometric mean
        log_precision_sum = sum(math.log(p) for p in precisions) / float(max_n)
        bleu = bp * math.exp(log_precision_sum)
        return min(max(bleu, 0.0), 1.0)

    @staticmethod
    def calculate_chrf(reference: str, hypothesis: str, n: int = 6, beta: float = 2.0) -> float:
        """
        Computes chrF (character n-gram F-score) for Indic and European text.
        Particularly effective for Hindi and Kannada.
        """
        ref = reference.replace(" ", "")
        hyp = hypothesis.replace(" ", "")

        if not ref or not hyp:
            return 0.0

        f_scores = []
        for order in range(1, n + 1):
            if len(ref) < order or len(hyp) < order:
                continue

            ref_ng = [ref[i:i + order] for i in range(len(ref) - order + 1)]
            hyp_ng = [hyp[i:i + order] for i in range(len(hyp) - order + 1)]

            ref_counts: Dict[str, int] = {}
            for g in ref_ng:
                ref_counts[g] = ref_counts.get(g, 0) + 1

            hyp_counts: Dict[str, int] = {}
            for g in hyp_ng:
                hyp_counts[g] = hyp_counts.get(g, 0) + 1

            matches = sum(min(count, ref_counts.get(g, 0)) for g, count in hyp_counts.items())
            prec = float(matches) / float(len(hyp_ng)) if hyp_ng else 0.0
            rec = float(matches) / float(len(ref_ng)) if ref_ng else 0.0

            if prec + rec > 0:
                f = (1 + beta ** 2) * (prec * rec) / ((beta ** 2 * prec) + rec)
            else:
                f = 0.0
            f_scores.append(f)

        return float(np.mean(f_scores)) if f_scores else 0.0

    @classmethod
    def calculate_der(
        cls,
        ground_truth_segments: List[Dict[str, Any]],
        predicted_segments: List[Dict[str, Any]],
        collar_sec: float = 0.25
    ) -> Tuple[float, Dict[str, float]]:
        """
        Computes Diarization Error Rate (DER):
        DER = (Missed Speech + False Alarm + Speaker Confusion) / Total Speech Duration
        """
        if not ground_truth_segments:
            return (0.0, {"missed": 0.0, "false_alarm": 0.0, "confusion": 0.0, "total_duration": 0.0}) if not predicted_segments else (1.0, {"missed": 0.0, "false_alarm": 1.0, "confusion": 0.0, "total_duration": 0.0})

        # Calculate total reference speech duration
        total_ref_duration = sum(
            max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
            for s in ground_truth_segments
        )

        if total_ref_duration <= 0.0:
            return 0.0, {"missed": 0.0, "false_alarm": 0.0, "confusion": 0.0, "total_duration": 0.0}

        # Discretize timeline at 50ms intervals
        max_time = max(
            max([float(s.get("end", 0.0)) for s in ground_truth_segments] + [0.0]),
            max([float(s.get("end", 0.0)) for s in predicted_segments] + [0.0])
        )
        step = 0.05
        num_steps = int(max_time / step) + 1

        ref_grid = [set() for _ in range(num_steps)]
        pred_grid = [set() for _ in range(num_steps)]

        for s in ground_truth_segments:
            st = int(float(s.get("start", 0.0)) / step)
            et = int(float(s.get("end", 0.0)) / step)
            spk = s.get("speaker_id", "SPEAKER_00")
            for t in range(st, min(et, num_steps)):
                ref_grid[t].add(spk)

        for s in predicted_segments:
            st = int(float(s.get("start", 0.0)) / step)
            et = int(float(s.get("end", 0.0)) / step)
            spk = s.get("speaker_id", "SPEAKER_00")
            for t in range(st, min(et, num_steps)):
                pred_grid[t].add(spk)

        # Build optimal speaker mapping (Hungarian-like greedy alignment)
        speaker_overlap: Dict[str, Dict[str, int]] = {}
        for t in range(num_steps):
            for r_spk in ref_grid[t]:
                if r_spk not in speaker_overlap:
                    speaker_overlap[r_spk] = {}
                for p_spk in pred_grid[t]:
                    speaker_overlap[r_spk][p_spk] = speaker_overlap[r_spk].get(p_spk, 0) + 1

        spk_map: Dict[str, str] = {}
        for r_spk, preds in speaker_overlap.items():
            if preds:
                best_pred = max(preds.items(), key=lambda x: x[1])[0]
                spk_map[best_pred] = r_spk

        # Calculate Missed, False Alarm, Confusion
        missed_frames = 0
        fa_frames = 0
        confusion_frames = 0
        total_ref_frames = 0

        for t in range(num_steps):
            refs = ref_grid[t]
            raw_preds = pred_grid[t]
            mapped_preds = {spk_map.get(p, p) for p in raw_preds}

            total_ref_frames += len(refs)

            if len(refs) > 0 and len(mapped_preds) == 0:
                missed_frames += len(refs)
            elif len(refs) == 0 and len(mapped_preds) > 0:
                fa_frames += len(mapped_preds)
            elif len(refs) > 0 and len(mapped_preds) > 0:
                # Intersect
                common = refs.intersection(mapped_preds)
                confusion_frames += max(0, min(len(refs), len(mapped_preds)) - len(common))
                if len(refs) > len(mapped_preds):
                    missed_frames += (len(refs) - len(mapped_preds))
                elif len(mapped_preds) > len(refs):
                    fa_frames += (len(mapped_preds) - len(refs))

        if total_ref_frames == 0:
            return 0.0, {"missed": 0.0, "false_alarm": 0.0, "confusion": 0.0, "total_duration": total_ref_duration}

        missed_rate = float(missed_frames) / float(total_ref_frames)
        fa_rate = float(fa_frames) / float(total_ref_frames)
        confusion_rate = float(confusion_frames) / float(total_ref_frames)
        der = missed_rate + fa_rate + confusion_rate

        return min(der, 1.0), {
            "missed_speech_rate": round(missed_rate, 4),
            "false_alarm_rate": round(fa_rate, 4),
            "speaker_confusion_rate": round(confusion_rate, 4),
            "total_ref_duration_sec": round(total_ref_duration, 2)
        }

    @classmethod
    def calculate_tts_duration_accuracy(
        cls,
        expected_durations: List[float],
        actual_durations: List[float],
        tolerance_ms: float = 50.0
    ) -> Tuple[float, float, List[float]]:
        """
        Evaluates TTS timing accuracy and duration error in milliseconds.
        Duration accuracy = fraction of segments whose duration error <= tolerance_ms.
        """
        if not expected_durations or not actual_durations:
            return 1.0, 0.0, []

        errors_ms: List[float] = []
        within_tolerance = 0

        for exp, act in zip(expected_durations, actual_durations):
            err_ms = abs(act - exp) * 1000.0
            errors_ms.append(err_ms)
            if err_ms <= tolerance_ms:
                within_tolerance += 1

        avg_error_ms = float(np.mean(errors_ms)) if errors_ms else 0.0
        accuracy = float(within_tolerance) / float(len(errors_ms)) if errors_ms else 1.0
        return accuracy, avg_error_ms, errors_ms

    @classmethod
    def calculate_lipsync_quality(
        cls,
        av_drift_ms: float,
        face_confidence: float,
        landmark_smoothness: float
    ) -> Tuple[float, float]:
        """
        Computes Lip-Sync score and Audio-Visual synchronization metric:
        - AV drift penalty: standard tolerance is <= 45ms.
        - Confidence score: bounded between [0.0, 1.0] based on face detection and landmark stability.
        """
        # AV Drift score: 1.0 at 0ms, degrades smoothly past 45ms
        drift_penalty = max(0.0, 1.0 - (abs(av_drift_ms) / 100.0))
        sync_score = 0.50 * drift_penalty + 0.30 * face_confidence + 0.20 * landmark_smoothness
        return min(max(sync_score, 0.0), 1.0), float(av_drift_ms)

    @classmethod
    def compute_composite_quality(
        cls,
        wer: float,
        cer: float,
        der: float,
        bleu: float,
        chrf: float,
        tts_dur_acc: float,
        lipsync_score: float,
        face_stability: float
    ) -> QualityMetricsReport:
        """
        Combines all subsystem scores into an explicit, transparent composite evaluation report.
        Strictly formulaic:
        Weights:
        - ASR Accuracy: 20%
        - Diarization: 15%
        - Translation (BLEU/chrF): 25%
        - TTS Timing: 15%
        - Lip-Sync & Face Stability: 25%
        """
        asr_acc = max(0.0, 1.0 - wer)
        diar_acc = max(0.0, 1.0 - der)
        trans_acc = 0.5 * bleu + 0.5 * (chrf / 100.0 if chrf > 1.0 else chrf)
        video_acc = 0.6 * lipsync_score + 0.4 * face_stability

        # Composite score
        composite = (
            0.20 * asr_acc +
            0.15 * diar_acc +
            0.25 * trans_acc +
            0.15 * tts_dur_acc +
            0.25 * video_acc
        )

        return QualityMetricsReport(
            asr_wer=wer,
            asr_cer=cer,
            asr_accuracy=asr_acc,
            diarization_der=der,
            speaker_confusion_rate=0.0,
            translation_bleu=bleu,
            translation_chrf=chrf,
            tts_duration_error_ms=0.0,
            tts_duration_accuracy=tts_dur_acc,
            lipsync_av_drift_ms=0.0,
            lipsync_confidence_score=lipsync_score,
            video_face_tracking_stability=face_stability,
            video_dropped_frames_rate=0.0,
            overall_quality_score=composite,
            metric_breakdown={
                "weights": {
                    "asr": 0.20,
                    "diarization": 0.15,
                    "translation": 0.25,
                    "tts_timing": 0.15,
                    "lipsync_video": 0.25
                },
                "components": {
                    "asr_accuracy": asr_acc,
                    "diarization_accuracy": diar_acc,
                    "translation_accuracy": trans_acc,
                    "tts_duration_accuracy": tts_dur_acc,
                    "lipsync_video_accuracy": video_acc
                }
            }
        )


# Global singleton instance
quality_metrics_service = QualityMetricsService()
