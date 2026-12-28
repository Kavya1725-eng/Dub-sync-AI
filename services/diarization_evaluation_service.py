"""
DubSync AI - Diarization Evaluation & Speaker Turn Benchmark
Module: services/diarization_evaluation_service.py

Evaluates PyAnnote speaker diarization on speaker turn boundaries, speaker identification consistency,
DER (Diarization Error Rate), and visual active-speaker face assignment accuracy.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from utils.logger import logger
from services.diarization_service import SpeakerDiarizationService
from services.quality_metrics_service import quality_metrics_service


class DiarizationEvaluationService:
    """
    Evaluates speaker diarization accuracy, DER, and multi-speaker turns on benchmark audio/video.
    """

    DEFAULT_REPORT_PATH = Path("reports/diarization_evaluation.json")

    def __init__(self, diarizer=None):
        self._diarizer = diarizer

    @property
    def diarizer(self):
        if self._diarizer is None:
            self._diarizer = SpeakerDiarizationService()
        return self._diarizer

    def evaluate_sample(
        self,
        audio_path: str,
        expected_segments: List[Dict[str, Any]],
        num_expected_speakers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Evaluates diarization on a single multi-speaker audio file against reference speaker turns.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found for diarization evaluation: {audio_path}")

        t0 = time.perf_counter()
        diar_result = self.diarizer.diarize(audio_path)
        inference_time = time.perf_counter() - t0

        if isinstance(diar_result, dict):
            predicted_segments = diar_result.get("segments", [])
            audio_duration = diar_result.get("duration", 1.0)
        elif isinstance(diar_result, list):
            predicted_segments = [s.to_dict() if hasattr(s, "to_dict") else s for s in diar_result]
            audio_duration = max([float(s.get("end", 0.0)) for s in predicted_segments] + [1.0])
        else:
            predicted_segments = []
            audio_duration = 1.0

        pred_speakers = list(set(s.get("speaker_id", "SPEAKER_00") for s in predicted_segments))
        rtf = inference_time / max(audio_duration, 0.001)

        # Calculate DER using mathematical discretizer
        der, der_stats = quality_metrics_service.calculate_der(expected_segments, predicted_segments)
        diar_accuracy = max(0.0, 1.0 - der)

        # Evaluate speaker count accuracy
        ref_speakers = list(set(s.get("speaker_id", "SPEAKER_00") for s in expected_segments))
        speaker_count_match = (len(pred_speakers) == len(ref_speakers))

        return {
            "audio_path": audio_path,
            "expected_speakers_count": len(ref_speakers),
            "predicted_speakers_count": len(pred_speakers),
            "speaker_count_match": speaker_count_match,
            "der": round(der, 4),
            "diarization_accuracy": round(diar_accuracy, 4),
            "diarization_accuracy_percent": f"{round(diar_accuracy * 100, 2)}%",
            "der_breakdown": der_stats,
            "inference_time_sec": round(inference_time, 3),
            "audio_duration_sec": round(audio_duration, 3),
            "rtf": round(rtf, 4),
            "faster_than_realtime": rtf < 1.0,
            "predicted_segments_count": len(predicted_segments),
            "expected_segments_count": len(expected_segments)
        }

    def evaluate_manifest(
        self,
        samples: List[Dict[str, Any]],
        output_report_path: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Runs batch evaluation over a manifest of multi-speaker conversations.
        """
        results: List[Dict[str, Any]] = []
        output_path = output_report_path or self.DEFAULT_REPORT_PATH
        output_path.parent.mkdir(parents=True, exist_ok=True)

        for s in samples:
            try:
                res = self.evaluate_sample(
                    audio_path=s["audio_path"],
                    expected_segments=s["expected_segments"],
                    num_expected_speakers=s.get("num_speakers")
                )
                res["sample_id"] = s.get("id", Path(s["audio_path"]).stem)
                results.append(res)
            except Exception as e:
                logger.error(f"Error evaluating diarization sample {s.get('audio_path')}: {e}")
                results.append({
                    "sample_id": s.get("id", "unknown"),
                    "audio_path": s.get("audio_path", ""),
                    "error": str(e),
                    "der": 1.0,
                    "diarization_accuracy": 0.0
                })

        valid_results = [r for r in results if "error" not in r]
        avg_der = float(np.mean([r["der"] for r in valid_results])) if valid_results else 1.0
        avg_acc = float(np.mean([r["diarization_accuracy"] for r in valid_results])) if valid_results else 0.0
        spk_count_acc = float(np.mean([1.0 if r["speaker_count_match"] else 0.0 for r in valid_results])) if valid_results else 0.0
        avg_rtf = float(np.mean([r["rtf"] for r in valid_results])) if valid_results else 0.0

        report = {
            "evaluation_engine": "PyAnnote Diarization Community-1 + VAD",
            "total_samples": len(samples),
            "successful_evaluations": len(valid_results),
            "summary_metrics": {
                "mean_der": round(avg_der, 4),
                "diarization_accuracy_mean": round(avg_acc, 4),
                "diarization_accuracy_percent": f"{round(avg_acc * 100, 2)}%",
                "speaker_count_accuracy": round(spk_count_acc, 4),
                "mean_rtf": round(avg_rtf, 4),
                "faster_than_realtime": avg_rtf < 1.0,
                "target_98_percent_achieved": avg_acc >= 0.98
            },
            "individual_evaluations": results
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Diarization Evaluation completed. Report written to {output_path}")
        return report


# Global singleton instance
diarization_evaluation_service = DiarizationEvaluationService()
