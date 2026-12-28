"""
DubSync AI - Accuracy Evaluation & Metrics Unit Test Suite
Module: tests/test_accuracy_evaluation.py
"""

import unittest
import numpy as np
from pathlib import Path

from services.quality_metrics_service import quality_metrics_service, QualityMetricsReport
from services.asr_evaluation_service import ASREvaluationService
from services.diarization_evaluation_service import DiarizationEvaluationService
from services.translation_evaluation_service import TranslationEvaluationService
from services.evaluation_service import ComprehensiveEvaluationService


class TestQualityMetricsCalculations(unittest.TestCase):
    """Verifies mathematical correctness of evaluation metric formulas."""

    def test_wer_exact_match(self):
        ref = "the quick brown fox jumps over the lazy dog"
        hyp = "the quick brown fox jumps over the lazy dog"
        wer, stats = quality_metrics_service.calculate_wer(ref, hyp)
        self.assertEqual(wer, 0.0)
        self.assertEqual(stats["edit_distance"], 0)
        self.assertEqual(stats["substitutions"], 0)
        self.assertEqual(stats["deletions"], 0)
        self.assertEqual(stats["insertions"], 0)

    def test_wer_with_errors(self):
        ref = "the quick brown fox"
        hyp = "the fast brown dog"  # 2 substitutions: quick->fast, fox->dog
        wer, stats = quality_metrics_service.calculate_wer(ref, hyp)
        self.assertAlmostEqual(wer, 0.5, places=2)
        self.assertEqual(stats["substitutions"], 2)

    def test_cer_exact_and_partial(self):
        ref = "hello"
        hyp = "hello"
        cer = quality_metrics_service.calculate_cer(ref, hyp)
        self.assertEqual(cer, 0.0)

        hyp2 = "jello"  # 1 char change in 5
        cer2 = quality_metrics_service.calculate_cer(ref, hyp2)
        self.assertAlmostEqual(cer2, 0.2, places=2)

    def test_bleu_score(self):
        ref = "artificial intelligence is transforming video dubbing"
        hyp = "artificial intelligence is transforming video dubbing"
        bleu = quality_metrics_service.calculate_bleu(ref, hyp)
        self.assertGreaterEqual(bleu, 0.99)

        # Completely disjoint
        hyp_disjoint = "completely unrelated text here"
        bleu_low = quality_metrics_service.calculate_bleu(ref, hyp_disjoint)
        self.assertLess(bleu_low, 0.1)

    def test_chrf_score_indic(self):
        ref = "डबसिंक एआई में आपका स्वागत है"
        hyp = "डबसिंक एआई में आपका स्वागत है"
        chrf = quality_metrics_service.calculate_chrf(ref, hyp)
        self.assertGreaterEqual(chrf, 0.95)

    def test_der_calculation(self):
        ref_segs = [
            {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
            {"start": 2.5, "end": 5.0, "speaker_id": "SPEAKER_01"}
        ]
        # Perfect prediction
        pred_segs = [
            {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
            {"start": 2.5, "end": 5.0, "speaker_id": "SPEAKER_01"}
        ]
        der, stats = quality_metrics_service.calculate_der(ref_segs, pred_segs)
        self.assertEqual(der, 0.0)
        self.assertEqual(stats["missed_speech_rate"], 0.0)

    def test_tts_duration_accuracy(self):
        expected = [2.0, 3.0, 1.5]
        actual = [2.02, 2.98, 1.51]  # All within 50ms tolerance
        acc, avg_err, _ = quality_metrics_service.calculate_tts_duration_accuracy(expected, actual, tolerance_ms=50.0)
        self.assertEqual(acc, 1.0)
        self.assertLess(avg_err, 30.0)

    def test_lipsync_quality_computation(self):
        sync_score, drift = quality_metrics_service.calculate_lipsync_quality(
            av_drift_ms=10.0,
            face_confidence=0.95,
            landmark_smoothness=0.90
        )
        self.assertGreater(sync_score, 0.90)
        self.assertEqual(drift, 10.0)

    def test_composite_quality_formula_transparency(self):
        report = quality_metrics_service.compute_composite_quality(
            wer=0.05,
            cer=0.02,
            der=0.04,
            bleu=0.85,
            chrf=0.90,
            tts_dur_acc=0.98,
            lipsync_score=0.92,
            face_stability=0.96
        )
        self.assertIsInstance(report, QualityMetricsReport)
        self.assertGreater(report.overall_quality_score, 0.85)
        self.assertLessEqual(report.overall_quality_score, 1.0)
        self.assertIn("weights", report.metric_breakdown)
        self.assertEqual(sum(report.metric_breakdown["weights"].values()), 1.0)


class TestMockEvaluationServices(unittest.TestCase):
    """Tests evaluation services with mocked engines."""

    def test_asr_evaluation_service_sample(self):
        class MockASR:
            def transcribe(self, path):
                return {
                    "text": "artificial intelligence is transforming video dubbing",
                    "language": "en",
                    "duration": 3.0,
                    "segments": [{"start": 0.0, "end": 3.0, "text": "artificial intelligence is transforming video dubbing"}]
                }

        asr_eval = ASREvaluationService(asr_engine=MockASR())
        res = asr_eval.evaluate_sample(
            audio_path="evaluation_dataset/english/sample_01_single_male_standard.wav",
            reference_transcript="Artificial intelligence is transforming real time video dubbing across the world.",
            expected_language="en"
        )
        self.assertIn("wer", res)
        self.assertIn("accuracy", res)
        self.assertTrue(res["language_match"])
        self.assertGreater(res["accuracy"], 0.5)

    def test_diarization_evaluation_service_sample(self):
        class MockDiarizer:
            def diarize(self, path, num_speakers=None):
                return {
                    "segments": [
                        {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00"},
                        {"start": 3.0, "end": 6.5, "speaker_id": "SPEAKER_01"}
                    ],
                    "duration": 6.5
                }

        diar_eval = DiarizationEvaluationService(diarizer=MockDiarizer())
        res = diar_eval.evaluate_sample(
            audio_path="evaluation_dataset/english/sample_03_dual_speaker_dialogue.wav",
            expected_segments=[
                {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00"},
                {"start": 3.0, "end": 6.5, "speaker_id": "SPEAKER_01"}
            ]
        )
        self.assertEqual(res["der"], 0.0)
        self.assertEqual(res["diarization_accuracy"], 1.0)
        self.assertTrue(res["speaker_count_match"])

    def test_translation_evaluation_service_sentence(self):
        class MockTranslator:
            def translate(self, text, target_language="hi", source_language="en"):
                return "नमस्ते, आज आप कैसे हैं?"

        trans_eval = TranslationEvaluationService(translator=MockTranslator())
        res = trans_eval.evaluate_sentence(
            source_text="Hello, how are you today?",
            reference_translation="नमस्ते, आज आप कैसे हैं?",
            target_language="hi"
        )
        self.assertGreaterEqual(res["bleu"], 0.99)
        self.assertEqual(res["target_language"], "hi")

    def test_html_report_generation(self):
        eval_service = ComprehensiveEvaluationService()
        dummy_data = {
            "overall": {"score_percent": "94.5%"},
            "asr": {"accuracy_percent": "96.2%", "wer": 0.038, "cer": 0.015},
            "diarization": {"accuracy_percent": "97.0%", "der": 0.030, "speaker_confusion_rate": 0.01},
            "translation": {"quality_percent": "92.0%", "bleu": 0.92, "chrf": 0.94},
            "tts_timing": {"accuracy_percent": "96.5%", "duration_error_ms": 28.5},
            "lipsync": {"quality_percent": "94.2%", "av_drift_ms": 14.2, "syncnet_confidence_score": 0.942},
            "video_stability": {"stability_percent": "98.5%", "face_tracking_stability": 0.985, "dropped_frames_rate": 0.0}
        }
        test_html_path = Path("temp/test_quality_report.html")
        test_html_path.parent.mkdir(parents=True, exist_ok=True)
        out = eval_service.generate_html_report(dummy_data, test_html_path)
        self.assertTrue(out.exists())
        self.assertGreater(out.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
