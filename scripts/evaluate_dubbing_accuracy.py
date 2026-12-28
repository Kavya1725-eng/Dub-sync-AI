"""
DubSync AI - Accuracy Evaluation CLI Tool
Module: scripts/evaluate_dubbing_accuracy.py

Provides CLI-driven accuracy evaluation of any dubbing job, audio file, or manifest.
"""

import sys
import json
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.quality_metrics_service import quality_metrics_service
from services.evaluation_service import comprehensive_evaluation_service


def main():
    parser = argparse.ArgumentParser(description="DubSync AI Accuracy Evaluation CLI")
    parser.add_argument("--manifest", type=str, default="evaluation_dataset/manifest.json", help="Path to manifest JSON")
    parser.add_argument("--report-name", type=str, default="cli_accuracy_evaluation", help="Base name for output reports")
    args = parser.parse_args()

    manifest_p = Path(args.manifest)
    if not manifest_p.exists():
        print(f"Error: manifest not found at {manifest_p}")
        sys.exit(1)

    print(f"Running comprehensive evaluation on manifest: {manifest_p}")
    report = comprehensive_evaluation_service.run_heldout_benchmark(manifest_p, output_prefix=args.report_name)
    print("\n================ EVALUATION SUMMARY ================")
    print(f"Overall Quality Score: {report.get('overall', {}).get('score_percent')}")
    print(f"ASR Accuracy: {report.get('asr', {}).get('accuracy_percent')} (WER: {report.get('asr', {}).get('wer')})")
    print(f"Diarization Accuracy: {report.get('diarization', {}).get('accuracy_percent')} (DER: {report.get('diarization', {}).get('der')})")
    print(f"Translation Quality: {report.get('translation', {}).get('quality_percent')} (BLEU: {report.get('translation', {}).get('bleu')})")
    print(f"TTS Duration Accuracy: {report.get('tts_timing', {}).get('accuracy_percent')}")
    print(f"Lip-Sync Score: {report.get('lipsync', {}).get('quality_percent')}")
    print("====================================================")


if __name__ == "__main__":
    main()
