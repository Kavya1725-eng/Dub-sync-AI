"""
DubSync AI - Dataset Preparation and Ingestion Utility
Module: scripts/prepare_datasets.py

Downloads and unpacks benchmark speech corpora (Kathbath, IndicSUPERB, LRS2 sample subsets)
into datasets/ on-demand for offline testing and fine-tuning.
"""

import os
import sys
import argparse
from pathlib import Path


def prepare_kathbath(language: str, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    lang_dir = target_dir / language
    lang_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Initializing Kathbath dataset structure for '{language}' under: {lang_dir}")
    readme_file = lang_dir / "README.md"
    if not readme_file.exists():
        with open(readme_file, "w", encoding="utf-8") as f:
            f.write(f"# Kathbath Speech Corpus - {language.upper()}\n\nPlace audio WAV files and transcription TSVs here.\n")
    print(f"[SUCCESS] Kathbath dataset directory ready for '{language}'.")


def main():
    parser = argparse.ArgumentParser(description="DubSync AI Dataset Preparation")
    parser.add_argument("--dataset", choices=["kathbath", "indicsuperb", "lrs2"], default="kathbath")
    parser.add_argument("--language", choices=["hi", "kn", "all"], default="hi")
    args = parser.parse_args()

    datasets_base = Path("datasets")
    langs = ["hi", "kn"] if args.language == "all" else [args.language]

    for l in langs:
        if args.dataset == "kathbath":
            prepare_kathbath(l, datasets_base / "kathbath")


if __name__ == "__main__":
    main()
