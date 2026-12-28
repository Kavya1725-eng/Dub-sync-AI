"""
DubSync AI - On-Demand Model Download Utility
Module: scripts/download_models.py

Explicitly downloads neural model weights on-demand into models/.
Never invoked automatically during regular web app startup.
"""

import os
import sys
import argparse
from pathlib import Path
import urllib.request

MODELS_CONFIG = {
    "wav2lip": {
        "dest": "models/checkpoints/wav2lip.pth",
        "url": "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip.pth",
        "description": "Wav2Lip Standard Checkpoint"
    },
    "wav2lip_sd": {
        "dest": "models/checkpoints/Wav2Lip-SD-GAN.pt",
        "url": "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth",
        "description": "Wav2Lip Neural GAN Checkpoint"
    }
}


def download_file(url: str, dest_path: Path, description: str):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1024 * 1024:
        print(f"[OK] {description} already exists at: {dest_path}")
        return

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    print(f"[DOWNLOADING] {description} from {url} -> {dest_path}...")
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        if not tmp_path.exists() or tmp_path.stat().st_size <= 1024 * 1024:
            raise RuntimeError("Downloaded checkpoint is unexpectedly small or empty.")
        tmp_path.replace(dest_path)
        print(f"[SUCCESS] Downloaded {description} ({dest_path.stat().st_size / (1024*1024):.1f} MB)")
    except Exception as e:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"[ERROR] Failed to download {description}: {e}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="DubSync AI Model Downloader")
    parser.add_argument("--model", choices=["wav2lip", "wav2lip_sd", "all"], default="all", help="Model to download")
    args = parser.parse_args()

    targets = list(MODELS_CONFIG.keys()) if args.model == "all" else [args.model]
    for key in targets:
        cfg = MODELS_CONFIG[key]
        download_file(cfg["url"], Path(cfg["dest"]), cfg["description"])


if __name__ == "__main__":
    main()
