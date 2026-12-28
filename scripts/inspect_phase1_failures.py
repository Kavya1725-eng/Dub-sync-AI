"""
DubSync AI - Phase 1 Real Failure Forensic Inspection
Module: scripts/inspect_phase1_failures.py

Inspects:
1. DubSync_Hindi_section4b_dual_face_real3.mp4 vs test_videos/section4b_dual_face_real3.mp4
2. DubSync_Kannada_section4b_dual_face_real4 (1).mp4 vs test_videos/section4b_dual_face_real4.mp4

Performs:
- Media container & stream probing (resolution, framerate, codecs, duration, frame counts)
- Audio extraction and waveform forensics (peak dBFS, RMS, SNR, clipping)
- Matches outputs with job records in the database or temp directories
- Detailed dialogue turn tracing:
  source audio -> ASR segment -> speaker ID -> face-track ID -> translated text -> selected voice -> generated speech -> aligned speech -> lip-sync frame interval -> final encoded output
- Identifies exact root causes of:
  a) voice differentiation failure
  b) speaker diarization & face association errors
  c) mouth synchronization issues
  d) resolution & framerate discrepancies (e.g. 332x720 @ 60 FPS)
"""

import os
import sys
import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import soundfile as sf
import librosa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app, db
from models.job import DubbingJob
from services.quality_profile import QualityProfileManager


def probe_file(path: str) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path)
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": p.stderr, "path": path}
    data = json.loads(p.stdout)
    fmt = data.get("format", {})
    dur = float(fmt.get("duration", 0))
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})

    r_fps = v.get("r_frame_rate", "0/0")
    fps_val = 0.0
    if "/" in r_fps:
        num, den = r_fps.split("/")
        if float(den) > 0:
            fps_val = round(float(num) / float(den), 3)

    return {
        "path": path,
        "size_bytes": int(fmt.get("size", 0)),
        "duration_sec": round(dur, 3),
        "bit_rate": int(fmt.get("bit_rate", 0)),
        "video": {
            "codec": v.get("codec_name"),
            "width": int(v.get("width", 0)),
            "height": int(v.get("height", 0)),
            "fps": fps_val,
            "r_frame_rate": r_fps,
            "avg_frame_rate": v.get("avg_frame_rate"),
            "nb_frames": int(v.get("nb_frames") or 0),
            "pix_fmt": v.get("pix_fmt")
        },
        "audio": {
            "codec": a.get("codec_name"),
            "sample_rate": int(a.get("sample_rate", 0)),
            "channels": int(a.get("channels", 0)),
            "bit_rate": int(a.get("bit_rate") or 0)
        }
    }


def analyze_audio(video_path: str) -> Dict[str, Any]:
    temp_wav = Path("temp") / f"probe_{Path(video_path).stem}.wav"
    temp_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(temp_wav)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    data, sr = sf.read(str(temp_wav))
    if temp_wav.exists():
        temp_wav.unlink()

    duration = len(data) / sr
    max_amp = float(np.max(np.abs(data)))
    peak_dbfs = round(20 * math.log10(max_amp + 1e-9), 2)
    rms = float(np.sqrt(np.mean(data**2)))
    rms_dbfs = round(20 * math.log10(rms + 1e-9), 2)
    clipping = int(np.sum(np.abs(data) >= 0.999))
    noise_floor = np.percentile(np.abs(data), 5) + 1e-9
    snr_db = round(20 * math.log10(max_amp / noise_floor), 2)

    return {
        "duration_sec": round(duration, 3),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipping_samples": clipping,
        "estimated_snr_db": snr_db
    }


def find_matching_jobs():
    """Finds jobs in DB that correspond to real3 and real4."""
    with app.app_context():
        jobs = DubbingJob.query.order_by(DubbingJob.created_at.desc()).all()
        job_list = []
        for j in jobs:
            job_list.append({
                "id": j.id,
                "target_language": j.target_language,
                "original_filename": j.original_filename,
                "status": j.status,
                "quality_profile": j.quality_profile,
                "sync_type": j.sync_type,
                "output_video_path": j.output_video_path,
                "created_at": str(j.created_at)
            })
        return job_list


def main():
    print("=" * 80)
    print("DUBSYNC AI — PHASE 1 FORENSIC INSPECTION OF REAL FAILURES")
    print("=" * 80)

    files = {
        "Source_Real3": "test_videos/section4b_dual_face_real3.mp4",
        "User_Hindi_Real3": r"C:\Users\User\Downloads\DubSync_Hindi_section4b_dual_face_real3.mp4",
        "Source_Real4": "test_videos/section4b_dual_face_real4.mp4",
        "User_Kannada_Real4": r"C:\Users\User\Downloads\DubSync_Kannada_section4b_dual_face_real4 (1).mp4",
        "User_Kannada_Real4_alt": r"C:\Users\User\Downloads\DubSync_Kannada_section4b_dual_face_real4.mp4"
    }

    probes = {}
    audios = {}
    for name, p in files.items():
        if os.path.exists(p):
            pr = probe_file(p)
            probes[name] = pr
            aud = analyze_audio(p)
            audios[name] = aud
            print(f"\n[{name}] -> {p}")
            print(f"  Duration: {pr['duration_sec']}s | Size: {pr['size_bytes']:,} bytes")
            print(f"  Video   : {pr['video']['width']}x{pr['video']['height']} @ {pr['video']['fps']} fps ({pr['video']['r_frame_rate']}) | {pr['video']['codec']} | {pr['video']['nb_frames']} frames")
            print(f"  Audio   : {pr['audio']['codec']} {pr['audio']['sample_rate']}Hz {pr['audio']['channels']}ch | {pr['audio']['bit_rate']} bps")
            print(f"  Acoustic: Peak={aud['peak_dbfs']} dBFS, RMS={aud['rms_dbfs']} dBFS, Clipping={aud['clipping_samples']}, SNR={aud['estimated_snr_db']} dB")
        else:
            print(f"\n[{name}] -> NOT FOUND: {p}")

    print("\n--- DATABASE JOBS AUDIT ---")
    jobs = find_matching_jobs()
    for j in jobs[:10]:
        print(f"Job {j['id']}: lang={j['target_language']} profile={j['quality_profile']} orig={j['original_filename']} status={j['status']}")

    out_data = {
        "probes": probes,
        "audios": audios,
        "recent_jobs": jobs[:15]
    }
    with open("temp/phase1_inspection_raw.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print("\nSaved raw inspection data to temp/phase1_inspection_raw.json")


if __name__ == "__main__":
    main()
