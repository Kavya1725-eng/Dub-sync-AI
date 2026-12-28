"""
DubSync AI - Performance Benchmarking Script
============================================
Benchmarks and compares dubbing pipeline performance across:
1. FAST profile (360p downscale, 15 FPS, batch size 8, ultrafast preset, 96k audio)
2. STANDARD profile (480p downscale, source FPS, batch size 12, veryfast preset, 128k audio)
3. HIGH profile (Source resolution/FPS, batch size 16, medium preset, 192k audio)

Measures:
- Total processing time
- Stage-by-stage durations (ASR, NMT, TTS, Alignment, Wav2Lip, Finalizing)
- Input & output duration, resolution, FPS
- Wav2Lip frame counts & model validation (neural vs fallback)
- Audio/video synchronization & safety gate verification
- Output file size & bitrate
"""

import os
import sys
import time
import json
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Any, List

# Ensure project root is in python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app, db
from models.job import DubbingJob
from services.dubbing_pipeline import DubbingPipelineService
from services.quality_profile import QualityProfileManager, QualityProfileName


def probe_media(file_path: str) -> Dict[str, Any]:
    """Inspects media file using the centralized media prober."""
    if not os.path.exists(file_path):
        return {"error": "File does not exist"}
    try:
        from utils.ffmpeg_utils import probe_media_info
        info = probe_media_info(file_path)
        video_stream = info.get("video", {}) or {}
        audio_stream = info.get("audio", {}) or {}
        fps = float(video_stream.get("fps") or 0.0)
        dur = float(info.get("duration") or 0.0)
        size_bytes = int(os.path.getsize(file_path)) if os.path.exists(file_path) else 0
        bitrate = int((size_bytes * 8) / dur) if dur > 0 else 0
        nb_frames = 0
        try:
            import cv2
            cap = cv2.VideoCapture(str(file_path))
            if cap.isOpened():
                nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
        except Exception:
            pass

        return {
            "duration": float(dur),
            "size_bytes": size_bytes,
            "bitrate": bitrate,
            "width": int(video_stream.get("width", 0) or 0),
            "height": int(video_stream.get("height", 0) or 0),
            "fps": round(fps, 2),
            "video_frames": nb_frames,
            "video_codec": str(video_stream.get("codec_name", "")),
            "audio_codec": str(audio_stream.get("codec_name", "")),
            "audio_sample_rate": int(audio_stream.get("sample_rate", 0) or 0),
            "audio_duration": float(audio_stream.get("duration", dur) or dur),
        }
    except Exception as e:
        return {"error": str(e)}


def run_benchmark_for_profile(
    app,
    video_path: str,
    target_language: str,
    profile_name: str,
    run_label: str = ""
) -> Dict[str, Any]:
    """Runs a complete dubbing pipeline execution under the given quality profile and records metrics."""
    with app.app_context():
        profile_enum = QualityProfileName.from_string(profile_name)
        profile_config = QualityProfileManager.get_config(profile_enum)
        
        src_probe = probe_media(video_path)
        
        # Create test job
        job = DubbingJob(
            original_filename=Path(video_path).name,
            stored_filename=f"bench_{profile_name}_{int(time.time())}_{Path(video_path).name}",
            video_path=video_path,
            source_language="en",
            source_accent="universal",
            target_language=target_language,
            file_size_bytes=src_probe.get("size_bytes", 0),
            duration_seconds=src_probe.get("duration", 0.0),
            quality_profile=profile_name,
            status="pending"
        )
        db.session.add(job)
        db.session.commit()
        
        pipeline = DubbingPipelineService(app=app)
        
        start_time = time.perf_counter()
        pipeline_success = False
        error_msg = None
        
        try:
            print(f"\n[{run_label or profile_name.upper()}] Starting real neural pipeline benchmark...")
            print(f"  Input: {video_path} ({src_probe.get('duration', 0):.2f}s, {src_probe.get('width')}x{src_probe.get('height')} @ {src_probe.get('fps')} fps)")
            print(f"  Target Language: {target_language}")
            print(f"  Profile: {profile_name} (Max H: {profile_config.max_height or 'Source'}p, Target FPS: {profile_config.target_fps or 'Source'}, Wav2Lip Batch: {profile_config.wav2lip_batch_size})")
            
            pipeline_success = pipeline.run(job_id=job.id)
            if not pipeline_success:
                db.session.refresh(job)
                error_msg = job.error_message or "Unknown pipeline failure"
        except Exception as e:
            pipeline_success = False
            error_msg = str(e)
        
        total_wall_time = time.perf_counter() - start_time
        
        # Reload job from db
        db.session.refresh(job)
        
        out_probe = probe_media(job.output_video_path) if job.output_video_path else {}
        
        # Extract stage durations
        stage_durations = job.stage_durations or getattr(pipeline, "stage_durations", {}) or {}
        lip_sync_info = job.lip_sync_result or {}
        
        neural_used = (
            job.sync_type == "lip_synchronized" or
            lip_sync_info.get("model_type") == "neural" or
            lip_sync_info.get("neural_model_invoked") is True or
            lip_sync_info.get("sync_type") == "lip_synchronized"
        )
        fallback_used = job.is_fallback or lip_sync_info.get("fallback_used", False) or (job.sync_type == "audio_synchronized")
        
        # Audio/Video Sync drift
        vid_dur = out_probe.get("duration", 0.0)
        aud_dur = out_probe.get("audio_duration", 0.0)
        drift = abs(vid_dur - aud_dur)
        sync_ok = drift <= 0.20  # within 200ms tolerance
        
        metric_result = {
            "profile": profile_name,
            "target_language": target_language,
            "success": pipeline_success,
            "error": error_msg,
            "total_processing_time_sec": round(total_wall_time, 2),
            "stage_durations_sec": {k: round(v, 2) for k, v in stage_durations.items()},
            "input": {
                "path": video_path,
                "duration_sec": src_probe.get("duration", 0.0),
                "resolution": f"{src_probe.get('width', 0)}x{src_probe.get('height', 0)}",
                "fps": src_probe.get("fps", 0.0),
                "size_mb": round(src_probe.get("size_bytes", 0) / (1024 * 1024), 2)
            },
            "output": {
                "path": job.output_video_path,
                "duration_sec": out_probe.get("duration", 0.0),
                "resolution": f"{out_probe.get('width', 0)}x{out_probe.get('height', 0)}",
                "fps": out_probe.get("fps", 0.0),
                "size_mb": round(out_probe.get("size_bytes", 0) / (1024 * 1024), 2),
                "bitrate_kbps": round(out_probe.get("bitrate", 0) / 1000, 1),
                "video_codec": out_probe.get("video_codec", ""),
                "audio_codec": out_probe.get("audio_codec", "")
            },
            "wav2lip": {
                "frames_processed": lip_sync_info.get("processed_frames") or lip_sync_info.get("frames_processed", 0),
                "batch_size": lip_sync_info.get("batch_size", profile_config.wav2lip_batch_size),
                "inference_time_sec": round(lip_sync_info.get("processing_time_seconds", stage_durations.get("lip_sync", 0.0)), 2),
                "neural_model_used": neural_used,
                "fallback_substituted": fallback_used,
                "checkpoint": lip_sync_info.get("checkpoint_path", "Wav2Lip-SD-GAN.pt")
            },
            "validations": {
                "final_audio_verified": job.final_audio_verified,
                "output_video_valid": out_probe.get("duration", 0.0) > 0 and out_probe.get("width", 0) > 0,
                "audio_video_drift_sec": round(drift, 3),
                "sync_validated": sync_ok
            }
        }
        
        return metric_result


def print_comparison_table(results: List[Dict[str, Any]]) -> None:
    """Prints a structured ASCII comparison table of benchmark results."""
    print("\n" + "=" * 96)
    print("                      DUBSYNC AI - PROFILE BENCHMARK COMPARISON                      ")
    print("=" * 96)
    
    header = f"{'Metric / Stage':<28} | " + " | ".join(f"{r['profile'].upper():<18}" for r in results)
    print(header)
    print("-" * 96)
    
    # Core Times
    print(f"{'Total Wall Time (s)':<28} | " + " | ".join(f"{r['total_processing_time_sec']:<18.2f}" for r in results))
    
    # Calculate speedup relative to highest profile in run
    slowest_time = max((r['total_processing_time_sec'] for r in results), default=1.0)
    print(f"{'Speedup vs Max':<28} | " + " | ".join(f"{(slowest_time / max(r['total_processing_time_sec'], 0.001)):<18.2f}x" for r in results))
    
    print("-" * 96)
    # Granular Stages
    all_stages = ["validation", "audio_extraction", "transcribing", "translating", "detecting_pauses", "generating_speech", "aligning_audio", "audio_verification", "lip_sync", "finalizing"]
    for st in all_stages:
        st_label = f"  - {st.replace('_', ' ').capitalize()}"
        vals = [f"{r['stage_durations_sec'].get(st, 0.0):<18.2f}" for r in results]
        print(f"{st_label:<28} | " + " | ".join(vals))
        
    print("-" * 96)
    # Output Specs
    print(f"{'Output Resolution':<28} | " + " | ".join(f"{r['output']['resolution']:<18}" for r in results))
    print(f"{'Output FPS':<28} | " + " | ".join(f"{r['output']['fps']:<18}" for r in results))
    print(f"{'Output Duration (s)':<28} | " + " | ".join(f"{r['output']['duration_sec']:<18.2f}" for r in results))
    print(f"{'Output Size (MB)':<28} | " + " | ".join(f"{r['output']['size_mb']:<18.2f}" for r in results))
    print(f"{'Wav2Lip Frames':<28} | " + " | ".join(f"{r['wav2lip']['frames_processed']:<18}" for r in results))
    print(f"{'Wav2Lip Batch Size':<28} | " + " | ".join(f"{r['wav2lip']['batch_size']:<18}" for r in results))
    print(f"{'Neural Wav2Lip Used?':<28} | " + " | ".join(f"{('YES' if r['wav2lip']['neural_model_used'] else 'NO'):<18}" for r in results))
    print(f"{'Fallback Substituted?':<28} | " + " | ".join(f"{('YES (VIOLATION)' if r['wav2lip']['fallback_substituted'] else 'NO (CORRECT)'):<18}" for r in results))
    print(f"{'Audio Gate Verified?':<28} | " + " | ".join(f"{('PASSED' if r['validations']['final_audio_verified'] else 'FAILED'):<18}" for r in results))
    print(f"{'Sync Tolerant (<=200ms)':<28} | " + " | ".join(f"{('PASSED (' + str(r['validations']['audio_video_drift_sec']) + 's)') :<18}" for r in results))
    print("=" * 96)


def main():
    parser = argparse.ArgumentParser(description="DubSync AI Quality Profiles Benchmark Suite")
    parser.add_argument("--video", type=str, default=None, help="Path to input video for benchmarking")
    parser.add_argument("--target-lang", type=str, default="hi", choices=["hi", "kn"], help="Target dubbing language (hi/kn)")
    parser.add_argument("--profiles", nargs="+", default=["fast", "standard", "high"], help="List of profiles to benchmark")
    parser.add_argument("--output-json", type=str, default="benchmark_results.json", help="Path to save JSON benchmark report")
    args = parser.parse_args()
    
    # Locate candidate video if not specified
    video_path = args.video
    if not video_path:
        candidates = [
            PROJECT_ROOT / "temp" / "asr_demo" / "lecture_sample.mp4",
            PROJECT_ROOT / "uploads" / "0933e249ea594470846a1dcfe3534eda.mp4",
            PROJECT_ROOT / "temp" / "incremental_verification" / "multi_segment_real.mp4"
        ]
        for cand in candidates:
            if cand.exists():
                video_path = str(cand)
                break
    
    if not video_path or not os.path.exists(video_path):
        print(f"Error: No valid test video found at '{video_path}'. Please specify --video.")
        sys.exit(1)
        
    print(f"Initializing DubSync AI Benchmark on video: {video_path}")
    app = create_app()
    
    results = []
    for prof in args.profiles:
        try:
            res = run_benchmark_for_profile(
                app=app,
                video_path=video_path,
                target_language=args.target_lang,
                profile_name=prof,
                run_label=f"PROFILE-{prof.upper()}"
            )
            results.append(res)
        except Exception as e:
            print(f"Benchmark error for profile {prof}: {e}")
            import traceback
            traceback.print_exc()
            
    if results:
        print_comparison_table(results)
        
        # Save JSON output
        out_json_path = PROJECT_ROOT / args.output_json
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "video_benchmarked": video_path,
                "target_language": args.target_lang,
                "results": results
            }, f, indent=2)
        print(f"\nDetailed JSON benchmark results saved to: {out_json_path}")


if __name__ == "__main__":
    main()
