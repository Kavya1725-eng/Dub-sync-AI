"""
scripts/run_sample_evaluation.py
================================
Runs the sample video through the full 10-stage DubSync AI Speaker-Aware Dubbing Pipeline.
Generates structured diagnostic artifacts:
- temp/jobs/<job_id>/asr/transcription.json
- temp/jobs/<job_id>/diarization/diarization.json
- temp/jobs/<job_id>/speaker_profiles/speaker_profiles.json
- temp/jobs/<job_id>/translation/translated_segments.json
- temp/jobs/<job_id>/alignment/dub_segments.json
- temp/jobs/<job_id>/lipsync/lip_sync_report.json
- temp/jobs/<job_id>/final/gpu_report.json
- outputs/<job_id>/output.mp4
"""

import os
import sys
import json
import time
import shutil
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TestingConfig
from app import create_app
from database.db import db
from models.job import DubbingJob
from services.dubbing_pipeline import DubbingPipelineService
from services.device_manager import DeviceManager


def run_evaluation(sample_video_path: str = "temp/asr_demo/lecture_sample.mp4", target_lang: str = "hi"):
    app = create_app(TestingConfig)
    with app.app_context():
        db.create_all()

        if not os.path.exists(sample_video_path):
            print(f"Error: Sample video '{sample_video_path}' not found.")
            return

        print("=" * 70)
        print("DUBSYNC AI - SPEAKER-AWARE PIPELINE EVALUATION RUN")
        print("=" * 70)
        
        # Log hardware device status
        DeviceManager.log_device_info()
        telemetry = DeviceManager.get_telemetry_snapshot()
        print(f"Active Compute Device: {telemetry.get('device')} ({telemetry.get('device_name')})")
        print(f"VRAM Available: {telemetry.get('memory', {}).get('vram_total_mb', 0)}MB")
        print(f"Precision: {telemetry.get('precision')}")
        print("-" * 70)

        # Create evaluation job in DB
        job = DubbingJob(
            original_filename=Path(sample_video_path).name,
            stored_filename=f"eval_{Path(sample_video_path).name}",
            video_path=sample_video_path,
            source_language="en",
            source_accent="indian",
            target_language=target_lang,
            quality_profile="fast",
            status="pending"
        )
        db.session.add(job)
        db.session.commit()
        job_id = job.id
        print(f"Created Evaluation Job ID: {job_id}")

        # Initialize Pipeline Service
        pipeline = DubbingPipelineService(app=app)
        start_time = time.time()
        
        print(f"Starting pipeline execution for Job {job_id}...")
        success = pipeline.run(job_id)
        elapsed = time.time() - start_time
        
        # Fetch updated job
        job = db.session.get(DubbingJob, job_id)
        print("-" * 70)
        print(f"Pipeline Result: {'SUCCESS' if success else 'FAILED'}")
        print(f"Final Job Status: {job.status}")
        print(f"Execution Duration: {elapsed:.2f} seconds")
        print(f"Output Video Path: {job.output_video_path}")
        print(f"Sync Type: {job.sync_type} ({job.sync_label})")
        print("-" * 70)

        # Inspect generated structured artifacts
        job_dir = Path("temp/jobs") / job_id
        artifacts = {
            "transcription": job_dir / "asr" / "transcription.json",
            "diarization": job_dir / "diarization" / "diarization.json",
            "speaker_profiles": job_dir / "speaker_profiles" / "speaker_profiles.json",
            "translation": job_dir / "translation" / "translated_segments.json",
            "alignment": job_dir / "alignment" / "dub_segments.json",
            "lipsync_report": job_dir / "lipsync" / "lip_sync_report.json",
            "gpu_report": job_dir / "final" / "gpu_report.json"
        }

        print("Generated Structured Diagnostic Artifacts:")
        for name, p in artifacts.items():
            exists = p.exists()
            size = p.stat().st_size if exists else 0
            print(f" - {name:18}: [{'EXISTS' if exists else 'MISSING'}] ({size} bytes) -> {p}")
            if exists and p.suffix == ".json":
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if name == "speaker_profiles":
                        print(f"    Speakers profiled: {list(data.keys())}")
                        for spk, prof in data.items():
                            print(f"      * {spk}: Gender={prof.get('gender')}, Conf={prof.get('gender_confidence')}, F0={prof.get('metrics', {}).get('median_f0_hz')}Hz")
                    elif name == "lipsync_report":
                        print(f"    Lip-Sync Status: {data.get('overall_status')}, Avg Sync Error: {data.get('average_sync_error_ms')}ms")
                except Exception as e:
                    print(f"    (Could not preview JSON: {e})")

        print("=" * 70)
        return job_id


if __name__ == "__main__":
    run_evaluation()
