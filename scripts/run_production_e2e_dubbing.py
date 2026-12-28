"""
DubSync AI - Production E2E Automated Dubbing Validation Runner
Module: scripts/run_production_e2e_dubbing.py

Executes the full, general-purpose End-to-End DubSync AI dubbing pipeline
on real test videos with actual pretrained ML models on GPU/CUDA.
"""

import os
import sys
import time
import json
import uuid
import shutil
from pathlib import Path
from datetime import datetime, timezone

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.dubbing_pipeline import DubbingPipelineService
from services.device_manager import device_manager
from services.model_license_registry import model_license_registry
from utils.logger import logger


def run_e2e_validation(video_file_path: str, target_lang: str = "hi", quality_profile: str = "fast"):
    print("=" * 80)
    print("DUBSYNC AI — PRODUCTION E2E AUTOMATED DUBBING VALIDATION")
    print(f"Target Video: {video_file_path}")
    print(f"Target Language: {target_lang}")
    print(f"Quality Profile: {quality_profile}")
    print(f"CUDA Available: {device_manager.is_cuda_available()} ({device_manager.get_device_name()})")
    print("=" * 80)

    if not os.path.exists(video_file_path):
        print(f"ERROR: Video file not found: {video_file_path}")
        return None

    app = create_app()
    with app.app_context():
        # Generate unique job
        job_id = f"job-prod-{uuid.uuid4().hex[:8]}"
        orig_name = os.path.basename(video_file_path)
        job = DubbingJob(
            id=job_id,
            user_id=1,  # Admin/Test user
            video_path=video_file_path,
            original_filename=orig_name,
            stored_filename=orig_name,
            source_accent="universal",
            target_language=target_lang,
            quality_profile=quality_profile,
            status="queued",
            progress=0,
            current_step="Queued for E2E processing"
        )
        db.session.add(job)
        db.session.commit()

        print(f"Created Dubbing Job in DB: {job_id}")

        pipeline = DubbingPipelineService(app=app)
        t0 = time.time()
        success = pipeline.run(job_id=job_id)
        total_time = time.time() - t0

        print("\n" + "=" * 80)
        print(f"E2E PIPELINE EXECUTION FINISHED: Success={success} in {total_time:.2f}s")
        print("=" * 80)

        # Reload job from DB
        job = db.session.get(DubbingJob, job_id)
        meta = job.get_processing_metadata() if job else {}

        out_video = job.output_video_path if job else ""
        out_segments = job.get_segments() if job else []
        stage_durations = meta.get("stage_durations", {})

        print(f"Final Status: {job.status if job else 'UNKNOWN'}")
        print(f"Sync Label: {job.sync_label if job else 'UNKNOWN'}")
        print(f"Output Video: {out_video} (Exists: {os.path.exists(out_video) if out_video else False})")
        print(f"Segment Count: {len(out_segments)}")

        # Print stage timings breakdown
        print("\nStage Durations (seconds):")
        for stage, dur in stage_durations.items():
            print(f"  - {stage:25s}: {dur:6.2f}s")

        return {
            "job_id": job_id,
            "success": success,
            "total_time_seconds": round(total_time, 2),
            "video_path": video_file_path,
            "target_language": target_lang,
            "status": job.status if job else "failed",
            "sync_label": job.sync_label if job else "",
            "sync_type": job.sync_type if job else "",
            "output_video_path": out_video,
            "segments": out_segments,
            "stage_durations": stage_durations,
            "processing_metadata": meta
        }


if __name__ == "__main__":
    test_video = r"C:\Users\User\OneDrive\Desktop\projects\DubSync AI\test_videos\two_person_test.mp4"
    res = run_e2e_validation(test_video, target_lang="hi", quality_profile="fast")
