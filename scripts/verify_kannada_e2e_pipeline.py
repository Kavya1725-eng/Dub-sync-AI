"""
Real End-to-End Kannada Dubbing Pipeline Verification Script
Executes the DubbingPipelineService without mocks on real sample media for Kannada ('kn').
"""

import os
import sys
import json
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import DevelopmentConfig
from database.db import db
from models.job import DubbingJob
from models.user import User
from services.dubbing_pipeline import (
    DubbingPipelineService,
    PipelineStage,
    validate_final_audio_file,
    validate_final_video_file,
)

def run_kannada_verification():
    app = create_app(DevelopmentConfig)
    
    with app.app_context():
        # Ensure database tables exist
        db.create_all()
        
        # Verify sample file exists
        sample_path = os.path.abspath("temp/asr_demo/lecture_sample.mp4")
        if not os.path.exists(sample_path):
            print(f"ERROR: Sample video not found at {sample_path}")
            sys.exit(1)
            
        print("=" * 80)
        print("DUBSYNC AI - REAL END-TO-END KANNADA ('kn') PIPELINE VERIFICATION")
        print("=" * 80)
        print(f"Source Video: {sample_path}")
        print(f"File Size:    {os.path.getsize(sample_path)} bytes")
        
        # Get or create test user
        user = User.query.filter_by(username="testuser").first()
        if not user:
            user = User(username="testuser", email="test@dubsync.ai")
            user.set_password("SecurePass123!")
            db.session.add(user)
            db.session.commit()
            print(f"Created test user: {user.username} (ID: {user.id})")
            
        # Create Job for Kannada Dubbing
        job_kn = DubbingJob(
            user_id=user.id,
            original_filename="lecture_sample.mp4",
            stored_filename="real_e2e_lecture_kn.mp4",
            video_path=sample_path,
            file_size_bytes=os.path.getsize(sample_path),
            source_language="en",
            target_language="kn",
            quality_profile="standard",
            status=PipelineStage.QUEUED,
            progress=0,
            current_step="Queued for real Kannada pipeline verification"
        )
        db.session.add(job_kn)
        db.session.commit()
        print(f"Created DubbingJob: ID={job_kn.id}, TargetLang=Kannada (kn)")
        
        # Instantiate real pipeline service (default unmocked services)
        print("\nInitializing DubbingPipelineService with REAL AI/ML models...")
        t0 = time.time()
        pipeline = DubbingPipelineService(app=app)
        init_time = time.time() - t0
        print(f"DubbingPipelineService initialized in {init_time:.2f}s.")
        
        print(f"\nExecuting DubbingPipelineService.run({job_kn.id})...")
        t_start = time.time()
        success = pipeline.run(job_kn.id)
        elapsed = time.time() - t_start
        print(f"\nExecution finished in {elapsed:.2f}s. Result: success={success}")
        
        # Inspect and verify the final job record
        db.session.expire_all()
        job_result = db.session.get(DubbingJob, job_kn.id)
        
        print("\n" + "=" * 80)
        print("JOB EXECUTION RESULTS (KANNADA)")
        print("=" * 80)
        print(f"Job ID:                 {job_result.id}")
        print(f"Status:                 {job_result.status}")
        print(f"Progress:               {job_result.progress}%")
        print(f"Current Step:           {job_result.current_step}")
        print(f"Source Language:        {job_result.source_language}")
        print(f"Target Language:        {job_result.target_language}")
        print(f"Duration:               {job_result.duration_seconds}s")
        print(f"Final Audio Verified:   {job_result.final_audio_verified}")
        print(f"Final Aligned Audio:    {job_result.aligned_audio_path}")
        print(f"Output Video Path:      {job_result.output_video_path}")
        print(f"Error Message:          {job_result.error_message}")
        print(f"Completed At:           {job_result.completed_at}")
        
        meta = job_result.get_processing_metadata()
        print("\n" + "-" * 80)
        print("PERSISTED PROCESSING METADATA")
        print("-" * 80)
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        
        # Perform independent verification on the master aligned audio
        if job_result.aligned_audio_path and os.path.exists(job_result.aligned_audio_path):
            is_valid_aud, aud_meta, aud_err = validate_final_audio_file(job_result.aligned_audio_path, expected_duration=job_result.duration_seconds)
            print("\n" + "-" * 80)
            print("INDEPENDENT FINAL KANNADA AUDIO VALIDATION TEST")
            print("-" * 80)
            print(f"Valid:    {is_valid_aud}")
            print(f"Metadata: {aud_meta}")
            print(f"Error:    {aud_err}")
        
        # Perform independent verification on the generated output video
        if job_result.output_video_path and os.path.exists(job_result.output_video_path):
            is_valid_vid, vid_meta, vid_err = validate_final_video_file(job_result.output_video_path)
            print("\n" + "-" * 80)
            print("INDEPENDENT FINAL KANNADA MP4 VALIDATION TEST")
            print("-" * 80)
            print(f"Valid:    {is_valid_vid}")
            print(f"Metadata: {vid_meta}")
            print(f"Error:    {vid_err}")
            
        # Save verification report JSON for documentation
        report_data = {
            "job_id": job_result.id,
            "status": job_result.status,
            "success": success,
            "elapsed_seconds": round(elapsed, 2),
            "source_video": sample_path,
            "detected_language": meta.get("detected_source_language", "en"),
            "detected_confidence": meta.get("language_confidence", 1.0),
            "target_language": job_result.target_language,
            "duration_seconds": job_result.duration_seconds,
            "final_audio_verified": job_result.final_audio_verified,
            "final_aligned_audio_path": job_result.aligned_audio_path,
            "output_video_path": job_result.output_video_path,
            "metadata": meta
        }
        
        report_path = os.path.abspath("temp/kannada_e2e_verification_report.json")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"\nSaved verification summary to {report_path}")

if __name__ == "__main__":
    run_kannada_verification()
