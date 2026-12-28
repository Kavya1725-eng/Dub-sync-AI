import uuid
import json
from datetime import datetime, timezone
from database.db import db


class DubbingJob(db.Model):
    """Represents a video dubbing and lip-syncing job."""
    __tablename__ = "dubbing_jobs"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)

    # Input Metadata
    input_type = db.Column(db.String(20), default="file")  # 'file' or 'url'
    source_url = db.Column(db.String(500), nullable=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False)
    video_path = db.Column(db.String(500), nullable=False)
    file_size_bytes = db.Column(db.BigInteger, default=0)
    duration_seconds = db.Column(db.Float, default=0.0)

    # Segmentation for videos > 10 min (600s)
    is_segmented = db.Column(db.Boolean, default=False)
    segment_count = db.Column(db.Integer, default=1)
    completed_segments = db.Column(db.Integer, default=0)
    current_segment = db.Column(db.Integer, default=1)
    segment_duration = db.Column(db.Float, default=600.0)
    output_manifest_path = db.Column(db.String(500), nullable=True)
    segments_json = db.Column(db.Text, nullable=True)  # JSON list of segmented video outputs

    # Safety & Consent
    voice_consent_status = db.Column(db.String(50), default="authorized", nullable=True)

    # Configuration Parameters
    source_language = db.Column(db.String(10), default="en", nullable=False)
    source_accent = db.Column(db.String(50), default="indian", nullable=False)  # 'american', 'british', 'indian'
    target_language = db.Column(db.String(10), nullable=False)  # 'hi', 'kn'
    quality_profile = db.Column(db.String(20), default="fast", nullable=False)  # 'fast', 'standard', 'high'

    # User delivery options
    save_to_history = db.Column(db.Boolean, default=True)
    email_recipient = db.Column(db.String(150), nullable=True)

    # Pipeline Execution State
    status = db.Column(db.String(50), default="pending", index=True)
    # Statuses: 'pending', 'downloading_url', 'checking_length', 'extracting_audio', 'transcribing',
    #           'aligning_pauses', 'translating', 'synthesizing_speech', 'timing_adjustment',
    #           'merging_lipsync', 'completed', 'failed'
    progress = db.Column(db.Integer, default=0)
    current_step = db.Column(db.String(100), default="Initialized")
    error_message = db.Column(db.Text, nullable=True)

    # Intermediate and Final Artifact Paths
    extracted_audio_path = db.Column(db.String(500), nullable=True)
    transcription_json_path = db.Column(db.String(500), nullable=True)
    translated_text = db.Column(db.Text, nullable=True)
    synthesized_audio_path = db.Column(db.String(500), nullable=True)
    aligned_audio_path = db.Column(db.String(500), nullable=True)
    output_video_path = db.Column(db.String(500), nullable=True)

    # Quality, Lip-Sync & Fallback Metadata
    bleu_score = db.Column(db.Float, nullable=True)
    lse_score = db.Column(db.Float, nullable=True)  # Lip Sync Error confidence score
    sync_type = db.Column(db.String(50), nullable=True)  # 'lip_synchronized' or 'audio_synchronized'
    sync_label = db.Column(db.String(100), nullable=True)  # 'lip-synchronized output' or 'audio-synchronized output'
    is_fallback = db.Column(db.Boolean, default=False)
    fallback_reason = db.Column(db.Text, nullable=True)
    final_audio_verified = db.Column(db.Boolean, default=False)
    processing_metadata_json = db.Column(db.Text, nullable=True)

    # Timestamps
    created_at = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    updated_at = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
    completed_at = db.Column(db.DateTime(timezone=True), nullable=True)

    # Step Logs Relationship
    logs = db.relationship("JobStepLog", backref="job", lazy="dynamic", cascade="all, delete-orphan", order_by="JobStepLog.timestamp.asc()")

    def update_progress(self, status: str, progress: int, current_step: str, error_message: str = None) -> None:
        """Update job progress state."""
        self.status = status
        self.progress = progress
        self.current_step = current_step
        self.updated_at = datetime.now(timezone.utc)
        if error_message:
            self.error_message = error_message
        if status in ("completed", "COMPLETED"):
            self.completed_at = datetime.now(timezone.utc)
        db.session.commit()

    def get_processing_metadata(self) -> dict:
        """Parse processing metadata JSON dictionary."""
        if self.processing_metadata_json:
            try:
                return json.loads(self.processing_metadata_json)
            except Exception:
                return {}
        return {}

    def set_processing_metadata(self, metadata: dict) -> None:
        """Serialize processing metadata dictionary."""
        self.processing_metadata_json = json.dumps(metadata)
        db.session.commit()

    def get_segments(self) -> list:
        """Parse segments JSON if video was split into >10 min chunks."""
        if self.segments_json:
            try:
                return json.loads(self.segments_json)
            except Exception:
                return []
        return []

    def set_segments(self, segments: list) -> None:
        """Serialize segments list."""
        self.segments_json = json.dumps(segments)
        self.segment_count = len(segments)
        self.is_segmented = len(segments) > 1

    @property
    def stage_durations(self) -> dict:
        """Convenience property for stage durations dictionary."""
        return self.get_processing_metadata().get("stage_durations", {})

    @stage_durations.setter
    def stage_durations(self, val: dict) -> None:
        meta = self.get_processing_metadata()
        meta["stage_durations"] = val
        self.set_processing_metadata(meta)

    @property
    def lip_sync_result(self) -> dict:
        """Convenience property for lip sync diagnostics."""
        meta = self.get_processing_metadata()
        return meta.get("lipsync_result") or meta.get("lip_sync", {})

    def to_dict(self) -> dict:
        """Serialize job details to dict for API responses."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "input_type": self.input_type,
            "source_url": self.source_url,
            "original_filename": self.original_filename,
            "source_language": self.source_language,
            "source_accent": self.source_accent,
            "target_language": self.target_language,
            "quality_profile": self.quality_profile,
            "status": self.status,
            "progress": self.progress,
            "current_step": self.current_step,
            "duration_seconds": self.duration_seconds,
            "is_segmented": self.is_segmented,
            "segment_count": self.segment_count,
            "completed_segments": self.completed_segments,
            "current_segment": self.current_segment,
            "segment_duration": self.segment_duration,
            "output_manifest_path": self.output_manifest_path,
            "voice_consent_status": self.voice_consent_status,
            "segments": self.get_segments(),
            "output_video_url": f"/download/{self.id}" if self.output_video_path and self.status in ("completed", "COMPLETED") else None,
            "bleu_score": self.bleu_score,
            "lse_score": self.lse_score,
            "sync_type": self.sync_type,
            "sync_label": self.sync_label,
            "is_fallback": self.is_fallback,
            "fallback_reason": self.fallback_reason,
            "final_audio_verified": self.final_audio_verified,
            "stage_durations": self.stage_durations,
            "processing_metadata": self.get_processing_metadata(),
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }

    def __repr__(self) -> str:
        return f"<DubbingJob {self.id} [{self.status} {self.progress}%] {self.target_language}>"


class JobStepLog(db.Model):
    """Detailed timestamped step logs for pipeline traceability."""
    __tablename__ = "job_step_logs"

    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(36), db.ForeignKey("dubbing_jobs.id"), nullable=False, index=True)
    step_name = db.Column(db.String(100), nullable=False)
    status = db.Column(db.String(50), default="in_progress")  # 'started', 'completed', 'failed'
    message = db.Column(db.Text, nullable=True)
    timestamp = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "step_name": self.step_name,
            "status": self.status,
            "message": self.message,
            "timestamp": self.timestamp.isoformat()
        }

    def __repr__(self) -> str:
        return f"<JobStepLog {self.job_id} - {self.step_name}: {self.status}>"
