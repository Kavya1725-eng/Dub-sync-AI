from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import text

# Monolithic SQLAlchemy instance
db = SQLAlchemy()


def check_db_health() -> dict:
    """Safely verify database connectivity without exposing credentials or URLs."""
    try:
        dialect = db.engine.dialect.name
        with db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"ok": True, "dialect": dialect}
    except Exception as exc:
        return {"ok": False, "dialect": getattr(db.engine.dialect, "name", "unknown"), "error": type(exc).__name__}


def init_db(app):
    """
    Initialize SQLAlchemy with the Flask application context.
    Creates tables if they do not exist (unless SKIP_DB_INIT_DDL=true for
    externally migrated PostgreSQL) and safely adds missing SQLite columns.
    """
    db.init_app(app)
    with app.app_context():
        # Import models so SQLAlchemy metadata registers them
        from models import User, DubbingJob, JobStepLog, CustomDictionaryEntry  # noqa: F401
        if not app.config.get("SKIP_DB_INIT_DDL", False):
            db.create_all()

        # Migrate missing columns for SQLite only (never send PRAGMA to PostgreSQL)
        if db.engine.dialect.name == "sqlite":
            try:
                with db.engine.connect() as conn:
                    res = conn.exec_driver_sql("PRAGMA table_info(dubbing_jobs)").fetchall()
                    if res:
                        existing_cols = {row[1] for row in res}
                        missing_cols = {
                            "quality_profile": "VARCHAR(20) DEFAULT 'fast'",
                            "sync_type": "VARCHAR(50)",
                            "sync_label": "VARCHAR(100)",
                            "is_fallback": "BOOLEAN DEFAULT 0",
                            "fallback_reason": "TEXT",
                            "final_audio_verified": "BOOLEAN DEFAULT 0",
                            "processing_metadata_json": "TEXT",
                            "completed_segments": "INTEGER DEFAULT 0",
                            "current_segment": "INTEGER DEFAULT 1",
                            "segment_duration": "FLOAT DEFAULT 600.0",
                            "output_manifest_path": "VARCHAR(500)",
                            "voice_consent_status": "VARCHAR(50) DEFAULT 'authorized'"
                        }
                        for col_name, col_type in missing_cols.items():
                            if col_name not in existing_cols:
                                conn.exec_driver_sql(f"ALTER TABLE dubbing_jobs ADD COLUMN {col_name} {col_type}")
                        conn.commit()
            except Exception:
                pass

