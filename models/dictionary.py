"""
DubSync AI - Custom Dictionary Data Model
Module: models/dictionary.py

Represents user-defined terminology and entity normalization mappings
applied prior to neural translation (e.g. English -> Hindi / Kannada).
"""

from datetime import datetime, timezone
from database.db import db


class CustomDictionaryEntry(db.Model):
    """
    User-configurable dictionary entry for terminology consistency.
    Applied before translation to protect technical terms, names, and custom mappings.
    """
    __tablename__ = "custom_dictionary_entries"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)

    source_term = db.Column(db.String(255), nullable=False, index=True)
    replacement_term = db.Column(db.String(255), nullable=False)
    target_language = db.Column(db.String(10), default="all", nullable=False, index=True)  # 'all', 'hi', 'kn'
    
    case_sensitive = db.Column(db.Boolean, default=False, nullable=False)
    enabled = db.Column(db.Boolean, default=True, nullable=False, index=True)

    category = db.Column(db.String(50), default="general", nullable=False)  # 'technical', 'company', 'person', 'product', 'medical', 'general'

    created_at = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = db.Column(
        db.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    def to_dict(self) -> dict:
        """Serialize custom dictionary entry for API responses."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "source_term": self.source_term,
            "replacement_term": self.replacement_term,
            "target_language": self.target_language,
            "case_sensitive": self.case_sensitive,
            "enabled": self.enabled,
            "category": self.category,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }

    def __repr__(self) -> str:
        return f"<CustomDictionaryEntry id={self.id} '{self.source_term}' -> '{self.replacement_term}' ({self.target_language})>"
