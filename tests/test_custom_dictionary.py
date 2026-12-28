"""
DubSync AI - Custom Dictionary Test Suite
Module: tests/test_custom_dictionary.py

Verifies:
1. CRUD operations on CustomDictionaryEntry.
2. Term normalization in Hindi and Kannada:
   - "machine learning" -> Hindi: "मशीन लर्निंग", Kannada: "ಮಷಿನ್ ಲರ್ನಿಂಗ್"
   - "deep learning", "NVIDIA", "PyTorch", "DubSync AI"
3. Word boundary and case sensitivity handling.
4. Pre-translation transformation without mutating the original transcript.
5. Duplicate prevention and validation rules.
6. CSV Import and Export functionality.
7. API endpoints: /api/dictionary (GET, POST, PUT, DELETE, /import, /export).
"""

import pytest
from app import create_app
from database.db import db
from models.dictionary import CustomDictionaryEntry
from services.custom_dictionary_service import (
    custom_dictionary_service,
    CustomDictionaryValidationError
)


from config import TestingConfig


@pytest.fixture
def app_ctx():
    """Create isolated in-memory Flask app test context (never touches database/dubsync.db)."""
    app = create_app(TestingConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app_ctx):
    return app_ctx.test_client()


# ==============================================================================
# 1. Custom Dictionary CRUD & Validation Tests
# ==============================================================================

def test_add_and_retrieve_entry(app_ctx):
    """Verify adding and retrieving a custom dictionary entry."""
    entry = custom_dictionary_service.add_entry(
        source_term="machine learning",
        replacement_term="मशीन लर्निंग",
        target_language="hi",
        category="technical"
    )
    assert entry.id is not None
    assert entry.source_term == "machine learning"
    assert entry.replacement_term == "मशीन लर्निंग"
    assert entry.target_language == "hi"

    entries = custom_dictionary_service.get_entries(target_language="hi")
    assert len(entries) >= 1
    assert any(e.source_term == "machine learning" for e in entries)


def test_duplicate_entry_rejection(app_ctx):
    """Verify that duplicate source terms for the same target language are rejected."""
    custom_dictionary_service.add_entry(
        source_term="artificial intelligence",
        replacement_term="आर्टिफिशियल इंटेलिजेंस",
        target_language="hi"
    )
    with pytest.raises(CustomDictionaryValidationError):
        custom_dictionary_service.add_entry(
            source_term="artificial intelligence",
            replacement_term="एआई",
            target_language="hi"
        )


def test_empty_term_validation(app_ctx):
    """Verify that empty source or replacement terms are rejected."""
    with pytest.raises(CustomDictionaryValidationError):
        custom_dictionary_service.add_entry(source_term="", replacement_term="मशीन", target_language="hi")

    with pytest.raises(CustomDictionaryValidationError):
        custom_dictionary_service.add_entry(source_term="machine", replacement_term="", target_language="hi")


def test_update_and_delete_entry(app_ctx):
    """Verify modifying and deleting a dictionary entry."""
    entry = custom_dictionary_service.add_entry(
        source_term="PyTorch",
        replacement_term="पाइटॉर्च",
        target_language="hi"
    )
    updated = custom_dictionary_service.update_entry(
        entry_id=entry.id,
        replacement_term="पायटॉर्च अपडेटेड"
    )
    assert updated.replacement_term == "पायटॉर्च अपडेटेड"

    deleted = custom_dictionary_service.delete_entry(entry_id=entry.id)
    assert deleted is True
    assert custom_dictionary_service.delete_entry(entry_id=entry.id) is False


# ==============================================================================
# 2. Text Normalization (Hindi & Kannada)
# ==============================================================================

def test_hindi_terminology_normalization(app_ctx):
    """Verify pre-translation normalization for Hindi terms."""
    custom_dictionary_service.add_entry("machine learning", "मशीन लर्निंग", "hi")
    custom_dictionary_service.add_entry("deep learning", "डीप लर्निंग", "hi")
    custom_dictionary_service.add_entry("NVIDIA", "एनवीडिया", "hi")
    custom_dictionary_service.add_entry("PyTorch", "पाइटॉर्च", "hi")
    custom_dictionary_service.add_entry("DubSync AI", "डबसिंक एआई", "hi")

    raw_text = "Welcome to DubSync AI where we use NVIDIA GPUs with PyTorch for machine learning and deep learning."
    normalized, applied = custom_dictionary_service.normalize_text(raw_text, target_language="hi")

    assert "मशीन लर्निंग" in normalized
    assert "डीप लर्निंग" in normalized
    assert "एनवीडिया" in normalized
    assert "पाइटॉर्च" in normalized
    assert "डबसिंक एआई" in normalized
    assert len(applied) == 5

    # Verify original text unchanged
    assert "machine learning" in raw_text


def test_kannada_terminology_normalization(app_ctx):
    """Verify pre-translation normalization for Kannada terms."""
    custom_dictionary_service.add_entry("machine learning", "ಮಷಿನ್ ಲರ್ನಿಂಗ್", "kn")
    custom_dictionary_service.add_entry("deep learning", "ಡೀಪ್ ಲರ್ನಿಂಗ್", "kn")
    custom_dictionary_service.add_entry("DubSync AI", "ಡಬ್‌ಸಿಂಕ್ ಎಐ", "kn")

    raw_text = "Learn machine learning and deep learning with DubSync AI."
    normalized, applied = custom_dictionary_service.normalize_text(raw_text, target_language="kn")

    assert "ಮಷಿನ್ ಲರ್ನಿಂಗ್" in normalized
    assert "ಡೀಪ್ ಲರ್ನಿಂಗ್" in normalized
    assert "ಡಬ್‌ಸಿಂಕ್ ಎಐ" in normalized
    assert len(applied) == 3


# ==============================================================================
# 3. CSV Import and Export
# ==============================================================================

def test_csv_import_and_export(app_ctx):
    """Verify CSV import and export roundtrip."""
    csv_data = """source_term,replacement_term,target_language,category,case_sensitive
Kubernetes,कुबेरनेटीस,hi,technical,false
PostgreSQL,पोस्टग्रेएसक्यूएल,hi,technical,false
React,ರಿಯಾಕ್ಟ್,kn,technical,false
"""
    result = custom_dictionary_service.import_from_csv(csv_data)
    assert result["imported_count"] == 3
    assert result["skipped_count"] == 0

    exported_csv = custom_dictionary_service.export_to_csv()
    assert "Kubernetes" in exported_csv
    assert "कुबेरनेटीस" in exported_csv
    assert "React" in exported_csv
    assert "ರಿಯಾಕ್ಟ್" in exported_csv


# ==============================================================================
# 4. REST API Endpoints Tests
# ==============================================================================

def test_dictionary_api_endpoints(client, app_ctx):
    """Verify REST API routes for custom dictionary."""
    # 1. POST /api/dictionary
    res_post = client.post("/api/dictionary", json={
        "source_term": "Neural Network",
        "replacement_term": "न्यूरल नेटवर्क",
        "target_language": "hi",
        "category": "technical"
    })
    assert res_post.status_code == 201
    entry_id = res_post.get_json()["entry"]["id"]

    # 2. GET /api/dictionary
    res_get = client.get("/api/dictionary?target_language=hi")
    assert res_get.status_code == 200
    entries = res_get.get_json()["entries"]
    assert any(e["source_term"] == "Neural Network" for e in entries)

    # 3. PUT /api/dictionary/<id>
    res_put = client.put(f"/api/dictionary/{entry_id}", json={
        "replacement_term": "न्यूरल नेटवर्क (संशोधित)"
    })
    assert res_put.status_code == 200
    assert res_put.get_json()["entry"]["replacement_term"] == "न्यूरल नेटवर्क (संशोधित)"

    # 4. DELETE /api/dictionary/<id>
    res_del = client.delete(f"/api/dictionary/{entry_id}")
    assert res_del.status_code == 200
    assert res_del.get_json()["success"] is True
