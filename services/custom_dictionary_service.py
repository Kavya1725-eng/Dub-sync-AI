"""
DubSync AI - Custom Dictionary Service
Module: services/custom_dictionary_service.py

Applies user-configurable terminology and entity normalization mappings
prior to neural translation (e.g. English -> Hindi / Kannada).
Preserves the original transcript while providing transformed text for translation.
Supports CSV import/export, case sensitivity, language filtering, and category tagging.
"""

import re
import csv
import io
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone

from database.db import db
from models.dictionary import CustomDictionaryEntry
from utils.logger import logger


class CustomDictionaryValidationError(Exception):
    """Raised when dictionary term validation fails."""
    pass


class CustomDictionaryService:
    """
    Manages custom terminology and applies pre-translation text normalization.
    """

    DEFAULT_TERMS = [
        # AI & Machine Learning
        {"source_term": "machine learning", "replacement_term": "मशीन लर्निंग", "target_language": "hi", "category": "technical"},
        {"source_term": "machine learning", "replacement_term": "ಮಷಿನ್ ಲರ್ನಿಂಗ್", "target_language": "kn", "category": "technical"},
        {"source_term": "deep learning", "replacement_term": "डीप लर्निंग", "target_language": "hi", "category": "technical"},
        {"source_term": "deep learning", "replacement_term": "ಡೀಪ್ ಲರ್ನಿಂಗ್", "target_language": "kn", "category": "technical"},
        {"source_term": "artificial intelligence", "replacement_term": "आर्टिफिशियल इंटेलिजेंस", "target_language": "hi", "category": "technical"},
        {"source_term": "artificial intelligence", "replacement_term": "ಆರ್ಟಿಫಿಶಿಯಲ್ ಇಂಟೆಲಿಜೆನ್ಸ್", "target_language": "kn", "category": "technical"},
        {"source_term": "neural network", "replacement_term": "न्यूरल नेटवर्क", "target_language": "hi", "category": "technical"},
        {"source_term": "neural network", "replacement_term": "ನ್ಯೂರಲ್ ನೆಟ್‌ವರ್ಕ್", "target_language": "kn", "category": "technical"},
        {"source_term": "GPU", "replacement_term": "जीपीयू", "target_language": "hi", "category": "engineering"},
        {"source_term": "GPU", "replacement_term": "ಜಿಪಿಯು", "target_language": "kn", "category": "engineering"},
        {"source_term": "CUDA", "replacement_term": "कूडा", "target_language": "hi", "category": "technical"},
        {"source_term": "CUDA", "replacement_term": "ಕೂಡಾ", "target_language": "kn", "category": "technical"},
        {"source_term": "tensor", "replacement_term": "टेंसर", "target_language": "hi", "category": "technical"},
        {"source_term": "tensor", "replacement_term": "ಟೆನ್ಸರ್", "target_language": "kn", "category": "technical"},
        {"source_term": "speech recognition", "replacement_term": "वाक् पहचान", "target_language": "hi", "category": "technical"},
        {"source_term": "speech recognition", "replacement_term": "ಭಾಷಣ ಗುರುತಿಸುವಿಕೆ", "target_language": "kn", "category": "technical"},
        {"source_term": "lip synchronization", "replacement_term": "लिप सिंक्रोनाइज़ेशन", "target_language": "hi", "category": "technical"},
        {"source_term": "lip synchronization", "replacement_term": "ಲಿಪ್ ಸಿಂಕ್ರೊನೈಸೇಶನ್", "target_language": "kn", "category": "technical"},
        {"source_term": "video dubbing", "replacement_term": "वीडियो डबिंग", "target_language": "hi", "category": "product"},
        {"source_term": "video dubbing", "replacement_term": "ವೀಡಿಯೊ ಡಬ್ಬಿಂಗ್", "target_language": "kn", "category": "product"},
        # Companies & Products
        {"source_term": "NVIDIA", "replacement_term": "एनवीडिया", "target_language": "hi", "category": "company"},
        {"source_term": "NVIDIA", "replacement_term": "ಎನ್ವಿಡಿಯಾ", "target_language": "kn", "category": "company"},
        {"source_term": "PyTorch", "replacement_term": "पाइटॉर्च", "target_language": "hi", "category": "technical"},
        {"source_term": "PyTorch", "replacement_term": "ಪೈಟಾರ್ಚ್", "target_language": "kn", "category": "technical"},
        {"source_term": "DubSync AI", "replacement_term": "डबसिंक एआई", "target_language": "hi", "category": "product"},
        {"source_term": "DubSync AI", "replacement_term": "ಡಬ್‌ಸಿಂಕ್ ಎಐ", "target_language": "kn", "category": "product"},
        {"source_term": "Google", "replacement_term": "गूगल", "target_language": "hi", "category": "company"},
        {"source_term": "Google", "replacement_term": "ಗೂಗಲ್", "target_language": "kn", "category": "company"},
        {"source_term": "Microsoft", "replacement_term": "माइक्रोसॉफ्ट", "target_language": "hi", "category": "company"},
        {"source_term": "Microsoft", "replacement_term": "ಮೈಕ್ರೋಸಾಫ್ಟ್", "target_language": "kn", "category": "company"},
        # Medical & Scientific
        {"source_term": "cardiology", "replacement_term": "कार्डियोलॉजी", "target_language": "hi", "category": "medical"},
        {"source_term": "cardiology", "replacement_term": "ಕಾರ್ಡಿಯಾಲಜಿ", "target_language": "kn", "category": "medical"},
        {"source_term": "stethoscope", "replacement_term": "स्टेथोस्कोप", "target_language": "hi", "category": "medical"},
        {"source_term": "stethoscope", "replacement_term": "ಸ್ಟೆತೋಸ್ಕೋಪ್", "target_language": "kn", "category": "medical"},
    ]


    def __init__(self):
        pass

    def seed_default_terms_if_empty(self, user_id: Optional[int] = None) -> int:
        """Populate standard technical & product terms if the database has no entries."""
        try:
            count = CustomDictionaryEntry.query.count()
            if count == 0:
                created = 0
                for item in self.DEFAULT_TERMS:
                    entry = CustomDictionaryEntry(
                        user_id=user_id,
                        source_term=item["source_term"],
                        replacement_term=item["replacement_term"],
                        target_language=item["target_language"],
                        category=item.get("category", "technical"),
                        case_sensitive=False,
                        enabled=True
                    )
                    db.session.add(entry)
                    created += 1
                db.session.commit()
                logger.info(f"Seeded {created} default custom dictionary terms.")
                return created
        except Exception as e:
            logger.warning(f"Could not seed default dictionary terms: {e}")
            try:
                db.session.rollback()
            except Exception:
                pass
            return 0

    def add_entry(
        self,
        source_term: str,
        replacement_term: str,
        target_language: str = "all",
        user_id: Optional[int] = None,
        case_sensitive: bool = False,
        category: str = "general",
        enabled: bool = True
    ) -> CustomDictionaryEntry:
        """
        Validate and insert a new dictionary entry.
        """
        source_clean = (source_term or "").strip()
        replacement_clean = (replacement_term or "").strip()

        if not source_clean:
            raise CustomDictionaryValidationError("Source term cannot be empty.")
        if not replacement_clean:
            raise CustomDictionaryValidationError("Replacement term cannot be empty.")

        target_lang_clean = (target_language or "all").lower().strip()
        if target_lang_clean not in {"all", "hi", "kn", "hindi", "kannada"}:
            raise CustomDictionaryValidationError(f"Unsupported target language '{target_language}'. Must be 'all', 'hi', or 'kn'.")

        # Normalize language code
        if target_lang_clean == "hindi":
            target_lang_clean = "hi"
        elif target_lang_clean == "kannada":
            target_lang_clean = "kn"

        # Duplicate check (same user, same source term, same target lang)
        existing = CustomDictionaryEntry.query.filter_by(
            user_id=user_id,
            source_term=source_clean,
            target_language=target_lang_clean
        ).first()

        if existing:
            raise CustomDictionaryValidationError(
                f"A dictionary entry for '{source_clean}' with target language '{target_lang_clean}' already exists."
            )

        entry = CustomDictionaryEntry(
            user_id=user_id,
            source_term=source_clean,
            replacement_term=replacement_clean,
            target_language=target_lang_clean,
            case_sensitive=case_sensitive,
            category=category or "general",
            enabled=enabled
        )
        db.session.add(entry)
        db.session.commit()
        logger.info(f"Custom Dictionary entry added: '{source_clean}' -> '{replacement_clean}' ({target_lang_clean})")
        return entry

    def update_entry(
        self,
        entry_id: int,
        source_term: Optional[str] = None,
        replacement_term: Optional[str] = None,
        target_language: Optional[str] = None,
        case_sensitive: Optional[bool] = None,
        category: Optional[str] = None,
        enabled: Optional[bool] = None,
        user_id: Optional[int] = None
    ) -> CustomDictionaryEntry:
        """Update an existing dictionary entry."""
        query = CustomDictionaryEntry.query.filter_by(id=entry_id)
        if user_id is not None:
            query = query.filter_by(user_id=user_id)
        
        entry = query.first()
        if not entry:
            raise CustomDictionaryValidationError(f"Dictionary entry with ID {entry_id} not found.")

        if source_term is not None:
            source_clean = source_term.strip()
            if not source_clean:
                raise CustomDictionaryValidationError("Source term cannot be empty.")
            entry.source_term = source_clean

        if replacement_term is not None:
            rep_clean = replacement_term.strip()
            if not rep_clean:
                raise CustomDictionaryValidationError("Replacement term cannot be empty.")
            entry.replacement_term = rep_clean

        if target_language is not None:
            tl = target_language.lower().strip()
            if tl in ("hindi", "hi"):
                entry.target_language = "hi"
            elif tl in ("kannada", "kn"):
                entry.target_language = "kn"
            elif tl == "all":
                entry.target_language = "all"
            else:
                raise CustomDictionaryValidationError(f"Unsupported target language '{target_language}'.")

        if case_sensitive is not None:
            entry.case_sensitive = bool(case_sensitive)
        if category is not None:
            entry.category = category.strip()
        if enabled is not None:
            entry.enabled = bool(enabled)

        entry.updated_at = datetime.now(timezone.utc)
        db.session.commit()
        return entry

    def delete_entry(self, entry_id: int, user_id: Optional[int] = None) -> bool:
        """Delete a dictionary entry."""
        query = CustomDictionaryEntry.query.filter_by(id=entry_id)
        if user_id is not None:
            query = query.filter_by(user_id=user_id)
        entry = query.first()
        if not entry:
            return False
        db.session.delete(entry)
        db.session.commit()
        return True

    def get_entries(
        self,
        user_id: Optional[int] = None,
        target_language: Optional[str] = None,
        category: Optional[str] = None,
        search: Optional[str] = None,
        enabled_only: bool = False
    ) -> List[Any]:
        """Query dictionary entries with optional filters."""
        t_lang = (target_language or "").lower().strip()
        if t_lang in ("hindi", "hi"):
            t_lang = "hi"
        elif t_lang in ("kannada", "kn"):
            t_lang = "kn"

        try:
            query = CustomDictionaryEntry.query

            if user_id is not None:
                query = query.filter((CustomDictionaryEntry.user_id == user_id) | (CustomDictionaryEntry.user_id.is_(None)))
            
            if enabled_only:
                query = query.filter_by(enabled=True)

            if t_lang:
                query = query.filter(CustomDictionaryEntry.target_language.in_([t_lang, "all"]))

            if category:
                query = query.filter_by(category=category)

            if search:
                search_term = f"%{search.strip()}%"
                query = query.filter(
                    (CustomDictionaryEntry.source_term.ilike(search_term)) |
                    (CustomDictionaryEntry.replacement_term.ilike(search_term))
                )

            return query.order_by(CustomDictionaryEntry.created_at.desc()).all()
        except Exception:
            # Fallback for standalone scripts / CLI outside Flask application context
            fallback_entries = []
            for i, item in enumerate(self.DEFAULT_TERMS):
                if t_lang and item.get("target_language") not in (t_lang, "all"):
                    continue
                if category and item.get("category") != category:
                    continue
                if search and search.lower() not in item["source_term"].lower() and search.lower() not in item["replacement_term"].lower():
                    continue
                entry_obj = type("DictEntryMock", (), {
                    "id": i + 1,
                    "user_id": None,
                    "source_term": item["source_term"],
                    "replacement_term": item["replacement_term"],
                    "target_language": item["target_language"],
                    "case_sensitive": False,
                    "enabled": True,
                    "category": item.get("category", "technical")
                })()
                fallback_entries.append(entry_obj)
            return fallback_entries


    def get_term(
        self,
        source_term: str,
        target_language: str = "hi",
        user_id: Optional[int] = None
    ) -> Optional[Dict[str, str]]:
        """
        Lookup a single term mapping by source term and target language.
        Returns dict with keys 'source_term', 'replacement_term' or None.
        """
        clean_src = (source_term or "").strip().lower()
        if not clean_src:
            return None
        
        t_lang = target_language.lower().strip()
        if t_lang in ("hindi", "hi"):
            t_lang = "hi"
        elif t_lang in ("kannada", "kn"):
            t_lang = "kn"

        try:
            entries = self.get_entries(user_id=user_id, target_language=t_lang, enabled_only=True)
            for e in entries:
                if (e.case_sensitive and e.source_term == source_term.strip()) or \
                   (not e.case_sensitive and e.source_term.lower() == clean_src):
                    return {
                        "source_term": e.source_term,
                        "replacement_term": e.replacement_term,
                        "target_language": e.target_language,
                        "category": e.category
                    }
        except Exception:
            pass

        # Fallback to DEFAULT_TERMS if DB is unavailable or not seeded
        for item in self.DEFAULT_TERMS:
            if item["source_term"].lower() == clean_src and item["target_language"] in (t_lang, "all"):
                return item

        return None

    def apply_dictionary(self, text: str, target_language: str = "hi", user_id: Optional[int] = None) -> str:
        """Helper alias that applies custom dictionary and returns normalized text."""
        norm_text, _ = self.normalize_text(text, target_language=target_language, user_id=user_id)
        return norm_text



    def normalize_text(
        self,
        text: str,
        target_language: str,
        user_id: Optional[int] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Applies custom dictionary replacements to source text for a target language.
        
        Returns:
            Tuple[str, List[Dict]]: (normalized_text, list_of_applied_replacements)
        """
        if not text:
            return text, []

        target_lang = target_language.lower().strip()
        if target_lang in ("hindi", "hi"):
            target_lang = "hi"
        elif target_lang in ("kannada", "kn"):
            target_lang = "kn"

        # Load active entries applicable to this target language
        entries = self.get_entries(user_id=user_id, target_language=target_lang, enabled_only=True)
        if not entries:
            return text, []

        # Sort entries by length of source_term descending to prioritize multi-word phrases over single words
        entries.sort(key=lambda e: len(e.source_term), reverse=True)

        normalized = text
        applied_replacements = []

        for entry in entries:
            pattern_flags = 0 if entry.case_sensitive else re.IGNORECASE
            escaped_term = re.escape(entry.source_term)

            # Check if source_term contains alphanumeric characters requiring word boundaries
            if re.match(r'^\w.*\w$', entry.source_term):
                pattern = rf'\b{escaped_term}\b'
            else:
                pattern = escaped_term

            # Find matches
            matches = list(re.finditer(pattern, normalized, flags=pattern_flags))
            if matches:
                normalized = re.sub(pattern, entry.replacement_term, normalized, flags=pattern_flags)
                applied_replacements.append({
                    "entry_id": entry.id,
                    "source_term": entry.source_term,
                    "replacement_term": entry.replacement_term,
                    "match_count": len(matches),
                    "target_language": entry.target_language
                })

        return normalized, applied_replacements

    def find_matching_entries(
        self,
        text: str,
        target_language: str,
        user_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Identifies custom dictionary entries present in the English source text without
        mutating the source string (keeping NMT input 100% pure English).
        """
        if not text:
            return []

        target_lang = target_language.lower().strip()
        if target_lang in ("hindi", "hi"):
            target_lang = "hi"
        elif target_lang in ("kannada", "kn"):
            target_lang = "kn"

        entries = self.get_entries(user_id=user_id, target_language=target_lang, enabled_only=True)
        if not entries:
            return []

        entries.sort(key=lambda e: len(e.source_term), reverse=True)
        matched: List[Dict[str, Any]] = []
        covered_spans: List[Tuple[int, int]] = []

        for entry in entries:
            pattern_flags = 0 if entry.case_sensitive else re.IGNORECASE
            escaped_term = re.escape(entry.source_term)
            if re.match(r'^\w.*\w$', entry.source_term):
                pattern = rf'\b{escaped_term}\b'
            else:
                pattern = escaped_term

            term_matches = list(re.finditer(pattern, text, flags=pattern_flags))
            non_overlapping = []
            for m in term_matches:
                s_idx, e_idx = m.span()
                if any(not (e_idx <= cs or s_idx >= ce) for cs, ce in covered_spans):
                    continue
                covered_spans.append((s_idx, e_idx))
                non_overlapping.append(m)

            if non_overlapping:
                matched.append({
                    "entry_id": entry.id,
                    "source_term": entry.source_term,
                    "replacement_term": entry.replacement_term,
                    "case_sensitive": bool(entry.case_sensitive),
                    "match_count": len(non_overlapping),
                    "target_language": entry.target_language,
                })

        return matched

    def enforce_glossary_on_translation(
        self,
        source_text: str,
        translated_text: str,
        target_language: str,
        user_id: Optional[int] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Applies custom dictionary glossary terms AFTER neural translation on clean English input.
        Replaces any untranslated source terms or canonical NMT literal variants in the target
        translation with the user/domain-approved target replacement_term, while preserving the
        original English transcript untouched.
        """
        if not translated_text or not source_text:
            return translated_text, []

        matched_entries = self.find_matching_entries(
            text=source_text,
            target_language=target_language,
            user_id=user_id
        )
        if not matched_entries:
            return translated_text, []

        updated = translated_text
        applied: List[Dict[str, Any]] = []

        # Common literal NMT renderings of protected multi-word English technical phrases
        known_literal_variants: Dict[str, List[str]] = {
            "neural network": ["तंत्रिका नेटवर्क", "तंत्रिका जाल", "ನ್ಯೂರಲ್ ಜಾಲ", "ನರಮಂಡಲ ಜಾಲ"],
            "deep learning": ["गहन शिक्षण", "गहरी सीख", "ಆಳವಾದ ಕಲಿಕೆ", "ಗಹನ ಕಲಿಕೆ"],
            "machine learning": ["मशीनी शिक्षा", "ಯಂತ್ರ ಕಲಿಕೆ"],
            "artificial intelligence": ["कृत्रिम होशियारी", "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ"],
            "speech recognition": ["भाषण पहचान", "ಮಾತು ಗುರುತಿಸುವಿಕೆ"],
            "lip synchronization": ["होंठ सिंक्रोनाइज़ेशन", "ತುಟಿ ಸಿಂಕ್ರೊನೈಸೇಶನ್"],
        }

        for item in matched_entries:
            src_term = item["source_term"]
            rep_term = item["replacement_term"]
            flags = 0 if item["case_sensitive"] else re.IGNORECASE

            if rep_term in updated:
                applied.append(item)
                continue

            escaped_src = re.escape(src_term)
            src_pat = rf'\b{escaped_src}\b' if re.match(r'^\w.*\w$', src_term) else escaped_src
            if re.search(src_pat, updated, flags=flags):
                updated = re.sub(src_pat, rep_term, updated, flags=flags)
                applied.append(item)
                continue

            # Replace literal MT paraphrase when source term was present and glossary requires exact term
            variants = known_literal_variants.get(src_term.lower(), [])
            variant_replaced = False
            for var in variants:
                if var in updated:
                    updated = updated.replace(var, rep_term)
                    variant_replaced = True
            if variant_replaced:
                applied.append(item)

        return updated, applied

    def import_from_csv(self, csv_content: str, user_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Imports dictionary entries from a CSV string.
        Expected columns: source_term, replacement_term, target_language, category, case_sensitive
        """
        reader = csv.DictReader(io.StringIO(csv_content.strip()))
        imported_count = 0
        skipped_count = 0
        errors = []

        for row_idx, row in enumerate(reader, start=1):
            try:
                # Normalize keys by lowercasing and stripping
                row_norm = {k.strip().lower(): v.strip() for k, v in row.items() if k}
                src = row_norm.get("source_term") or row_norm.get("source") or row_norm.get("term")
                rep = row_norm.get("replacement_term") or row_norm.get("replacement") or row_norm.get("target")
                lang = row_norm.get("target_language") or row_norm.get("language") or row_norm.get("lang") or "all"
                cat = row_norm.get("category") or "general"
                case_sens = str(row_norm.get("case_sensitive", "false")).lower() in ("true", "1", "yes")

                if not src or not rep:
                    skipped_count += 1
                    continue

                self.add_entry(
                    source_term=src,
                    replacement_term=rep,
                    target_language=lang,
                    user_id=user_id,
                    case_sensitive=case_sens,
                    category=cat,
                    enabled=True
                )
                imported_count += 1
            except CustomDictionaryValidationError as ve:
                skipped_count += 1
                errors.append(f"Row {row_idx}: {str(ve)}")
            except Exception as e:
                skipped_count += 1
                errors.append(f"Row {row_idx}: {str(e)}")

        return {
            "imported_count": imported_count,
            "skipped_count": skipped_count,
            "errors": errors
        }

    def export_to_csv(self, user_id: Optional[int] = None, target_language: Optional[str] = None) -> str:
        """
        Exports dictionary entries to a CSV formatted string.
        """
        entries = self.get_entries(user_id=user_id, target_language=target_language, enabled_only=False)
        output = io.StringIO()
        fieldnames = ["source_term", "replacement_term", "target_language", "category", "case_sensitive", "enabled"]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for entry in entries:
            writer.writerow({
                "source_term": entry.source_term,
                "replacement_term": entry.replacement_term,
                "target_language": entry.target_language,
                "category": entry.category,
                "case_sensitive": entry.case_sensitive,
                "enabled": entry.enabled
            })

        return output.getvalue()


# Global singleton instance
custom_dictionary_service = CustomDictionaryService()
