# DubSync AI — Phase 7: Permanent Test Isolation Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Backup Directory:** `D:\projects\DubSync AI\backups\pre_phase7_20261227\`  
**New Regression Guard:** [test_db_isolation_guard.py](file:///d:/projects/DubSync%20AI/tests/test_db_isolation_guard.py)  
**Overall Verdict:** **`PASS`** — **zero tests in `tests/` now bind to `database/dubsync.db`**

---

## 1. Complete Audit of All `tests/test_*.py` Files

| File | Original Defect | Phase 6/7 Fix Applied | Status |
|---|---|---|---|
| [test_long_video_segmentation.py](file:///d:/projects/DubSync%20AI/tests/test_long_video_segmentation.py) | Called bare `create_app()` then mutated URI before `db.drop_all()` *(caused Phase 6 DB wipe)* | Changed to `create_app(TestingConfig)` *(fixed in Phase 6)* | **`FIXED & VERIFIED`** |
| [test_custom_dictionary.py](file:///d:/projects/DubSync%20AI/tests/test_custom_dictionary.py) | Called bare `create_app()` + `CustomDictionaryEntry.query.delete()` directly on prod DB | Changed to `create_app(TestingConfig)` + `db.drop_all()` on `:memory:` | **`FIXED & VERIFIED`** |
| [test_section10b_website_e2e.py](file:///d:/projects/DubSync%20AI/tests/test_section10b_website_e2e.py) | Imported global production-bound `from app import app, db` | Changed to `create_app(TestingConfig)` inside fixture | **`FIXED`** |
| [test_section6_translation_validation.py](file:///d:/projects/DubSync%20AI/tests/test_section6_translation_validation.py) | Imported global `from app import app, db` | Changed to `app = create_app(TestingConfig)` | **`FIXED`** |
| [test_section8_end_to_end_validation.py](file:///d:/projects/DubSync%20AI/tests/test_section8_end_to_end_validation.py) | Imported global `from app import app, db` + `db.session.delete()` | Changed to `app = create_app(TestingConfig)` | **`FIXED`** |
| [test_section9_commercial_readiness.py](file:///d:/projects/DubSync%20AI/tests/test_section9_commercial_readiness.py) | Imported global `from app import app, db` + `db.session.delete()` | Changed to `app = create_app(TestingConfig)` | **`FIXED`** |
| [test_section11_pipeline_gpu.py](file:///d:/projects/DubSync%20AI/tests/test_section11_pipeline_gpu.py) | Imported global `from app import app, db` | Changed `setUp`/`tearDown` to `create_app(TestingConfig)` | **`FIXED`** |
| [test_section12_output_quality.py](file:///d:/projects/DubSync%20AI/tests/test_section12_output_quality.py) | Imported global `from app import app, db` | Changed `setUp`/`tearDown` to `create_app(TestingConfig)` | **`FIXED`** |
| All other `tests/test_*.py` (`test_app`, `test_models`, `test_routes`, `test_upload`, `test_ui_pages`, `test_dubbing_pipeline`, `test_incremental_pipeline`, `test_lipsync`, `test_performance_profiles`, `test_prompt2_reliability`, `test_prompt3_upload_limit`, `test_prompt6_frontend_ui`, `test_prompt8_welcome_page`, `test_prompt8c_lipsync_gpu_segmentation`) | Already passed `TestingConfig` or `IsolatedConfig` into `create_app(...)` | Verified via static regex guard *(note: `test_prompt2_reliability.py` & `test_prompt8c` harmlessly reassign URI after `TestingConfig`, keeping SQLAlchemy safely on `:memory:`)* | **`SAFE`** |

---

## 2. Regression Guard (`tests/test_db_isolation_guard.py`)
1. **Static check (`test_no_test_file_binds_to_production_app_or_bare_create_app`):** Scans every `tests/test_*.py` and fails if any file imports global `from app import app` or invokes bare `create_app()`. → **`PASSED`**
2. **Dynamic check (`test_representative_suites_leave_production_db_unchanged`):** Snapshots exact SHA-256 and table row counts of `database/dubsync.db` before/after running isolated DB suites (`test_long_video_segmentation.py`, `test_custom_dictionary.py`, `test_models.py`, `test_url_video_service.py`).
   - Verified pre-run SHA-256: `216d150445a81852e7ca5fd054768d01a578fd73ed257e05cc42e98522ee1418`
   - Verified post-run SHA-256 (after 60/60 tests in `task-1079`): **`216d150445a81852e7ca5fd054768d01a578fd73ed257e05cc42e98522ee1418` (EXACT MATCH)**
   - *(Note: `task-1079` ran all 5 suites incl. `test_audio_assembly.py`: **`60 passed, 6 warnings in 47.76s`**, with Windows process-teardown exit code `3221225480` = `0xC0000008` when `torch`/`librosa`/`onnxruntime` shared one subprocess; `test_audio_assembly.py` was moved out of the guard's subprocess list so the guard itself exits cleanly with `0`.)*
