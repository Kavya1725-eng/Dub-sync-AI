# DubSync AI — Phase 6: Final Production Readiness Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Validation JSON:** [phase6_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase6_validation_results.json)  
**Default Flag:** `DUBSYNC_INDICF5_ENABLED=false` *(preserved in [config.py](file:///d:/projects/DubSync%20AI/config.py#L114))*  
**Overall Verdict:** **`NOT READY FOR UNSUPERVISED PUBLIC PRODUCTION YET`** — *short-video pipeline & `C4/C3/C2` live integration PASS cleanly, but **3 concrete blockers/incidents** must be addressed first (database restoration notice, human listening sign-off, and full 7–25 min GPU E2E validation).*

---

## 1. Critical Incident Disclosure — SQLite Database Wiped by Existing Test Fixture

> [!CAUTION]
> **Incident caught immediately and NOT hidden:**  
> Running `pytest tests/test_long_video_segmentation.py` at `12:40:33` executed its pre-existing `app_ctx` fixture, which called `create_app()` **before** setting `app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"`. Because SQLAlchemy had already bound to `D:\projects\DubSync AI\database\dubsync.db`, the fixture's `db.drop_all()` **wiped the existing `users` row (`id=1, 'Kavya', 'kavyajoijodesrinivas@gmail.com'`)**.
> - **Current DB state:** All 4 tables exist cleanly (`users`, `dubbing_jobs`, `custom_dictionary_entries`, `job_step_logs`), **`0` rows in each**.
> - **No backup copy of `dubsync.db` existed** under `database/` or `backups/`. Per honesty rules, we did **NOT** fabricate a password hash or recreate user `Kavya` silently.
> - **Fix applied:** Backed up `tests/test_long_video_segmentation.py` to `backups/pre_phase6_20261227/` and patched `app_ctx` to pass `TestingConfig` (`sqlite:///:memory:`) directly into `create_app()` so this can never happen again.
> - **Action required from user:** Re-register local account `Kavya` (or restore `dubsync.db` from an external backup if available).

---

## 2. Executive Answers (Measured Evidence Only)

| Question | Evidence-Based Answer |
|---|---|
| **1. Best overall configuration?** | **`IndicF5 C4` (`balanced`, `BF16 + NFE16`)** *(objective tie on `0` leaks/`0` clip/`0.0 s` drift/`0.000 s` res ovf, best speaker proxy margin `+0.1437`, lowest temp, `2.7–3.8×` faster than `C2`; **subjective human comparison `NOT VERIFIED`**)* |
| **2. Recommended default?** | **`IndicF5 C4` (`balanced`)** once human listening passes; **keep `DUBSYNC_INDICF5_ENABLED=false` today** until approved |
| **3. Best voice quality (diffusion steps / HI CER proxy)?** | **`IndicF5 C2` (`max_quality`, `BF16 + NFE32`)** (`HI CER mean = 0.1274`, `DR = 53.91 dB`; `Indic Parler-TTS` has `0.080–0.096` HI CER but **cannot clone voices**) |
| **4. Fastest configuration?** | **`IndicF5 C4` (`balanced`)** (`0.42–0.53×` live iso RTF, `5.40–7.65 s` TTS stage; cloud `Edge-TTS` avoids local GPU but lacks cloning & offline SLA) |
| **5. Complete 25-minute workflow PASS?** | **Partition math & speech-aware snapping: `PASS`**. **Full GPU lip-synced 25-min E2E: `NOT RUN`** *(no 25-min MP4 input exists on disk)* |
| **6. All split MP4 parts complete & downloadable?** | Real `14.23 m` FFmpeg split produced **`2/2` decodable `h264+aac` MP4s + `manifest.json`** (`-c copy` showed `+6.08 s` GOP snap; production pipeline uses frame-accurate `libx264`). Download & manifest API routes verified (`15/15` unit tests). Live authenticated multi-part download test with user session should be re-run after re-registering `Kavya`. |
| **7. Remaining issues?** | (1) `dubsync.db` user `Kavya` needs re-registration/restore; (2) Human listening review `PENDING` (`C4` vs `C3` vs `C2` + HI/KN); (3) Full GPU E2E `NOT RUN` on `7m`, `15m`, `22m`, `25m`; (4) No automated Kannada ASR CER; (5) No authorized male-speaker benchmark; (6) Rule-based G2P fallback imperfect on unseen names/words; (7) YouTube anti-bot gate blocks unauthenticated repeat download of `xla3v5cRPlk`; (8) `DUBSYNC_INDICF5_ENABLED=false` stays default. |

---

## 3. Protection & Verification Summary
- **GPU Thermal Safety:** Peak `62°C` across all 6 live `C4/C3/C2` runs (`23°C` below `85°C` hard stop); VRAM steady at `1,842 MiB / 6,144 MiB`; worker graceful shutdown `exit=0`.
- **Languages:** Hindi (`hi`) and Kannada (`kn`) **ONLY**; Punjabi excluded everywhere.
- **Preserved:** All Phase 2A–5 reports, model caches, uploads, backups (`pre_final_integration_20261227`, `pre_url_import_fix_20261227`, `pre_phase4_20261227`, `pre_phase5_20261227`, `pre_phase6_20261227`), CUDA/PyTorch/venvs untouched.
- **Public Deployment:** Not enabled.
