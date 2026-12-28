# DubSync AI — Phase 7: Database Recovery Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Active Database:** [dubsync.db](file:///d:/projects/DubSync%20AI/database/dubsync.db)  
**Pre-Phase-7 Safety Backup:** `D:\projects\DubSync AI\backups\pre_phase7_20261227\dubsync.db` (`987,136 B`, identical copy)  
**Recovery Status:** **`UNRECOVERABLE (No local backup copy exists)`** — **Schema Integrity: `OK`**

---

## 1. Recovery Audit Performed

| Source Checked | Finding |
|---|---|
| `database/dubsync.db` | Exists (`987,136 B`, `LastWriteTime: 27-12-2026 12:42:01`), `SHA-256: 216d150445a81852e7ca5fd054768d01a578fd73ed257e05cc42e98522ee1418`. **`PRAGMA integrity_check`: `ok`**. |
| Tables & Current Row Counts | `users`: **`0`**, `dubbing_jobs`: **`0`**, `custom_dictionary_entries`: **`0`**, `job_step_logs`: **`0`**. |
| `backups/` directory | Contains code backups only (`pre_final_integration_20261227`, `pre_url_import_fix_20261227`, `pre_phase4_20261227`, `pre_phase5_20261227`, `pre_phase6_20261227`); **no prior `.db` backup** existed before Phase 7. |
| Project root `*.db*` scan | Only `database/dubsync.db` found. |
| Windows Previous Versions (`vssadmin list shadows`) | **Blocked / requires elevated Administrator privileges** (`You don't have the correct permissions to run this command`). Check manually from an elevated prompt or File Explorer *Properties → Previous Versions* if you keep Windows Restore enabled. |

---

## 2. Root Cause Confirmed
- During Phase 6, running `pytest tests/test_long_video_segmentation.py` executed its pre-existing `app_ctx` fixture, which called `create_app()` **before** setting `app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"`.
- Because SQLAlchemy had already initialized against `database/dubsync.db`, `db.drop_all()` wiped the local user record (`id=1, 'Kavya', 'kavyajoijodesrinivas@gmail.com'`).
- **No password hashes or credentials were fabricated or inserted** per security rules.

---

## 3. Secure Re-Registration Instructions (User Action Required)
1. Optional first check (elevated Administrator PowerShell, if you use Windows System Restore / File History):
   ```powershell
   vssadmin list shadows
   ```
   Or right-click `D:\projects\DubSync AI\database\dubsync.db` → **Properties → Previous Versions**.
2. If no external backup exists, start the local web app and register cleanly through the official `/register` UI:
   ```powershell
   & "D:\projects\DubSync AI\scripts\start_dubsync_web.ps1"
   ```
   Then visit `http://127.0.0.1:5000/register`, create your account (`Kavya` / your email / strong password), and verify login at `/login`.
3. **Ongoing backup habit:** Before major runs, copy `database\dubsync.db` into `backups\` using:
   ```powershell
   Copy-Item "D:\projects\DubSync AI\database\dubsync.db" "D:\projects\DubSync AI\backups\dubsync_manual_$(Get-Date -Format yyyyMMdd_HHmm).db"
   ```
