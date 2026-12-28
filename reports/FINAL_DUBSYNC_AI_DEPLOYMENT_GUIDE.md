# DubSync AI — Deployment, Startup & Rollback Guide

**Date:** 2026-12-27  
**Project Root:** `D:\projects\DubSync AI`  
**No cloud deployment performed — local loopback startup only.**

---

## 1. Two-Process Startup Commands (Recommended)

### Terminal 1 — Persistent IndicF5 GPU Voice Worker (Loopback `127.0.0.1:5055`)
Runs strictly inside `C:\Users\User\dubsync_voice\venv` so dependencies never conflict with Flask:
```powershell
powershell -ExecutionPolicy Bypass -File "D:\projects\DubSync AI\scripts\start_indicf5_worker.ps1"
```
*(Optional faster dev boot skipping the ~3.5 s SHA-256 read: add `-SkipSha256`.)*

Verify worker health:
```powershell
Invoke-RestMethod http://127.0.0.1:5055/health | ConvertTo-Json -Depth 4
```

### Terminal 2 — DubSync AI Flask Web Application (`http://127.0.0.1:5000`)

**Safe default (IndicF5 disabled — existing `indic_tts` engine):**
```powershell
powershell -ExecutionPolicy Bypass -File "D:\projects\DubSync AI\scripts\start_dubsync_web.ps1"
```

**With persistent IndicF5 enabled (`C4` default; optional `-IndicF5Profile high` for `C3` or `max_quality` for `C2`):**
```powershell
powershell -ExecutionPolicy Bypass -File "D:\projects\DubSync AI\scripts\start_dubsync_web.ps1" -EnableIndicF5 -IndicF5Profile balanced
```

Verify Flask voice-engine status:
```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/voice-engine/health | ConvertTo-Json -Depth 4
```

### Supporting Services
- **Database:** Local SQLite (`D:\projects\DubSync AI\database\dubsync.db`) — requires **no** separate service process.
- **FFmpeg:** Bundled automatically via `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe`.
- **Hugging Face Cache:** Offline cache at `C:\Users\User\dubsync_voice\hf_cache` (`HF_HUB_OFFLINE=1`).

---

## 2. Graceful Shutdown & Clean Restart
- Stop IndicF5 worker cleanly (releases GPU VRAM & temp files):
  ```powershell
  Invoke-RestMethod -Method Post http://127.0.0.1:5055/shutdown
  ```
- If the worker reaches **`>=85°C`**, it automatically enters `THERMAL_HALTED`, aborts active/queued jobs cleanly, and refuses new synthesis until restarted after cooling.
- Stop Flask with `Ctrl+C`. On next startup, `job_worker.recover_interrupted_jobs(app)` recovers interrupted jobs and cleans stale `.part` uploads automatically.

---

## 3. Configuration Reference (`.env`)
```env
DUBSYNC_INDICF5_ENABLED=false            # Keep false until human sign-off; set true to route TTS to worker
INDICF5_WORKER_URL=http://127.0.0.1:5055 # Loopback-only worker endpoint
INDICF5_QUALITY_PROFILE=balanced         # balanced (C4) | high (C3) | max_quality (C2) | fp32_safe (C1)
INDICF5_WORKER_TIMEOUT_SECONDS=120
INDICF5_ALLOW_FALLBACK_TO_INDIC_TTS=true # Explicit logged fallback if worker offline
# INDICF5_WORKER_TOKEN=<local-secret>    # Optional bearer auth between Flask and worker
```

---

## 4. Backup & Instant Rollback
Pre-integration backup saved at:
`D:\projects\DubSync AI\backups\pre_final_integration_20261227\`

To roll back immediately:
1. Disable flag immediately (no file revert needed): set `DUBSYNC_INDICF5_ENABLED=false` and restart Flask.
2. Or restore exact original files:
   ```powershell
   Copy-Item "D:\projects\DubSync AI\backups\pre_final_integration_20261227\*" "D:\projects\DubSync AI\" -Recurse -Force
   ```

---

## 5. Production Hardening Before Any Public Deployment
- Switch `DATABASE_URL` to PostgreSQL and replace `SECRET_KEY` with a strong random value.
- Set `INDICF5_WORKER_TOKEN`, `REQUIRE_UPLOAD_AUTH=true`, `FLASK_ENV=production`, `FLASK_DEBUG=false`.
- Keep the IndicF5 worker bound strictly to `127.0.0.1` (never expose port `5055` publicly).
- Complete human listening sign-off, authorized male speaker test, and a full end-to-end 25-minute video render test before public launch.
