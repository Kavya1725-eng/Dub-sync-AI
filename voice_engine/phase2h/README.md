# DubSync AI — Phase 2H Persistent IndicF5 Worker Prototype

Isolated, standalone single-GPU persistent worker wrapping the unmodified Phase 2G `IndicF5Adapter`.
Uses a local in-memory FIFO `queue.Queue` only — **zero** Flask, PostgreSQL, Redis, or production coupling.

## Lifecycle & Guarantees
1. **Single load / reuse:** `worker.start()` loads `IndicF5` once (`strict=True`, `447/447`, SHA-256 verified).
2. **Serialized GPU execution:** Dedicated daemon thread processes strictly **1 GPU inference job at a time**.
3. **Supported languages & profiles:** Hindi (`hi`) & Kannada (`kn`) only; `C4` primary (`balanced`), `C3` (`high`) & `C2` (`max_quality`) explicit fallbacks.
4. **Per-job error recovery:** Invalid language, missing ref, bad text, or `SpeakerIsolationError` fail/reject only that job; the worker stays `READY`.
5. **Thermal hard stop (`>=85°C`):** Transitions worker to `THERMAL_HALTED`, cancels pending queue items with `THERMAL_ABORTED`, and releases safe CUDA memory.
6. **Graceful shutdown & restart:** `worker.stop()` cleans temp files, unloads model, and frees VRAM; `worker.start()` restarts cleanly.

## Validation Command
```powershell
C:\Users\User\dubsync_voice\venv\Scripts\python.exe "D:\projects\DubSync AI\voice_engine\phase2h\tests\run_phase2h_worker_validation.py"
```
