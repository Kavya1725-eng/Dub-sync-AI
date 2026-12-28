# DubSync AI — Phase 2G Isolated IndicF5 Voice Engine Adapter

Isolated, modular wrapper around `ai4bharat/IndicF5` implementing all validated findings from Phases 2A–2F.
**Status:** Isolated validation only — **not** integrated into Flask, PostgreSQL, or production routing.

## Supported Production Languages
- Hindi (`hi`)
- Kannada (`kn`)
- All other languages (including Punjabi `pa`) are explicitly rejected with `UnsupportedLanguageError`.

## Primary & Fallback Inference Profiles
| Profile Name | Config ID | Precision (DiT / Vocos) | NFE | Status |
|---|---|---|---:|---|
| `balanced` (default) | `C4_refcache_bf16_nfe16` | `BF16` / `FP32` | `16` | Primary recommended |
| `high` | `C3_refcache_bf16_nfe24` | `BF16` / `FP32` | `24` | Conservative fallback |
| `max_quality` | `C2_refcache_bf16_nfe32` | `BF16` / `FP32` | `32` | Max-step BF16 fallback |
| `fp32_safe` | `C1_refcache_fp32_nfe32` | `FP32` / `FP32` | `32` | Explicit FP32-only fallback |

Rejected permanently: `C5` (`FP16` → `12/12 NaN/Inf`), `C6`/`C7` (`batch=2` → quality/identity/leak regression).

## Clean Interface
```python
from voice_engine.phase2g import generate_speech

result = generate_speech(
    text="ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.",
    language="kn",
    speaker_id="SPEAKER_00_HOST",
    reference_audio=r"C:\Users\User\dubsync_voice\work\refs_derived\SPEAKER_00_HOST_clean.wav",
    reference_text="हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट...",
    output_path=r"C:\Users\User\dubsync_voice\work\audio\phase2g_tests\sample.wav",
    duration_target=1.52,
    quality_profile="balanced",
)
```

## Safety Guarantees
- `strict=True` 447/447 checkpoint reload (`max_abs_diff == 0.0`) + SHA-256 verification.
- Strict per-speaker reference isolation (never silently substitutes another speaker).
- `-1.0 dBTP` soft-knee 4×-oversampled true-peak limiter + atomic PCM-16 WAV write + header/completeness check.
- Hard GPU thermal stop at `>= 85°C` (`ThermalSafetyError`).
- Non-destructive duration fitting (`0.88x–1.18x`, conditional `+0.50 s` pause borrow only when `strict_fit.overflow_s > 0.05 s`).

## Reproducible Test Command
```powershell
C:\Users\User\dubsync_voice\venv\Scripts\python.exe "D:\projects\DubSync AI\voice_engine\phase2g\tests\run_phase2g_validation.py"
```
