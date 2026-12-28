# PHASE 2G — Isolated IndicF5 Voice Engine Adapter

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Package Path:** `D:\projects\DubSync AI\voice_engine\phase2g\`  
**Isolated Environment:** `C:\Users\User\dubsync_voice\venv\Scripts\python.exe` (`Python 3.12.10`)  
**HF Cache:** `C:\Users\User\dubsync_voice\hf_cache`  
**Status:** **PASS — ISOLATED ONLY (NOT INTEGRATED INTO FLASK)**

---

## 1. Pre-Implementation Audit (Verified on Disk)

| Item | Verified Value |
|---|---|
| Python | `3.12.10` (`C:\Users\User\dubsync_voice\venv\Scripts\python.exe`) |
| PyTorch / Torchaudio | `2.6.0+cu124` / `2.6.0+cu124` |
| CUDA / cuDNN | `12.4` / `90100` (driver `617.71`) |
| Transformers / NumPy / SciPy / SoundFile / Vocos | `4.46.1` / `2.5.5` / `1.18.1` / `0.14.0` / `0.1.0` |
| GPU | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` VRAM, `bf16_supported = true`) |
| Checkpoint | `ai4bharat/IndicF5` rev `fb652a96e508091045890dae5bb99fe511facbcf` |
| Checkpoint Size | `1,402,789,408` bytes (`447` tensors) |
| Checkpoint SHA-256 | `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c` |
| Derived Clean References | `SPEAKER_00_HOST_clean.wav` (`7.65 s`) · `SPEAKER_01_GUEST_clean.wav` (`4.03 s`) |
| Verified `CFM.sample` Signature | `(cond, text, duration, *, lens=None, steps=32, cfg_strength=1.0, sway_sampling_coef=None, ...)` |
| Verified `preprocess_ref_audio_text` | `(ref_audio_orig, ref_text, clip_short=True, show_info=print, device=device)` |

---

## 2. Package Architecture (`voice_engine/phase2g/`)

| File | Responsibility |
|---|---|
| [__init__.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/__init__.py) | Public exports (`IndicF5Adapter`, `generate_speech`, profiles, typed exceptions) |
| [exceptions.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/exceptions.py) | 10 typed exceptions (`UnsupportedLanguageError`, `SpeakerIsolationError`, `ThermalSafetyError`, etc.) |
| [config.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/config.py) | Immutable `C4`/`C3`/`C2`/`FP32_SAFE` profiles, `hi`/`kn`-only language guard, forbidden `C5`/`C6`/`C7` blocker |
| [audio_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/audio_validation.py) | Input/output validation, NaN/Inf/empty/SR/channel/clipping/header checks, `-1.0 dBTP` soft-knee limiter, atomic WAV writes |
| [duration_controller.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/duration_controller.py) | `min_1.1s` short-utterance floor, Phase 2E Kannada density advisory (`>=20 chars/s`), non-destructive `0.88x–1.18x` fit + conditional `+0.50 s` pause borrow |
| [speaker_manager.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/speaker_manager.py) | SHA-256 speaker-to-audio binding isolation, CUDA reference-mel caching, temp WAV cleanup, explicit `invalidate()`/`clear()` |
| [adapter.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/adapter.py) | `IndicF5Adapter`, `strict=True` 447/447 reload, SHA-256 verification, BF16 DiT / FP32 Vocos, `>=85°C` thermal hard stop, `cleanup()`, module-level `generate_speech(...)` |
| [README.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/README.md) | Usage guide and reproducible validation command |
| [run_phase2g_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/tests/run_phase2g_validation.py) | Automated unit + GPU test suite covering Tests `A–O` and Phase 2F `C4` comparison |

---

## 3. Clean Interface

```python
generate_speech(
    text,
    language,
    speaker_id,
    reference_audio,
    reference_text,
    output_path,
    duration_target=None,
    quality_profile="balanced",
)
```

- **Supported languages:** Hindi (`hi`) and Kannada (`kn`) **ONLY**. Punjabi (`pa`) and all other codes raise `UnsupportedLanguageError`.
- **Primary profile (`balanced`):** `C4_refcache_bf16_nfe16` — `torch.autocast("cuda", dtype=torch.bfloat16)` strictly around `ema_model.sample()`, `FP32` `vocos.decode()`, cached CUDA reference mel, `nfe_step=16`, `cfg_strength=2.0`, `sway_sampling_coef=-1.0`.
- **Explicit fallbacks:** `high` (`C3`, `BF16`, `NFE=24`), `max_quality` (`C2`, `BF16`, `NFE=32`), and `fp32_safe` (`C1`, `FP32`, `NFE=32`). Never silently switches precision; `C5`/`FP16` and `C6`/`C7` (`batch=2`) raise `UnsupportedConfigurationError`.
- **Strict speaker isolation:** Cross-speaker override, duplicate WAV rebinding under a new `speaker_id`, and empty reference substitution all raise `SpeakerIsolationError`.
- **Defect caught & fixed during Phase 2G build:** `soundfile.write()` rejected `.wav.tmp` without explicit `format="WAV"`. Fixed in [audio_validation.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2g/audio_validation.py#L196-L199); all subsequent atomic writes passed RIFF header and truncation checks.

---

## 4. Files Created / Modified
- **Created:** `voice_engine/phase2g/` (9 files + `results/phase2g_validation_results.json`), `C:\Users\User\dubsync_voice\work\audio\phase2g_tests\` (8 test WAVs), and the 3 Phase 2G reports under `reports/`.
- **Modified outside Phase 2G:** **NONE.** `app.py` (`2026-11-27`), `config.py` (`2026-11-26`), `.env` (`2026-11-26`), PostgreSQL, Parler-TTS, original `speaker_voice_profiles/`, `temp/IndicF5_repo/`, and all Phase 2A–2F benchmark reports/JSONs remain untouched.
