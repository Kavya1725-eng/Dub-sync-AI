# PHASE 2F — GPU Performance & Bottleneck Analysis (`ai4bharat/IndicF5`)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.46.1`, `vocos 0.1.0`)  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6,143.5 MiB` VRAM, Ampere Tensor Cores, `bfloat16` native)  
**Machine-Readable Results:** [phase2f_performance_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/results/phase2f_performance_results.json)  
**Benchmark Script:** [run_phase2f_gpu_optimization.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2f/run_phase2f_gpu_optimization.py)

---

## 1. Stage 1 — Exact Per-Stage Bottleneck Profile (`HOST hi seg08`, `nfe=32`, `fp32`)

| Component | Measured Time | Share of Per-Call Time | Note |
|---|---:|---:|---|
| **`ema_model.sample()` (DiT ODE, 32 steps / 64 passes)** | **`10,488.15 ms`** | **`98.85%`** | **Overwhelming single bottleneck!** |
| FFmpeg single-pass `atempo` | `51.98 ms` | `0.49%` | Negligible |
| `pydub` ref preprocessing | `28.96 ms` | `0.27%` | Eliminated by ref cache |
| Soft-knee `-1.0 dBTP` limiter + trim + WAV I/O | `28.83 ms` | `0.27%` | Negligible |
| `vocos.decode()` | `4.48 ms` | `0.04%` | Keep in `fp32` (tiny!) |
| WAV load + `mel_spec` | `2.34 ms` | `0.02%` | Eliminated by ref cache |
| Text + `convert_char_to_pinyin` | `0.80 ms` | `0.01%` | Negligible |
| *One-time:* cold load (`strict=True` 447/447) | `3,312.0 ms` | *(amortized)* | Persistent worker avoids reload |
| *One-time:* 3D reference mel cache build | `250.0 ms` | *(amortized)* | 2 speakers cached on CUDA |

---

## 2. Why `bfloat16` + `nfe_step` Beat Everything Else

- **Ref-mel caching alone (`C1`):** Saved only `~0.06 s/clip` (`115.40 → 114.65 s`, **`1.01×`**) — proves preprocessing was NOT the bottleneck.
- **`bfloat16` autocast on `DiT` (`C2`, full `nfe=32`, `vocos` in `fp32`):** Unlocked RTX 3050 Ampere Tensor Cores — cut wall time **`115.40 → 50.63 s` (`2.28×` FREE speedup!)** and dropped GPU max temp **`80 → 75°C`** with **zero quality loss** (`HI CER mean: 0.1374 → 0.1274`!).
- **Adding `nfe_step=24` (`C3`):** **`38.65 s` (`2.99×`)**, median RTF **`0.988×`**, **`74°C`**.
- **Adding `nfe_step=16` (`C4`):** **`26.89 s` (`4.29×`)**, **median RTF `0.685×`**, **mean RTF `0.818×`**, **min RTF `0.330×`**, **`73°C`** (`-7°C` cooler than baseline!).
- **Why `batch=2` mixed-ref failed (`C6`/`C7`):** Padding `GUEST`'s `4.03 s` ref mel up to `HOST`'s `7.65 s` ref mel wasted FLOPs (slower than `C4`: `38.50 s` vs `26.89 s`), raised VRAM (`2,644 MiB`), raised temp (`79–82°C`), **AND degraded quality/identity** (`CER 0.27–0.69`, `1` leak in `C7`, `91.7%` own-beats-other in `C6`).
- **Why `float16` failed (`C5`):** **`12/12` `NaN/Inf`!** `DiT` activations overflow `fp16`'s limited dynamic range (`max 65,504`). **Never use `fp16` on IndicF5; use `bfloat16` only.**

---

## 3. Real-Time Target Verdict (`RTF ≤ 1.0`)

- **`C4_refcache_bf16_nfe16` ACHIEVED `RTF < 1.0` on median (`0.685×`) AND mean (`0.818×`)** across the 12-clip representative matrix (`min = 0.330×` on long clips; short `1.08 s` clips remain `~1.62×` p95 due to fixed ref-mel framing overhead).
- **25-minute video projection (estimate, warm worker, sequential `C4`):** ~**`17–20 min`** TTS time (down from `~75 min` baseline `fp32/nfe=32` and `~48–52 min` Parler-TTS — estimate assumes similar clip-length mix; measure end-to-end before production SLA claims).
- **Peak VRAM:** **`2,076.8 MiB` alloc / `2,168.0 MiB` reserved** (`<36%` of RTX 3050 `6,143.5 MiB`).
- **Reproducible command:**
  ```powershell
  C:\Users\User\dubsync_voice\venv\Scripts\python.exe "D:\projects\DubSync AI\voice_engine\phase2f\run_phase2f_gpu_optimization.py"
  ```
