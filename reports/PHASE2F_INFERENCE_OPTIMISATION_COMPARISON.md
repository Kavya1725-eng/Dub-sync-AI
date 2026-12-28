# PHASE 2F — Inference Optimisation Comparison (All 8 Configurations)

**Date:** 2026-12-27  
**Dataset:** Identical 12-clip representative matrix (`HOST` & `GUEST` × `HI s00/s08/s22` + `KN s00/s14/s22` revised 2E), `seed=20260412`, `B_deva_phonetic`, `min_1.1s`, `-1.0 dBTP` soft-knee limiter, conditional `+0.50 s` pause borrow (only when `strict_fit.overflow_s > 0.05`).

---

## 1. Full 8-Configuration Benchmark Matrix

| Config | Total Wall (12) | Speedup | Wall Mean / Med (s) | **RTF Med / Mean / Min / P95** | **`RTF ≤ 1.0`?** | Peak VRAM (alloc/res) | Max Temp | `NaN/Inf` | Status |
|---|---:|---:|---|---|---|---:|---:|---:|---|
| **`C0_baseline_fp32_nfe32`** | `115.40 s` | `1.00×` | `9.62 / 9.21` | `2.989 / 3.395 / 1.586 / 6.501` | NO | `1,421 / 2,164 MiB` | `80°C` | `0` | Baseline |
| `C1_refcache_fp32_nfe32` | `114.65 s` | `1.01×` | `9.55 / 9.24` | `2.990 / 3.386 / 1.564 / 6.555` | NO | `1,420 / 2,164 MiB` | `80°C` | `0` | Marginal |
| **`C2_refcache_bf16_nfe32`** | **`50.63 s`** | **`2.28×`** | `4.22 / 4.14` | `1.292 / 1.538 / 0.648 / 3.016` | Long only | `2,092 / 2,168 MiB` | **`75°C`** | `0` | **Max-Quality Option** |
| **`C3_refcache_bf16_nfe24`** | **`38.65 s`** | **`2.99×`** | `3.22 / 3.16` | **`0.988`** `/ 1.174 / 0.499 / 2.300` | Med `≤1.0` | `2,083 / 2,168 MiB` | **`74°C`** | `0` | **Balanced Option** |
| **`C4_refcache_bf16_nfe16`** ⭐ | **`26.89 s`** | **`4.29×`** | **`2.24 / 2.17`** | **`0.685 / 0.818 / 0.330 / 1.624`** | **YES (med & mean!)** | **`2,077 / 2,168 MiB`** | **`73°C`** | **`0`** | **RECOMMENDED** |
| `C5_refcache_fp16_nfe16` | *FAILED* | — | — | — | NO | — | `73°C` | **`12/12`** | **REJECTED (`NaN`)** |
| `C6_batched_b2_bf16_nfe16` | `38.50 s` | `3.00×` | `3.21 / 3.09` | `0.908 / 1.128 / 0.623 / 2.197` | Med only | `2,333 / 2,644 MiB` | `79°C` | `0` | **REJECTED (quality)** |
| `C7_batched_b2_bf16_nfe32` | `75.22 s` | `1.53×` | `6.27 / 6.10` | `1.795 / 2.191 / 1.218 / 4.184` | NO | `2,352 / 2,644 MiB` | `82°C` | `0` | **REJECTED (leak+CER)** |

---

## 2. Failed Experiments Logged Honestly
1. **`C5_refcache_fp16_nfe16`:** `12/12` `NaN/Inf` output tensors from `DiT` activation overflow in `float16`. Do **not** use `fp16` autocast with `IndicF5`.
2. **`C6_batched_b2_bf16_nfe16` & `C7_batched_b2_bf16_nfe32`:** True `batch=2` pairing `HOST` (`7.65 s` ref) + `GUEST` (`4.03 s` ref) degraded `HI CER beam=5` (`0.270` / `0.690` mean!), introduced `1` prefix leak in `C7`, lowered `C6` speaker match (`91.7%`), and ran **slower** than sequential `C4`.
3. **Thermal note (preliminary pass before adding per-clip cooling):** First attempt aborted safely at `85°C` on clip #8 of `C0` with zero harm; adding the per-clip cooling guard kept the full 96-clip matrix **`≤82°C`** (`C4` peaked at only **`73°C`**!).

---

## 3. Selected Optimal Configuration

- **Recommended Fast+Clean Configuration: `C4_refcache_bf16_nfe16`**
  - `torch.autocast("cuda", dtype=torch.bfloat16)` around `ema_model.sample()` (keeping `vocos.decode()` in `fp32`)
  - Cached 3D reference mel tensor on CUDA per speaker (`ref_cache_build = 0.25 s`)
  - `nfe_step = 16`, `cfg_strength = 2.0`, `sway_sampling_coef = -1.0`
  - Preserved `B_deva_phonetic` + `min_1.1s` floor + `-1.0 dBTP` soft-knee limiter + conditional `+0.50 s` pause borrow
  - **`4.29×` faster**, **`RTF med = 0.685×` / `mean = 0.818×`**, **`73°C`**, **`2.12 GiB` reserved VRAM**.
- **Conservative Fallback Option (`nfe_step=24` or `32`):** If human ears ever prefer extra diffusion steps on a subtle consonant, **`C3` (`bf16/nfe=24`, `2.99×`, `med RTF 0.988×`)** and **`C2` (`bf16/nfe=32`, `2.28×`, `HI CER mean 0.1274`)** are drop-in config flags (`nfe_step`).
