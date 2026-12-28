# PHASE 2E — Kannada Duration Alignment & Pause-Borrowing Validation

**Date:** 2026-12-27  
**Machine-Readable Results:** [phase2e_kannada_validation_results.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2e/results/phase2e_kannada_validation_results.json)  
**Audio Samples:** `C:\Users\User\dubsync_voice\work\audio\phase2e_kannada\` (`limited`, `trimmed`, `atempo_strict`, `atempo_pause_borrow`)

---

## 1. Before-vs-After Table — All 18 Revised Overflow Clips

| Spk / Seg | Bucket | Slot (s) | Chars (Old → New) | Dur (2C → 2E) | Strict Overflow (2C → 2E) | +`0.50 s` Pause Borrow Overflow | Sim Own |
|---|---|---:|---|---:|---:|---:|---:|
| **`GUEST s22`** *(pilot)* | `long` | `5.22` | `171 → 74` (`-56.7%`) | `11.84 → 4.96 s` | `4.59 →` **`0.00 s`** | **`0.00 s`** | `0.814` |
| **`GUEST s14`** *(pilot)* | `medium` | `2.50` | `79 → 58` (`-26.6%`) | `5.44 → 3.89 s` | `1.95 → 0.63 s` | **`0.13 s`** | `0.780` |
| **`GUEST s04`** *(pilot)* | `short` | `1.74` | `64 → 46` (`-28.1%`) | `4.45 → 3.18 s` | `1.79 → 0.75 s` | **`0.25 s`** | `0.818` |
| `HOST s22` | `long` | `5.22` | `171 → 74` (`-56.7%`) | `10.09 → 4.22 s` | `3.15 →` **`0.00 s`** | **`0.00 s`** | `0.824` |
| `GUEST s20` | `long` | `5.02` | `137 → 66` (`-51.8%`) | `9.45 → 4.50 s` | `2.82 →` **`0.00 s`** | **`0.00 s`** | `0.826` |
| `GUEST s16` | `long` | `5.37` | `146 → 83` (`-43.2%`) | `9.83 → 5.49 s` | `2.71 →` **`0.00 s`** | **`0.00 s`** | `0.790` |
| `HOST s20` | `long` | `5.02` | `137 → 66` (`-51.8%`) | `8.05 → 3.84 s` | `1.63 →` **`0.00 s`** | **`0.00 s`** | `0.837` |
| `HOST s16` | `long` | `5.37` | `146 → 83` (`-43.2%`) | `8.38 → 4.68 s` | `1.54 →` **`0.00 s`** | **`0.00 s`** | `0.846` |
| `HOST s14` | `medium` | `2.50` | `79 → 58` (`-26.6%`) | `4.64 → 3.32 s` | `1.29 → 0.16 s` | **`0.00 s`** | `0.818` |
| `HOST s04` | `short` | `1.74` | `64 → 46` (`-28.1%`) | `3.80 → 2.71 s` | `1.12 → 0.38 s` | **`0.01 s`** | `0.800` |
| `GUEST s15` | `medium` | `3.14` | `76 → 51` (`-32.9%`) | `5.31 → 3.56 s` | `1.11 →` **`0.00 s`** | **`0.00 s`** | `0.813` |
| `GUEST s17` | `long` | `6.82` | `139 → 95` (`-31.7%`) | `9.60 → 6.45 s` | `1.11 →` **`0.00 s`** | **`0.00 s`** | `0.803` |
| `GUEST s23` | `long` | `6.54` | `130 → 84` (`-35.4%`) | `8.97 → 5.67 s` | `0.86 →` **`0.00 s`** | **`0.00 s`** | `0.828` |
| `GUEST s08` | `medium` | `2.24` | `52 → 43` (`-17.3%`) | `3.58 → 2.90 s` | `0.62 →` **`0.04 s`** | **`0.00 s`** | `0.805` |
| `HOST s15` | `medium` | `3.14` | `76 → 51` (`-32.9%`) | `4.53 → 3.04 s` | `0.52 →` **`0.00 s`** | **`0.00 s`** | `0.816` |
| `GUEST s10` | `medium` | `2.73` | `55 → 43` (`-21.8%`) | `3.82 → 2.95 s` | `0.28 →` **`0.00 s`** | **`0.00 s`** | `0.802` |
| `HOST s08` | `medium` | `2.24` | `52 → 43` (`-17.3%`) | `3.06 → 2.47 s` | `0.21 →` **`0.01 s`** | **`0.00 s`** | `0.825` |
| `GUEST s18` | `long` | `8.10` | `122 → 87` (`-28.7%`) | `8.36 → 5.90 s` | `0.06 →` **`0.00 s`** | **`0.00 s`** | `0.844` |

---

## 2. Key Alignment Findings

- **`14 / 18` (`77.8%`) overflow cases were 100% resolved strictly inside the original slot (`≤0.04 s`)** with **zero pause borrowing** and **zero destructive stretching** (bounded single-pass FFmpeg `atempo [0.88, 1.18]`).
- **`16 / 18` (`88.9%`)** dropped to **`≤0.01 s`** when redistributing up to **`+0.50 s`** of adjacent pause budget.
- **Only `2 / 48` clips** remained slightly above `+0.50 s` pause borrow: **`GUEST s04` (`0.25 s`)** and **`GUEST s14` (`0.13 s`)**, both from tight source timestamp windows (`60 EN chars` in `1.74 s`, `58 EN chars` in `2.50 s`).
- **Important Pause-Borrowing Production Rule Caught:** On unchanged `HOST s23` (`slot=6.54 s`, `trim=7.11 s`), calling `fit_duration_single_pass` unconditionally with `slot + 0.50 = 7.04 s` hit the `±2%` `noop_within_tol` window (`applied_ratio=1.0`), leaving `0.07 s` overflow vs `0.0003 s` under strict fit. **In production, activate pause-borrowing ONLY when `strict_fit.overflow_s > 0.05`.**
- **No word cuts, no linear interpolation, no pitch distortion.** Native `24 kHz` preserved throughout.
