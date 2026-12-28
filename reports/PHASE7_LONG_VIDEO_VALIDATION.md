# DubSync AI — Phase 7: Long-Video Validation Status

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Honesty Rule Applied:** **No duration is marked `PASS` for full GPU dubbing unless the full GPU pipeline actually processed that duration.**

---

## 1. Exact Status Matrix

| Duration Target | Available Real Input (`uploads/`) | Partition Math & Speech-Aware Snap | Real FFmpeg Split & Manifest | Full GPU Dubbing E2E (`IndicF5 C4` + Wav2Lip) |
|---|---|---|---|---|
| **Short (`10.17 s`)** | `youtube_9ea555bf1790.mp4` (`audio=True`) | **`PASS`** (`1` part) | **`PASS`** | **`PASS`** — HI (`33.96 s`) & KN (`16.65 s`), `0` fb, `0.0 s` drift, `0.000 s` ovf, `0` clip |
| **`7 min` (`420 s`)** | `youtube_a3073758d026.mp4` (`425.71 s`, `7.10 m`, `aac 44.1 kHz`) | **`PASS`** (`[420.0]`) | Not re-sliced (single part) | **`NOT RUN`** *(deferred — ~11–18 min estimated wall time per language on laptop RTX 3050)* |
| **`15 min` (`900 s`)** | Closest: `youtube_ffc7eeddf121.mp4` (`853.77 s`, `14.23 m`, `aac 44.1 kHz`) | **`PASS`** (`[600.0, 300.0]` / SA `[603.2, 296.8]`) | **`PASS`** (`2/2` decodable `h264+aac` MP4s + `manifest.json`)* | **`NOT RUN`** *(deferred — ~25–38 min estimated wall time per language)* |
| **`22 min` (`1320 s`)** | **None on disk** | **`PASS`** (`[600.0, 600.0, 120.0]` / SA `[603.2, 599.3, 117.5]`) | **`NOT RUN`** (no input) | **`NOT RUN`** (no input) |
| **`25 min` (`1500 s`)** | **None on disk** | **`PASS`** (`[600.0, 600.0, 300.0]` / SA `[603.2, 599.3, 297.5]`) | **`NOT RUN`** (no input) | **`NOT RUN`** (no input) |

*\*Stream-copy (`-c copy`) test showed `+6.08 s` GOP keyframe snap overlap across `600.0 s`; the actual dubbing pipeline uses frame-accurate `-c:v libx264` re-encoding ([dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py#L1515-L1531)).*

---

## 2. How to Run Long-Video GPU Validation Safely (One Job at a Time)
When ready on AC power with a cool laptop GPU (`< 55°C` start):
1. Start the persistent `IndicF5 C4` worker in terminal 1:
   ```powershell
   & "D:\projects\DubSync AI\scripts\start_indicf5_worker.ps1"
   ```
2. Submit **one job at a time** (start with `youtube_a3073758d026.mp4` `7.10 m`, check temperature & outputs, then `youtube_ffc7eeddf121.mp4` `14.23 m`):
   - **Never run HI and KN concurrently** on the 6 GB RTX 3050 laptop GPU.
   - Keep the `>= 85°C` thermal hard stop active.
   - Supply real authorized `22 min` and `25 min` English MP4s with audio to execute the remaining two buckets.
