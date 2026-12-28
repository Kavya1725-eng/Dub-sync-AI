# DubSync AI — Phase 6: Long-Video End-to-End Validation Results

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Inventory Checked:** `D:\projects\DubSync AI\uploads\` (all unique MP4s probed with `ffprobe`)

---

## 1. Real Video Inputs Available on Disk

| Bucket | Best Available File (`uploads/`) | Real Duration | Audio | Resolution |
|---|---|---:|---|---|
| **Short** | `youtube_9ea555bf1790.mp4` | `10.17 s` (`0.17 m`) | Yes | `360×640 @ 29.9 fps` |
| **~7 min** | `youtube_a3073758d026.mp4` | `425.71 s` (`7.10 m`) | Yes | `1280×720 @ 29.97 fps` |
| **~8 min** | `youtube_e75e20013c96.mp4` | `480.79 s` (`8.01 m`) | Yes | `1280×720 @ 23.98 fps` |
| **~13 min** | `youtube_5cdb2a5cca92.mp4` | `783.86 s` (`13.06 m`) | Yes | `1280×720 @ 25.0 fps` |
| **~14.2 min** | `youtube_ffc7eeddf121.mp4` | `853.77 s` (`14.23 m`) | Yes | `1280×720 @ 29.97 fps` |
| **22 min** | *None on disk* | — | — | — |
| **25 min** | *None on disk* | — | — | — |

*(Note: `youtube_9b7f8ccf6a80.f398.mp4` is `16.76 m` **video-only**, `audio=False`.)*

---

## 2. Honest Execution Matrix (No Fabricated Long-Video Results!)

| Test Video | Language | Partition / Split Logic | Full GPU Dubbing E2E (`IndicF5 C4` + Wav2Lip) | Status & Reason |
|---|---|---|---|---|
| **Short (`10.17 s`)** | `hi` | `1` part (`PASS`) | **`PASS`** (`33.96 s`, `3/3 indicf5`, `0` fb, `0.0 s` drift, `0` ovf, `0` clip) | Executed live ([phase6_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase6_validation_results.json)) |
| **Short (`10.17 s`)** | `kn` | `1` part (`PASS`) | **`PASS`** (`16.65 s`, `3/3 indicf5`, `0` fb, `0.0 s` drift, `0` ovf, `0` clip) | Executed live ([phase6_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase6_validation_results.json)) |
| **7 min (`420 s`)** | `hi` / `kn` | `1` part `[420.0]` (`PASS`) | **`NOT RUN`** | Deferred to avoid sustained laptop GPU heat inside a single turn; real `7.10 m` input exists (`youtube_a3073758d026.mp4`) |
| **14.23 min / 15 min** | `hi` / `kn` | `2` parts (`PASS`, real FFmpeg split `playable=True` on `14.23 m`) | **`NOT RUN`** | Real split + manifest verified; full GPU neural dubbing NOT run yet |
| **22 min (`1320 s`)** | `hi` / `kn` | `3` parts `[603.2, 599.3, 117.5]` (`PASS`) | **`NOT RUN`** | **No `22 min` MP4 input exists on disk** |
| **25 min (`1500 s`)** | `hi` / `kn` | `3` parts `[603.2, 599.3, 297.5]` (`PASS`) | **`NOT RUN`** | **No `25 min` MP4 input exists on disk** |

---

## 3. Projected Timings *(ESTIMATES ONLY — NOT Measurements)*
Using the measured warm full-pipeline RTF on the short clip (`C4`: `1.64×` KN / `~2.40×` warm HI; isolated TTS RTF `0.42–0.53×` + Wav2Lip + overhead):
- **7 min video:** ~`11–18 min` wall time *(estimate, depends on `fast` vs `high` Wav2Lip resolution and cooling pauses)*
- **15 min video:** ~`25–38 min` wall time *(estimate)*
- **25 min video:** ~`40–65 min` wall time *(estimate, with thermal backoff below `85°C`)*

*(Do NOT quote projected numbers as measured throughput; run a dedicated thermal-monitored session on `youtube_a3073758d026.mp4` (`7.10 m`) and `youtube_ffc7eeddf121.mp4` (`14.23 m`) to collect real long-video timings.)*
