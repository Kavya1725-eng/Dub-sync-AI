# DubSync AI — Phase 8: Long-Video End-to-End Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**7.10m HI Telemetry JSON:** [phase8_long_7m10_hi.json](file:///d:/projects/DubSync%20AI/reports/phase8_long_7m10_hi.json)  
**7.10m HI Output MP4:** [dubbed_part_01.mp4](file:///d:/projects/DubSync%20AI/outputs/7e8e3c02-1d92-439a-9de1-d1375aeb3fba/dubbed_part_01.mp4)  
**7.10m HI Manifest:** [manifest.json](file:///d:/projects/DubSync%20AI/outputs/7e8e3c02-1d92-439a-9de1-d1375aeb3fba/manifest.json)

---

## 1. Execution Status Across All Long-Video Buckets

| Video | Real Duration | Lang | Pipeline E2E Status | Measured Result / Reason |
|---|---:|---:|---|---|
| **Short (`youtube_9ea555bf1790.mp4`)** | `10.17 s` | `hi` / `kn` | **`PASS`** | Phase 6 `C4`/`C3`/`C2`: `0` fb, `0.0 s` drift, `0.000 s` res ovf, `0` clip |
| **`7.10 m` (`youtube_a3073758d026.mp4`)** | `425.71 s` | **`hi`** | **`PASS (pipeline COMPLETED)`** *with alignment caveat below* | **`658.03 s` (`10m 58s`, `1.546×` full RTF)**, **`71/71 indicf5` (`0` fb)**, `22.63 MB`, `425.60 s`, `0.0 s` drift, `0` clip, **`63°C`** |
| **`7.10 m` (`youtube_a3073758d026.mp4`)** | `425.71 s` | `kn` | **`NOT RUN`** | Deferred to avoid another ~11 min sustained laptop GPU run in this session |
| **`14.23 m` (`youtube_ffc7eeddf121.mp4`)** | `853.77 s` | `hi` / `kn` | **`NOT RUN`** | Real English speech confirmed (`17` segs/45s, `en 0.97`), split & manifest verified in Phase 6; full GPU dubbing (~22–25 min/lang est.) deferred |
| **`22 m`** | — | `hi` / `kn` | **`NOT RUN`** | No real `22 m` MP4 input exists on disk |
| **`25 m`** | — | `hi` / `kn` | **`NOT RUN`** | No real `25 m` MP4 input exists on disk |

---

## 2. Real `7.10-Minute` Hindi `IndicF5 C4` + Wav2Lip Measurements

| Metric | Measured Value |
|---|---|
| **Job ID / Status** | `7e8e3c02-1d92-439a-9de1-d1375aeb3fba` / **`COMPLETED`** |
| **Output File / Size** | [dubbed_part_01.mp4](file:///d:/projects/DubSync%20AI/outputs/7e8e3c02-1d92-439a-9de1-d1375aeb3fba/dubbed_part_01.mp4) (`22,633,381 B` / `21.58 MB`) |
| **Decodable / Streams** | `True` · `h264 640×360 @ 15.0 fps` · `aac 48,000 Hz mono` |
| **Video / Audio Dur / Drift** | `425.60 s` / `425.60 s` / **`0.0 s`** |
| **Peak / RMS / Clipped** | `0.9005` / `0.0960` / **`0` clipped samples** |
| **ASR → Translation Units** | `95` raw Whisper segments → **`71` coherent units** |
| **TTS Provider / Fallbacks** | **`indicf5` (`71 / 71`, `0` fallback)** |
| **GPU Temp / VRAM** | **`46°C → 63°C`** (`22°C` below `85°C` stop) · **`1,876 MiB / 6,144 MiB`** |
| **Total Wall / Full RTF** | **`658.03 s` (`10m 58s`) / `1.546×`** |
| **Worker Shutdown / DB** | `exit=0` · `database/dubsync.db` unchanged (`216d1504...e1418`) |

### Per-Stage Breakdown (`7.10 m` Hindi)
| Stage | Duration (s) |
|---|---:|
| Validation | `10.034 s` |
| Audio Extraction | `0.399 s` |
| Faster-Whisper ASR (`base`, CUDA) | `4.518 s` |
| Diarization (acoustic clustering) | `3.794 s` |
| Speaker Classification | `2.211 s` |
| Visual Tracking (`6,384` frames) | `11.458 s` |
| NLLB Translation + Speaker Ref Prep | `16.286 s` |
| **TTS Generation (`71` units, `IndicF5 C4`)** | **`577.341 s`** *(87.7% of wall time)* |
| Audio Alignment & Assembly | `4.324 s` |
| Audio Verification | `0.179 s` |
| **Wav2Lip Neural Lip-Sync (`6,384` frames)** | **`25.946 s`** *(neural `24.72 s`)* |
| Finalizing & Manifest | `0.639 s` |

---

## 3. Critical Real-World Finding Exposed ONLY by the `7.10 m` Run!

- **`Overlaps detected: 32`, `max_overlap_duration = 6.455 s`, `MAE = 995.2 ms`, `unexpected_silence_count = 9`**.
- **Root Cause:** `333.12 s` of spoken English translated into **`401.73 s` of Hindi speech** (`+20.6%` expansion!). Even after `52` pause absorptions and `45` bounded tempo adjustments (`364.70 s`), dense back-to-back turns accumulated cascading shift/overlap up to `6.455 s` (`Seg 68→69: 7.075 s`; `Seg 70→71: 7.059 s`).
- **Second minor finding:** The test script printed `status="FAILED", parts=[]` because `dubbing_pipeline.py` writes outputs to hardcoded `Path("outputs") / job_id` instead of `app.config["OUTPUT_FOLDER"]` (same pattern we just fixed in `api_routes.py`). The real MP4 and manifest exist cleanly at `D:\projects\DubSync AI\outputs\7e8e3c02-1d92-439a-9de1-d1375aeb3fba\`.
- **Recommended fix before unsupervised long-video production:** Add concise translation-density optimization for long Hindi **and** Kannada utterances (Phase 2E style) + global cumulative drift re-anchoring, and replace hardcoded `Path("outputs")` in `dubbing_pipeline.py` with `OUTPUT_FOLDER`.
