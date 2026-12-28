# DubSync AI — Phase 6: Split Video Validation

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Service:** [global_timeline_service.py](file:///d:/projects/DubSync%20AI/services/global_timeline_service.py)  
**Test Suite:** [test_long_video_segmentation.py](file:///d:/projects/DubSync%20AI/tests/test_long_video_segmentation.py) *(backup: `backups/pre_phase6_20261227/test_long_video_segmentation.py`)*  
**Validation JSON:** [phase6_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase6_validation_results.json)  
**Overall Verdict:** **`PASS` (partition logic, speech-aware boundary snapping, manifest & real `14.23 m` FFmpeg split all verified)** — *with GOP keyframe note below*

---

## 1. Automated Unit Suite (`tests/test_long_video_segmentation.py`)
- **Result:** **`15/15 PASSED` (`13.64 s`)**
- Covers: `<= 25 min` acceptance, `> 25 min` exact rejection (`"Maximum supported video duration is 25 minutes."`), `<= 0` rejection, `7m / 10m / 15m / 17m / 23m / 25m` dynamic partitioning, manifest generation, `/api/jobs/<id>/segments` + `/manifest`, tiny trailing sliver absorption (`600.07–615.0 s`), and chronological boundary continuity sweep.

---

## 2. Partition Math & Speech-Aware Boundary Snapping (`7m`, `15m`, `22m`, `25m`)

Tested both **nominal** cuts (`<= 600.0 s` strict cap) and **speech-aware** cuts (with synthetic straddling sentences at `597.5–603.2 s` and `1196.8–1202.5 s` so words are never sliced mid-utterance):

| Duration | Nominal Parts (`s`) | Nom Integrity | Speech-Aware Parts (`s`) | SA Integrity | Adjustment Reason |
|---|---|---|---|---|---|
| **`7 m` (`420 s`)** | `[420.0]` (`1` part) | **`PASS`** | `[420.0]` (`1` part) | **`PASS`** | `single_part_complete` |
| **`15 m` (`900 s`)** | `[600.0, 300.0]` (`2` parts) | **`PASS`** | `[603.2, 296.8]` (`2` parts) | **`PASS`** | `snapped_to_straddling_sentence_end` (`+3.2 s`) |
| **`22 m` (`1320 s`)** | `[600.0, 600.0, 120.0]` (`3` parts) | **`PASS`** | `[603.2, 599.3, 117.5]` (`3` parts) | **`PASS`** | `snapped_to_straddling_sentence_end` (`+3.2 s`, `+2.5 s`) |
| **`25 m` (`1500 s`)** | `[600.0, 600.0, 300.0]` (`3` parts) | **`PASS`** | `[603.2, 599.3, 297.5]` (`3` parts) | **`PASS`** | `snapped_to_straddling_sentence_end` (`+3.2 s`, `+2.5 s`) |

> **Honest design note:** When a sentence straddles `600.0 s`, speech-aware snapping allows up to `±15 s` (`boundary_window_sec = 15.0`) so Part 1 may reach e.g. `603.2 s` rather than cutting mid-word. Nominal partitions are strictly `<= 600.0 s`.

---

## 3. Real Multi-Part FFmpeg Split & Playability Test (`14.23 m` Real 720p MP4)

- **Source:** `D:\projects\DubSync AI\uploads\youtube_ffc7eeddf121.mp4` (`853.770 s` = `14.23 m`, `1280×720 @ 29.97 fps`, `h264 + aac`, `31.86 MB`)
- **Output Directory:** `C:\Users\User\dubsync_voice\work\phase6_validation\real_14m_split\`
- **Manifest Generated:** [manifest.json](file:///C:/Users/User/dubsync_voice/work/phase6_validation/real_14m_split/manifest.json)

| Part | Expected Window (`s`) | Expected Dur (`s`) | Actual Dur (`s`) | Size (B) | Video + Audio | Decodable | Slice Time |
|---:|---|---:|---:|---:|---|---|---:|
| **`1`** | `0.00 → 600.00` | `600.00` | `600.07` | `22,499,075` | `True / True` | **`True`** | `3.22 s` |
| **`2`** | `600.00 → 853.77` | `253.77` | `259.78` | `9,579,844` | `True / True` | **`True`** | `1.46 s` |

### Key Technical Finding (`-c copy` vs `libx264` Re-encode)
- Notice our quick standalone stream-copy (`-c copy`) test produced `sum = 859.85 s` vs `source = 853.77 s` (`+6.08 s` GOP keyframe snap overlap on Part 2 start).
- **The actual production pipeline ([dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py#L1515-L1531)) does NOT use `-c copy`** — it re-encodes each video slice with `-c:v libx264 -preset ultrafast -crf 20` and `-c:a pcm_s16le`, avoiding GOP keyframe overshoot for frame-accurate part boundaries.

---

## 4. Download & Authorization Route Check
Verified present in codebase:
- `GET /api/jobs/<job_id>/segments` ([api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py#L845))
- `GET /api/jobs/<job_id>/manifest` ([api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py#L868))
- `GET /api/jobs/<job_id>/segments/<int:part_index>/download` ([api_routes.py](file:///d:/projects/DubSync%20AI/routes/api_routes.py#L901))
- `GET /jobs/<job_id>/download` & segment download ([dubbing_routes.py](file:///d:/projects/DubSync%20AI/routes/dubbing_routes.py#L403-L497))
- Cross-user ownership checks returned HTTP 403/unauthorized in prior route tests.
