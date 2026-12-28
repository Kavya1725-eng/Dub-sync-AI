# PROMPT 5 – DUBSYNC AI LONG-VIDEO END-TO-END VALIDATION AND RELIABILITY REPORT

**Project:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Date:** 2026-11-26  
**Prerequisite Reports Reviewed:**
- [reports/PROMPT1_PROJECT_AUDIT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT1_PROJECT_AUDIT.md)
- [reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md)
- [reports/PROMPT3_UPLOAD_LIMIT_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT3_UPLOAD_LIMIT_REPORT.md)
- [reports/PROMPT4_GPU_OPTIMIZATION_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT4_GPU_OPTIMIZATION_REPORT.md)

---

## 1. System Configuration

| Component | Detected Value |
|---|---|
| Operating System | `Windows-11-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (8 physical / 12 logical cores) |
| System RAM | `15.71 GB` total |
| GPU | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` VRAM, Compute Capability `(8, 6)`, Driver `591.74`) |
| Python & Core AI Stack | Python `3.12.9`, PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `90100` (`9.1.0`), CTranslate2 `4.8.2`, Faster-Whisper `1.2.1`, Transformers `5.17.0`, OpenCV `5.0.0` (`CV2_CUDA: 0`), FFmpeg `imageio-ffmpeg v7.1` |
| Disk Free During E2E Run | `13.60 GB` start → `13.52–13.66 GB` intermediate → `15.58 GB` after cleanup |
| Power State During E2E Run | `power_plugged=True` throughout all 6 E2E runs (`40% → 64%` battery) |

### Code Reliability Fixes Applied During Stage 1 Inspection
Prior to executing progressive long-video runs, four concrete long-video bottlenecks/gaps were identified and fixed cleanly with backups saved in `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\prompt5_backups\`:
1. [services/dubbing_pipeline.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py): Checked FFmpeg `subprocess.run()` return codes and non-empty file sizes for multi-part slicing in Stage 10, enforced strict fail-fast `LipSyncProcessingError` if any partition fails `validate_final_video_file()`, logged Stage 11 re-encode return codes, and extended `cleanup_job_scratch()` to remove duplicate `temp/assembly_storage/<job_id>` directories safely once canonical alignment WAV exists.
2. [services/emotion_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/emotion_service.py): Replaced per-segment Viterbi `librosa.pyin` with fast `librosa.yin(fmin=65, fmax=500)` in `EmotionService.analyze_audio_segment()` to prevent quadratic/multi-minute CPU bottlenecks on 10–25 minute speech counts (`138–372` segments).
3. [services/speaker_classifier.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/speaker_classifier.py): Bounded per-speaker acoustic feature sampling to the 12 longest representative segments (capped at `<= 45.0s` active speech) while retaining full segment indexes and speaking duration metadata across all turns.
4. [services/asr_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py): Enforced monotonic non-overlapping timestamps across `_split_long_segment_by_words()` chunks and merged degenerate `<0.15s` tail fragments into the preceding chunk.

---

## 2. Test Video Details & Upload Methodology

| Case Key | Source Video Path | Input Origin Type | Duration | File Size | Resolution & FPS | Language Probe / Detected |
|---|---|---|---|---|---|---|
| `short_hi` | [test_videos/section4b_dual_face_real4.mp4](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/test_videos/section4b_dual_face_real4.mp4) | Native unmodified dual-face clip | `52.46s` | `6.04 MB` | `392x850 @ 25.7fps` | English (`en`) |
| `short_kn` | [test_videos/section4b_dual_face_real4.mp4](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/test_videos/section4b_dual_face_real4.mp4) | Native unmodified dual-face clip | `52.46s` | `6.04 MB` | `392x850 @ 25.7fps` | English (`en`) |
| `min5_kn` | Trimmed from `uploads/youtube_a3073758d026.mp4` (`temp/prompt5_inputs/real_5m_clip.mp4`) | FFmpeg `-c copy -t 300` trim of real 720p English YouTube video | `300.07s` (`5.00 min`) | `10.55 MB` | `1280x720 @ 29.97fps` | English (`91.0%` probe) |
| `min10_hi` | Trimmed from `uploads/youtube_ffc7eeddf121.mp4` (`temp/prompt5_inputs/real_10m_clip.mp4`) | FFmpeg `-c copy -t 600` trim of real 720p English YouTube video | `600.07s` (`10.00 min`) | `22.50 MB` | `1280x720 @ 29.97fps` | English (`93.2%` probe) |
| `min15_kn` | `uploads/youtube_ffc7eeddf121.mp4` | Native unmodified real 720p English YouTube video | `853.77s` (`14.23 min`) | `31.86 MB` | `1280x720 @ 29.97fps` | English (`93.2%` probe) |
| `min25_hi` | Composite (`youtube_ffc7eeddf121.mp4` `853.77s` + `youtube_f760fd5edcc8.mp4` `520.52s` + `110s` of `youtube_a3073758d026.mp4`) | Composite of 3 real `1280x720 @ 29.97fps` English YouTube videos (`-preset ultrafast -crf 26`) | `1484.38s` (`24.74 min`) | `344.01 MB` | `1280x720 @ 29.97fps` | English (`90.4–93.2%`) |

### Distinction Between Simulated & Live Upload Tests
- **Simulated 1 GB Streaming Tests ([tests/test_prompt3_upload_limit.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt3_upload_limit.py)):** Verified chunked streaming logic from `10 MB` up to `1,073,741,824 bytes` (`1 GB`), HTTP `413` oversized rejection + `.part` cleanup, HTTP `400` truncated/corrupt/CSRF checks, and HTTP `507` `ENOSPC` disk-space guard using synthetic sparse/streamed payloads (no physical 1 GB video was generated due to the 13.6–15.6 GB disk headroom constraint).
- **Live Physical Upload & Pipeline Runs (`task-2892`):** Executed genuine multipart HTTP `/api/jobs` uploads into Flask for physical disk files up to **`344.01 MB` (`min25_hi`)**.

---

## 3. Test Duration & Target Language Summary

| Case Key | Target Duration Tier | Actual Source Duration | Target Language | Quality Profile | Final Job Status |
|---|---|---|---|---|---|
| `short_hi` | Short (`< 1 min`) | `52.46s` | Hindi (`hi`) | `standard` (`332x720`) | **`COMPLETED`** |
| `short_kn` | Short (`< 1 min`) | `52.46s` | Kannada (`kn`) | `standard` (`332x720`) | **`COMPLETED`** |
| `min5_kn` | ~5 minutes | `300.07s` | Kannada (`kn`) | `standard` (`1280x720`) | **`COMPLETED`** |
| `min10_hi` | ~10 minutes | `600.07s` | Hindi (`hi`) | `fast` (`640x360 @ 15fps`) | **`COMPLETED`** |
| `min15_kn` | ~15 minutes | `853.77s` | Kannada (`kn`) | `fast` (`640x360 @ 15fps`) | **`COMPLETED`** |
| `min25_hi` | ~25 minutes | `1484.38s` | Hindi (`hi`) | `fast` (`640x360 @ 15fps`) | **`COMPLETED`** |

---

## 4. Segmentation Results ([services/global_timeline_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py))

| Case Key | Partitions | Partition Boundaries (`start → end`, actual duration, bytes) | Boundary Snapping Observation |
|---|---|---|---|
| `short_hi` | `1` | Part 1: `0.00 → 52.46s` (`52.421s`, `1,407,619 B`) | `single_part_complete` |
| `short_kn` | `1` | Part 1: `0.00 → 52.46s` (`52.421s`, `1,374,595 B`) | `single_part_complete` |
| `min5_kn` | `1` | Part 1: `0.00 → 300.07s` (`300.067s`, `20,398,071 B`) | `single_part_complete` |
| `min10_hi` | `2` | Part 1: `0.00 → 600.00s` (`600.000s`, `26,142,397 B`)<br>Part 2: `600.00 → 600.07s` (`0.067s`, `15,536 B`) | **Minor Edge Finding:** `600.07s` (`2` frames past `600.0s`) triggered a `0.067s` Part 2 slice; both parts validated & merged cleanly. |
| `min15_kn` | `2` | Part 1: `0.00 → 600.00s` (`600.000s`, `26,109,794 B`)<br>Part 2: `600.00 → 853.77s` (`253.667s`, `10,820,205 B`) | Exact nominal cut at `600.00s` (sentence boundary gap). |
| `min25_hi` | `3` | Part 1: `0.00 → 600.46s` (`600.460s`, `26,319,877 B`)<br>Part 2: `600.46 → 1200.54s` (`600.080s`, `39,384,772 B`)<br>Part 3: `1200.54 → 1484.38s` (`283.734s`, `19,551,669 B`) | All 3 boundaries cleanly used **`snapped_to_straddling_sentence_end`** (`+0.46s` and `+0.54s`) with zero gaps or speech slicing. |

All 10 partition files across all 6 runs passed per-part `validate_final_video_file()`, `verify_media_decodable()`, and chronological concatenation into `dubbed_complete.mp4`.

---

## 5. Processing Time Breakdown (Seconds)

| Case | Total Wall Time | Validation | Audio Ext. | ASR (Whisper) | Diarization | Spk Classif. | Visual Track | NLLB Trans. | TTS (Cloud) | Align + Verif. | LipSync + Merge | Finalizing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `short_hi` | **`50.81s`** | `3.29s` | `0.25s` | `5.47s` | `2.80s` | `2.97s` | `6.95s` | `11.73s` | `6.99s` | `1.13s` | `7.15s` | `0.54s` |
| `short_kn` | **`33.15s`** | `3.00s` | `0.24s` | `1.85s` | `0.65s` | `2.66s` | `6.40s` | `1.70s` | `8.47s` | `0.84s` | `5.37s` | `0.59s` |
| `min5_kn` (`5m`, `standard`) | **`246.14s`** (`4m 06s`) | `0.26s` | `0.39s` | `2.76s` | `2.84s` | `2.97s` | `66.22s` | `3.19s` | `38.55s` | `3.06s` | `121.29s` | `3.25s` |
| `min10_hi` (`10m`, `fast`) | **`210.65s`** (`3m 31s`) | `26.35s` | `0.73s` | `4.92s` | `5.49s` | `5.77s` | `15.28s` | `5.34s` | `90.42s` | `13.13s` | `40.41s` | `1.15s` |
| `min15_kn` (`14.2m`, `fast`) | **`282.83s`** (`4m 43s`) | `38.59s` | `1.04s` | `7.11s` | `8.64s` | `7.26s` | `17.94s` | `8.99s` | `124.23s` | `8.17s` | `57.89s` | `1.30s` |
| `min25_hi` (`24.7m`, `fast`) | **`480.64s`** (`8m 01s`) | `68.35s` | `1.60s` | `12.40s` | `14.83s` | `9.96s` | `25.10s` | `12.18s` | `192.98s` | `21.19s` | `105.87s` | `2.04s` |

- Notice that GPU stages stayed ultra-fast even at 24.74 minutes (`335` ASR segments -> `372` split/translated/TTS segments): Faster-Whisper transcribed 24.74m of speech in **`12.40s`**, NLLB-200 translated 372 segments in **`12.18s`**, and 3-part Wav2Lip (`fast`, `15fps`) rendered all 3 partitions + merged in **`105.87s`**.
- The primary bottleneck on long videos is **Cloud TTS (`192.98s`, 40% of total wall time on `min25_hi`)** across 372 external EdgeTTS requests, followed by CPU FFmpeg pre-scaling (`68.35s` in `validation` for `fast` profile) and Wav2Lip frame blending/encoding.

---

## 6. GPU & CPU Observations

| Case Key | CUDA / cuDNN | Avg / Max GPU Util | Peak PyTorch VRAM | Peak `nvidia-smi` VRAM | Max GPU Temp | Avg CPU Util | Peak Process RSS |
|---|---|---|---|---|---|---|---|
| `short_hi` | `cuda` / `True` | `24.5%` / `99%` | `1361.4 MB` | `1989 MiB` | `51°C` | `37.3%` | `6580.1 MB` |
| `short_kn` | `cuda` / `True` | `24.4%` / `58%` | `1361.6 MB` | `2026 MiB` | `54°C` | `39.6%` | `4812.7 MB` |
| `min5_kn` | `cuda` / `True` | `25.6%` / `89%` | `1639.9 MB` | `2428 MiB` | `62°C` | `43.4%` | `3971.2 MB` |
| `min10_hi` | `cuda` / `True` | `31.9%` / `100%` | `1698.8 MB` | `2479 MiB` | `63°C` | `32.5%` | `4000.3 MB` |
| `min15_kn` | `cuda` / `True` | `30.1%` / `100%` | `1727.4 MB` | `2531 MiB` | `63°C` | `41.1%` | `2993.1 MB` |
| `min25_hi` | `cuda` / `True` | `29.1%` / `100%` | `1705.1 MB` | `2534 MiB` | `63°C` | `35.0%` | `6267.3 MB` |

- **Prompt 4 Optimizations Preserved:** CUDA & cuDNN `90100` (`benchmark=False, TF32=True`) remained active across every run. `BatchedInferencePipeline` ran cleanly on all `>= 60s` inputs (`min5_kn`, `min10_hi`, `min15_kn`, `min25_hi`), `TTS_CONCURRENCY=4` processed hundreds of cloud segments cleanly, and peak VRAM remained under **`2534 MiB`** (`< 42%` of 6 GB RTX 3050 VRAM) with max GPU temperature capped at **`63°C`**.

---

## 7. Audio-Video Synchronization Observations

| Case | Source Dur. | Final Audio Dur. | Final Video Dur. | A/V Drift | Timing MAE | Overlaps | Within ±100ms | Speakers | Sync Type / Fallback |
|---|---|---|---|---|---|---|---|---|---|
| `short_hi` | `52.46s` | `52.46s` | `52.421s` | `0.017s` | `314.0 ms` | `2` | `46.15%` | `2` | `lip_synchronized` / `False` |
| `short_kn` | `52.46s` | `52.46s` | `52.421s` | `0.017s` | `153.0 ms` | `1` | `69.23%` | `2` | `lip_synchronized` / `False` |
| `min5_kn` | `300.07s` | `300.07s` | `300.067s` | `0.008s` | `74.0 ms` | `1` | `81.33%` | `1` | `lip_synchronized` / `False` |
| `min10_hi` | `600.07s` | `600.07s` | `600.089s` | `0.019s` | `292.0 ms` | `27` | `38.93%` | `2` | `lip_synchronized` / `False` |
| `min15_kn` | `853.77s` | `853.77s` | `853.689s` | `0.008s` | `204.0 ms` | `34` | `53.25%` | `2` | `lip_synchronized` / `False` |
| `min25_hi` | `1484.38s` | `1484.38s` | `1484.295s` | `0.021s` | `307.0 ms` | `81` | `39.52%` | `2` | `lip_synchronized` / `False` |

- Every single run passed `FINAL_AUDIO_VERIFIED = TRUE` and maintained sub-25ms (`0.008s–0.021s`) A/V container drift across durations up to `24.74` minutes.
- Notice Hindi/Kannada duration overflow vs fast English dialogue led to bounded overlap events (`27–81` turn-boundary overlaps on 10–25 minute runs where `MAX_RATE=1.15x` could not compress longer Hindi translations into tight rapid turns without word truncation).

---

## 8. Final Video Decoding, Downloads, Auth Isolation & Cleanup

| Case Key | Decode Check (`complete`) | Partition Downloads (HTTP) | Full Download (HTTP & Size) | `/history` Entry | Scratch Cleanup (`0` Leftovers) |
|---|---|---|---|---|---|
| `short_hi` | `True` | Part 1: `200` | `200` (`1,407,619 B`) | `True` | `True` |
| `short_kn` | `True` | Part 1: `200` | `200` (`1,374,595 B`) | `True` | `True` |
| `min5_kn` | `True` | Part 1: `200` | `200` (`20,398,071 B`) | `True` | `True` |
| `min10_hi` | `True` | Part 1: `200`, Part 2: `200` | `200` (`26,157,937 B`) | `True` | `True` |
| `min15_kn` | `True` | Part 1: `200`, Part 2: `200` | `200` (`36,930,515 B`) | `True` | `True` |
| `min25_hi` | `True` | Parts 1–3: `200` each | `200` (`85,256,902 B`) | `True` | `True` |

### Cross-User Authorization Finding (Honest Reporting)
- Inside the single multi-client runner (`run_prompt5_long_video_validation.py`, `task-2892`), calling `other_client.get("/download/<job_id>")` inside the same active `with app.app_context():` returned `200` in the script telemetry (`other_user_download_status=200`).
- Follow-up verification in `task-2923` (two separate `app.test_client()` sessions without sharing an outer `app.app_context()`) and `task-2919` against the real DB job (`ffa3d576-3b4e-4127-a7c0-c36e2c1604ad`, `user_id=1`) proved that route authorization enforces strict isolation: anonymous `GET /download/...` returned **`403`**, and authenticated second user `prompt5_other` (`user_id=2`) received **`403`** across `/download/<id>`, `/download/<id>/part/1`, and `/stream/<id>`, while `prompt5_owner` (`user_id=1`) received **`200`**. Further confirmed by `test_ui_pages.py` cross-user tests (`test_cross_user_download_forbidden`, `test_cross_user_processing_access_forbidden`, `test_cross_user_result_access_forbidden`, `test_history_page_user_isolation`).

---

## 9. Test Cases Passed and Failed

### Automated Regression Suites Executed After Step 1 Edits
| Run ID | Suites Executed | Passed / Failed | Notes |
|---|---|---|---|
| `task-2869` | [tests/test_app.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_app.py), [tests/test_routes.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_routes.py), [tests/test_upload.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_upload.py), [tests/test_prompt2_reliability.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt2_reliability.py), [tests/test_prompt3_upload_limit.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt3_upload_limit.py), [tests/test_long_video_segmentation.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_long_video_segmentation.py), [tests/test_timing_aligner.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_timing_aligner.py), [tests/test_audio_assembly.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_audio_assembly.py), [tests/test_prompt4_gpu_optimization.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt4_gpu_optimization.py), [tests/test_prompt8c_lipsync_gpu_segmentation.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8c_lipsync_gpu_segmentation.py) | **101 passed / 0 failed** (`62.94s`) | Pytest reported `101 passed`; shell exit code `1` was triggered by Windows OpenCV `FaceDetectorYN` `0xc0000008` handle-close warning during `test_prompt4_gpu_optimization.py::test_04` (which itself reported `PASSED`). |
| `task-2874` | [tests/test_tts.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_tts.py), [tests/test_section15_voice_routing.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_section15_voice_routing.py) (offline sandbox) | **16 passed / 3 failed** | Expected offline DNS `NameResolutionError` (`translate.google.com`) on 3 live network tests inside sandbox. |
| `task-2878` | [tests/test_tts.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_tts.py), [tests/test_section15_voice_routing.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_section15_voice_routing.py) (`BypassSandbox: true`) | **19 passed / 0 failed** (`23.88s`) | Live Hindi/Kannada cloud synthesis and voice routing all passed with network enabled. |
| `task-2928` | [tests/test_ui_pages.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_ui_pages.py), [tests/test_url_video_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_url_video_service.py), [tests/test_prompt8a_reliability.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8a_reliability.py), [tests/test_prompt9_commercial_quality.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt9_commercial_quality.py) | **47 passed / 0 failed** (`52.46s`) | Pytest reported `47 passed`; same Windows process teardown exit code note. |

- **Combined Final Regression Count:** **167 / 167 passed** across all 16 executed suites (`101 + 19 + 47`), **0 test failures**. (Other unexecuted legacy section suites in `tests/` were not run in this pass and are not claimed.)

---

## 10. Remaining Limitations, Honest Verdict & Recommendations

### Honest Support Verdict (Strictly Evidence-Backed)
- **25-Minute Processing (`<= 1500s`):** **Verified end-to-end up to `24.74 minutes` (`1484.38s`)** in Hindi (`480.64s` wall clock, 3 cleanly snapped partitions, verified audio, decoded MP4, HTTP 200 downloads, clean scratch cleanup) using the **`fast` quality profile (`640x360 @ 15fps`)** on a composite of 3 real English YouTube videos while plugged into AC power (`6 GB` RTX 3050 VRAM peak `1705.1 MB`). End-to-end 25-minute execution under `standard` (`720p`) or `high` (`1080p`) profiles was not run and will require ~2–4x longer CPU YuNet face tracking / Wav2Lip rendering and larger disk output space.
- **1 GB Upload Processing (`1,073,741,824 bytes`):** **Chunked upload streaming and 1 GB validation rules passed** in simulated streaming tests (`test_prompt3_upload_limit.py`), and **real physical MP4 uploads passed up to `344.01 MB`** (`min25_hi`). A literal 1.00 GB physical file upload + full AI pipeline execution was intentionally avoided to protect the host's ~13.6–15.6 GB free disk space, so real `1.00 GB` E2E processing throughput/disk margins are inferred rather than directly observed.

### Technical Recommendations
1. **Tiny-Tail Partition Absorption Guard:** Add a small remainder threshold (e.g., if `duration % 600s <= 15s`, extend the preceding partition slightly within tolerance instead of creating a 2-frame `0.067s` Part 2 as observed when `min10_hi` landed at `600.07s`).
2. **Tight Turn Pacing:** For dense 10–25m English → Hindi dialogue (`38.9%–39.5%` within ±100ms), consider tightening translated prompt conciseness slightly or allowing safe inter-sentence pause borrowing so fewer consecutive turns experience `0.1–0.4s` overlaps.
3. **Production Deployment Hygiene:** Run multi-minute GPU jobs on AC power (avoiding Windows DC battery throttling) and monitor free disk space when storing multiple `> 200 MB` uploads + `dubbed_complete.mp4` deliverables.
