# PROMPT 5.1 – TINY-TAIL VIDEO SEGMENTATION FIX REPORT

**Project:** DubSync AI (`C:\Users\User\OneDrive\Desktop\projects\DubSync AI`)  
**Hardware / Environment:** Windows 11, Python 3.12.9, PyTorch CUDA 12.4 (`cuDNN 90100`), NVIDIA GeForce RTX 3050 6GB Laptop GPU, Battery power during live validation (`68%` -> `61%`, `power_plugged=False`), Free Disk `15.55 GB` -> `15.63 GB`  
**Prior Report Referenced:** [reports/PROMPT5_LONG_VIDEO_VALIDATION_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT5_LONG_VIDEO_VALIDATION_REPORT.md)  
**Validation Artifacts / Backups:**
- Backups saved prior to editing: `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\prompt5_1_backups\` (`services/global_timeline_service.py` — `17,176` bytes; `tests/test_long_video_segmentation.py` — `8,839` bytes)
- Live validation script & JSON telemetry: `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\run_prompt5_1_validation.py`, `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\prompt5_1_validation_results.json`

---

## 1. Identified Cause

In [reports/PROMPT5_LONG_VIDEO_VALIDATION_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT5_LONG_VIDEO_VALIDATION_REPORT.md), the live 10-minute Hindi validation (`min10_hi`, `task-2892`, input duration `600.07s`) split into **2 segments**:
- Part 1: `0.00s -> 600.00s` (`26,142,397` bytes)
- Part 2: `600.00s -> 600.07s` (`0.067s` / ~2 frames, `15,536` bytes)

This happened in [services/global_timeline_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py) inside `GlobalTimelineService.compute_partitions()`:
1. Partitioning used `SEGMENT_CHUNK_DURATION = 600.0` without a minimum trailing-segment threshold. Any video slightly above a `600.0s` boundary (such as `600.07s`) triggered a strict split at `600.0s` and emitted a sub-second trailing partition.
2. In addition, forward pause snapping on an internal boundary could advance a cut toward the end of the timeline without reserving a minimum tail duration, leaving a short trailing segment.

---

## 2. Exact Changes Made

### 2.1 Partitioning & Trailing-Segment Absorption — `services/global_timeline_service.py` (`lines 92–94`, `166–280`)
- Added module constant:
  - `MIN_TRAILING_SEGMENT_SECONDS = 15.0` (alongside `SEGMENT_CHUNK_DURATION = 600.0`, while keeping `utils/validators.py` limits unchanged: `MAX_VIDEO_DURATION_SECONDS = 1500.0`, `SEGMENT_THRESHOLD_SECONDS = 600.0`).
- Updated `GlobalTimelineService.compute_partitions(total_duration_seconds, speech_segments=None, boundary_window_sec=15.0, min_trailing_seconds=None)`:
  1. **Nominal tiny-tail absorption:** When `total_duration_seconds` slightly exceeds a `600.0s` boundary by at most `eff_min_trailing` (`15.0s` default) — specifically `600.0 < rounded_dur <= 615.0` (1 partition) and `1200.0 < rounded_dur <= 1215.0` (2 partitions) — the tiny trailing tail is absorbed into the preceding partition so its `end` extends to the exact rounded source duration (`e.g. 600.07s`) without dropping frames, speech, or audio.
  2. **Audit metadata on absorbed partition:** Recorded `boundary_adjusted=True`, `boundary_adjustment_seconds=round(e_t - absorbed_tail_nom_end, 3)`, and `boundary_adjustment_reason="tiny_trailing_segment_absorbed"`.
  3. **Forward-snap tail guard & post-snap defense-in-depth:** Constrained the final cut window's upper bound (`max_b = max(min_b + 0.01, rounded_dur - max(1.0, eff_min_trailing))`) so forward snapping onto a pause cannot create a `< 15s` trailing sliver, plus a post-snap absorption check if any trailing segment ends up at or below `eff_min_trailing`.
  4. **Strict ordering & duration continuity:** Preserved exact `[0.0 ... total_duration]` timeline coverage, contiguous non-overlapping `[start, end]` bounds, and original single-part behavior (`boundary_adjustment_reason="single_part_complete"`) for inputs `<= 600.0s`.

### 2.2 Segmentation Unit Tests — `tests/test_long_video_segmentation.py` (`lines 244–309`)
Added 4 regression tests covering the new behavior:
- `test_tiny_trailing_segment_absorbed_above_10_minutes`
- `test_tiny_trailing_segment_absorbed_above_20_minutes`
- `test_trailing_segment_beyond_threshold_and_forward_snap_guard`
- `test_boundary_sweep_chronological_continuity`

---

## 3. Automated Test Results (After Final Edits)

### 3.1 Segmentation, Timing Alignment, Audio Assembly, Pacing, Speaker, GPU & Prompt 8C Suites
Executed offline in Standard Sandbox (`task-2981`, 11 test files, `132` collected items):
- **Summary:** **131 passed, 1 failed, 30 warnings in `88.51s`**
- **All-passing suites:**
  - `tests/test_long_video_segmentation.py` (`15/15` passed, including the 4 new Prompt 5.1 tests)
  - `tests/test_prompt8c_lipsync_gpu_segmentation.py` (`8/8` passed)
  - `tests/test_production_readiness_providers.py` (`11/11` passed)
  - `tests/test_prompt4_gpu_optimization.py` (`6/6` passed)
  - `tests/test_global_speaker.py` (passed)
  - `tests/test_timing_aligner.py` (passed)
  - `tests/test_pacing.py` (passed)
  - `tests/test_audio_assembly.py` (passed)
  - `tests/test_section5_timing_validation.py` (passed)
  - `tests/test_section8_end_to_end_validation.py` (passed)
- **Single failure (pre-existing unrelated conflict):**
  - `tests/test_face_aware_lipsync_upgrade.py::VisualSpeakerTrackingTestCase::test_multi_face_detection_in_frame` (`lines 57–66`) failed with `AssertionError: 0 not greater than or equal to 1` on a blank zeroed frame (`frame = np.zeros((480, 640, 3), dtype=np.uint8)`). Prompt 8C intentionally disabled fake fallback face bounding boxes on blank/slide frames (verified by `test_prompt8c_lipsync_gpu_segmentation.py::test_01_no_fake_face_bbox_on_slides_and_blank_frames PASSED`). Left untouched as outside Prompt 5.1 scope.

### 3.2 TTS and Translation Test Suites
- **Sandboxed offline run (`task-2987`):** `19 passed, 2 failed` (`tests/test_translation.py` `9/9` passed; 2 live cloud TTS synthesis tests failed offline due to blocked outbound network).
- **Unsandboxed online run (`task-2995`):** **21 passed, 1 warning in `37.13s`** (`tests/test_tts.py` `12/12` passed + `tests/test_translation.py` `9/9` passed).

---

## 4. Live E2E Validation & 10-Minute Before/After Comparison

An earlier sandboxed E2E launch (`task-3001`) prepared `temp/prompt5_1_inputs/real_10m_600_07s.mp4` (`uploads/youtube_ffc7eeddf121.mp4` trimmed with FFmpeg `-c copy -t 600` to exact `600.07s` duration at `29.97` fps) and aborted on the expected offline DNS block (`ABORTING_OFFLINE_SANDBOX_NETWORK_BLOCK`). Re-running online outside the sandbox (`task-3009`) on the live non-`TESTING` Flask application succeeded across all three cases:

### 4.1 Prompt 5.1 Live E2E Summary

| Case | Job ID | Target | Profile | Input Dur | Seg Count (`is_segmented`) | Manifest Adjustment Reason | Out Dur / Frames / FPS | Audio Verified | Video Decode / AV Drift | Wall Time | Peak PyTorch VRAM (`smi`) | HTTP `/download` & `/part/1` |
|---|---|---|---|---:|---|---|---:|---|---|---|---|---|
| `short_24s_hi` | `a8e12cc7-6355-4423-ab18-f77538422c6d` | `hi` | `standard` | `24.0s` | `1` (`False`) | `single_part_complete` (`0.0s`) | `23.967s` / `730` / `30.46` | `True` (`24.0s`) | `True` / `0.012s` | `54.09s` | `1371.0 MB` (`2184 MB`) | `200` / `200` (`2,181,832 B`) |
| `short_24s_kn` | `4cf9387d-15cc-4253-bc57-de68ae897170` | `kn` | `standard` | `24.0s` | `1` (`False`) | `single_part_complete` (`0.0s`) | `23.967s` / `730` / `30.46` | `True` (`24.0s`) | `True` / `0.012s` | `33.07s` | `1369.1 MB` (`2193 MB`) | `200` / `200` (`2,177,866 B`) |
| `min10_hi_tiny_tail` | `55f1de3d-7d64-4617-a268-8cda4266cc5e` | `hi` | `fast` | `600.07s` | `1` (`False`) | `tiny_trailing_segment_absorbed` (`+0.07s`) | `600.067s` / `9001` / `15.0` | `True` (`600.07s`) | `True` / `0.019s` | `211.58s` | `1697.7 MB` (`2560 MB`) | `200` / `200` (`26,672,760 B`) |

- **Preservation of speech & timing:**
  - `short_24s_hi`: `6` ASR segments -> `13` translated -> `13` TTS segments (`timing_mae_ms=623.0`, `timing_overlaps=7`, `pacing_pct_within_100ms=38.46%`), `sync_type=lip_synchronized`, `is_fallback=False`.
  - `short_24s_kn`: `6` ASR segments -> `13` translated -> `13` TTS segments (`timing_mae_ms=444.0`, `timing_overlaps=7`, `pacing_pct_within_100ms=53.85%`), `sync_type=lip_synchronized`, `is_fallback=False`.
  - `min10_hi_tiny_tail`: `138` ASR segments -> `149` translated -> `149` TTS segments (`timing_mae_ms=293.0`, `timing_overlaps=27`, `pacing_pct_within_100ms=38.93%`), `sync_type=lip_synchronized`, `is_fallback=False`, `cudnn_enabled_during_run=True`.
- **Database & Logging Verification:**
  - Verified `database/dubsync.db` (`dubbing_jobs` table): all 3 jobs recorded `status=COMPLETED`, `segment_count=1`, `is_segmented=0`.
  - Verified `logs/dubsync.log`: `27` log entries persisted for Job `55f1de3d-7d64-4617-a268-8cda4266cc5e`, ending cleanly at `successfully reached COMPLETED in 211.05s`.
- **Cleanup note:** After verifying audio/video validity, `manifest.json`, `verify_media_decodable`, and HTTP `200` downloads for `min10_hi_tiny_tail`, `run_prompt5_1_validation.py` removed the 10-minute upload, output, and temp job artifacts (`temp/prompt5_1_inputs` also removed) to preserve disk space (`15.55 GB` -> `15.63 GB` free). Outputs for `short_24s_hi` and `short_24s_kn` remain under `outputs/`.

### 4.2 Before vs. After Comparison on `600.07s` Hindi Input (`fast` profile)

| Metric | Before (Prompt 5 `min10_hi`, `task-2892`) | After (Prompt 5.1 `min10_hi_tiny_tail`, `task-3009`) |
|---|---|---|
| Input Duration | `600.07s` | `600.07s` |
| Output Segment Count | **2 parts** | **1 part** (`is_segmented=False`) |
| Part Boundaries | Part 1 `0.00 -> 600.00s` (`26,142,397 B`), Part 2 `600.00 -> 600.07s` (`0.067s`, `15,536 B`) | Part 1 `0.00 -> 600.07s` (`26,672,760 B`, `nominal_end=600.0`, `boundary_adjustment_seconds=+0.07s`) |
| Tiny-Tail Handling | Emitted 2-frame `0.067s` Part 2 | `tiny_trailing_segment_absorbed` |
| Final Decoded Video Duration | `600.089s` | `600.067s` (`9001` frames at `15.00 fps`, `640x360`, exact `600.07s` match) |
| Final Audio Verification | Passed (`600.07s`) | Passed (`600.07s`, `+0.0ms` error) |
| Total Pipeline Wall Time | `210.65s` | `211.58s` |

---

## 5. GPU & CPU Resource Observations

- **CUDA & cuDNN:** Active throughout all 3 live runs (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, CUDA `12.4`, `cuDNN 90100`, `cudnn_enabled_during_run=True`).
- **Peak VRAM / CPU / RAM during `min10_hi_tiny_tail` (`192` samples):**
  - Peak PyTorch VRAM: `1697.7 MB` (well below 6 GB limit)
  - Peak `nvidia-smi` VRAM: `2560 MB`
  - GPU utilization: `15.1%` average, `82%` max (not forced to 100%); max GPU temperature `56°C`
  - CPU utilization: `30.5%` average; Peak process RSS: `4854.2 MB`
  - Key stage durations (`min10_hi_tiny_tail`): `validation=34.857s`, `transcribing=6.239s`, `translating=8.264s`, `generating_speech=62.390s`, `aligning_audio=16.597s`, `lip_sync=48.295s` (`9001` frames, batch size `32`), `finalizing=1.338s`.
- **VRAM cleanup verified in logs:** Wav2Lip model offload post Stage 10 dropped reserved PyTorch VRAM from `644.0 MB` -> `20.0 MB` (`Allocated 8.1 MB`), keeping CPU fallback intact and memory bounded.

---

## 6. Remaining Limitations

1. **Absorbed Single-Part Duration Ceiling (`<= 615.0s`):** Absorbing up to `MIN_TRAILING_SEGMENT_SECONDS = 15.0s` means a single partition can process up to `615.0s` (`10m 15s`) instead of `600.0s` (`10m 00s`). While well within the RTX 3050 6GB VRAM budget on tested inputs (`1697.7 MB` peak PyTorch VRAM at `600.07s`), very high-resolution or longer absorbed `<= 615s` clips still rely on quality-profile downscaling (`standard`/`fast`).
2. **Pre-existing Legacy Unit Test Conflict:** `tests/test_face_aware_lipsync_upgrade.py::VisualSpeakerTrackingTestCase::test_multi_face_detection_in_frame` continues to assert `>= 1` face detection on an all-zero synthetic black frame, conflicting with Prompt 8C's deliberate fix eliminating fabricated face boxes on blank frames.
3. **Host Battery Power During Live Testing:** Prompt 5.1 E2E validation ran on battery (`68% -> 61%`), which slightly throttles mobile CPU/GPU boost compared to AC wall power while still finishing `600.07s` in `211.58s`.
