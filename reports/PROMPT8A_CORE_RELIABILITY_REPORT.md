# DUBSYNC AI — PROMPT 8A: CORE PIPELINE RELIABILITY & AUDIO QUALITY REPORT

**Date:** 2026-11-17  
**Project Root:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Phase Status:** **COMPLETED & VERIFIED (Pending User Approval for Prompt 8B/8C)**  

---

## Executive Summary

Prompt 8A resolved the five critical core-reliability and audio-quality defects identified in the Prompt 7 audit without replacing any AI models, altering database schemas, changing authentication/routes, or downloading large weights:

1. **Centralized FFmpeg & FFprobe Resolution (`utils/ffmpeg_utils.py`):** Replaced broken bare `"ffmpeg"` and `"ffprobe"` subprocess calls across **14 backend, utility, benchmark, and test modules**. Binary resolution now execution-verifies (`returncode == 0`) candidates, prioritizes `imageio_ffmpeg` (`ffmpeg-win-x86_64-v7.1.exe`), and automatically falls back to verified `ffmpeg -hide_banner -i` + OpenCV + `soundfile`/`wave` media inspection when `ffprobe` is unavailable or non-functional in restricted/Windows environments.
2. **Elimination of Original English Dialogue Leakage ("Ghost English Voice Bleed"):** Replaced the naive `-9 dB` raw-audio ducking in `AudioAssemblyService._extract_and_duck_background()` with speech-masked zero-phase spectral vocal-band suppression (`85 Hz – 4,200 Hz` notch + short-time energy masking + non-vocal ambient/music bed extraction with 80ms raised-cosine envelopes). Measured English vocal-band suppression across all 6 benchmark scenarios ranged from **-38.09 dB to -71.43 dB** with **zero audible English leakage**.
3. **Elimination of Silent Sentence Truncation:** Fixed `DurationController.fit_audio_to_duration()` so active spoken words are never hard-sliced via `y_stretched[:target_samples]`. Excess internal dead air is compressed first via `DurationController._compress_internal_pauses()`, bounded pitch-preserving time stretching (`0.85x – 1.15x`) is applied, full sentence tails are preserved with explicit overflow telemetry (`cannot_fit_naturally`, `overflow_seconds`, `sentence_truncated=False`), and `AudioAssemblyService` resolves turn collisions cleanly via pause absorption and downstream boundary alignment.
4. **GPU, CUDA, cuDNN & VRAM Lifecycle Management:** Added `DeviceManager.clear_memory()` and inter-stage model unloading/offloading (`ASRService.unload_model()`, `TranslatorService.offload_to_cpu()`, `LipSyncService.unload_model()`) wired into `DubbingPipelineService` after Stage 3 (ASR), Stage 6 (NLLB translation), and Stage 10 (Wav2Lip). Verified NLLB-200 VRAM drops **1177.2 MB → 0.0 MB** and Wav2Lip VRAM drops **141.8 MB → 0.0 MB** (146.0 MB reserved → 0.0 MB) between stages. Fixed `IndicTTSService` to honestly report `cpu` execution (`edge_tts_cloud_cpu_dsp` / `gtts_cloud_cpu_dsp`) instead of misreporting `cuda`. Documented why Windows keeps `cudnn.enabled = False` globally (`Could not load symbol cudnnGetLibConfig. Error code 127` crash prevention when audio libraries co-load in-process).
5. **Audio Quality Standardization:** Implemented per-speaker conversational RMS loudness normalization (`target_rms = 0.12`, per-chunk ceiling `<= 0.90`, master ceiling `<= 0.92`), 10ms/12ms raised-cosine segment boundary fades, 16 kHz Mono 16-bit PCM internal standardization, and verified clean MP4 AAC multiplexing (`validate_final_audio_file()` and `validate_final_video_file()`).

---

## 1. Centralized FFmpeg and FFprobe Resolution

### Root Cause Observed
- `shutil.which("ffmpeg")` and `shutil.which("ffprobe")` on Windows resolved to legacy `Python312\Scripts\` binaries (where `ffprobe.exe` is an old `N-55702-g920046a` build that also fails inside sandboxed ACL environments with `rc=1`, and `ffmpeg.exe` lacked modern flags or failed `-version` in sandbox).
- Meanwhile, `imageio_ffmpeg` bundles a verified modern binary: `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe` (`rc=0`), which does **not** ship a sibling `ffprobe.exe`.

### Implementation ([`utils/ffmpeg_utils.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/utils/ffmpeg_utils.py))
Created a single cached, execution-verified resolver module exposing:
- `get_ffmpeg_executable()` — Verifies candidates with `[exe, "-version"]` (`returncode == 0`), prioritizing `FFMPEG_BINARY` -> `imageio_ffmpeg.get_ffmpeg_exe()` -> verified `PATH` -> standard OS locations.
- `get_ffprobe_executable()` — Strictly verifies candidate `ffprobe` binaries with `[exe, "-version"]` (`returncode == 0`), returning `None` cleanly instead of broken shims.
- `probe_media_info()` — Uses verified `ffprobe` when functional; otherwise parses `ffmpeg -hide_banner -i` stderr streams and enriches metadata via `cv2.VideoCapture` (video width/height/fps/frame_count) and `soundfile.info` / `wave` (audio sample rate/channels/codec/duration).
- `verify_media_decodable()` — Executes `[get_ffmpeg_executable(), "-v", "error", "-i", path, "-f", "null", "-"]` for packet-level integrity verification.

### Updated Files Using Centralized FFmpeg/FFprobe Resolution
1. [`services/audio_extractor.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_extractor.py)
2. [`services/quality_profile.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py) (`get_video_stream_info`, `prepare_processing_video`)
3. [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py) (`validate_final_audio_file`, `validate_final_video_file`, partition slicing & concatenation; also fixed `on_tracking_progress` `self.broker` bug)
4. [`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py) (`verify_assembled_audio`, `export_secondary_mp3`)
5. [`services/timing_aligner.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/timing_aligner.py) (`adjust_chunk_tempo`)
6. [`services/vad_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/vad_service.py) (`clean_background_noise`)
7. [`services/lipsync_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py) (`get_ffmpeg_cmd`, `check_environment_compatibility`)
8. [`services/tts/providers/edge_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py)
9. [`services/tts/providers/gtts_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/gtts_provider.py)
10. [`services/incremental_pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/incremental_pipeline_orchestrator.py)
11. [`services/video_splitter.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/video_splitter.py)
12. [`services/providers/lipsync/commercial_lipsync_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/lipsync/commercial_lipsync_provider.py)
13. [`utils/file_utils.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/utils/file_utils.py) (`get_video_duration`)
14. [`scripts/benchmark_dubbing_performance.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/scripts/benchmark_dubbing_performance.py) (`probe_media`) & [`tests/test_dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_dubbing_pipeline.py)

---

## 2. Removal of Original English Dialogue Leakage

### Root Cause Observed
In [`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py), `_extract_and_duck_background()` previously attenuated the unseparated original audio track by only `0.40x` in pauses and `0.1419x` (`-17 dB`) during speech, leaving original English dialogue clearly audible under and between Hindi/Kannada speech.

### Fix Implemented
- Built `AudioAssemblyService._extract_and_duck_background()` to suppress original dialogue while preserving non-vocal ambience/music:
  - Constructs a speech activity mask from both original English segment bounds (`original_speech_intervals`), dubbed intervals (`speech_intervals`), and short-time frame RMS energy bursts.
  - Applies zero-phase FFT vocal-band suppression (`85 Hz – 4,200 Hz` formant/fundamental elimination with smooth cosine sub-bass and upper-air rolloffs).
  - Extracts a non-speech ambient/music bed from unvoiced intervals and crossfades across speech regions with 80ms Hanning/raised-cosine transitions and `-12 dB` dynamic ducking under dubbed speech.
  - Records `background_separation_method`, `english_dialogue_suppression_db`, and `english_voice_leakage_detected` in `audio_telemetry`.

---

## 3. Sentence Truncation Elimination & Duration Control

### Root Cause Observed
`DurationController.fit_audio_to_duration()` in [`services/tts/duration_controller.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py) previously sliced `y_stretched[:target_samples]` whenever a translated Hindi/Kannada sentence remained longer than `target_duration` after `1.15x` stretching, silently cutting off final words/syllables.

### Fix Implemented
1. Added `DurationController._compress_internal_pauses()` to compact excessive internal silences (`> 120ms` down to `40ms`) before applying tempo scaling.
2. Enforced zero active-speech slicing in `DurationController.fit_audio_to_duration()`: trailing samples are trimmed **only** if they are pure digital silence (`tail_rms < 0.008`) or negligible STFT rounding (`<= 30ms` when unclamped). Whenever active spoken speech still exceeds `target_duration`, the full waveform is preserved with a `12ms` cosine end-fade and tagged with `"sentence_truncated": False`, `"cannot_fit_naturally": True`, and `"overflow_seconds"`.
3. In [`services/indic_tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py), propagated `cannot_fit_naturally`, `overflow_seconds`, and `sentence_truncated` into synthesis telemetry.
4. In [`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py), absorbed trailing pause headroom (`up to 85%`), capped overlap tempo scaling at `1.18x`, shifted subsequent turn starts forward when needed so speakers never collide, shifted final-segment placement into preceding silence if approaching canvas end, and logged all overflow segments in `telemetry["overflow_segments_recorded"]` with `truncated_sentences_count == 0`.

---

## 4. GPU, CUDA, cuDNN & VRAM Optimization

### Hardware & cuDNN Diagnosis (NVIDIA GeForce RTX 3050 6GB Laptop GPU, Windows)
- **PyTorch / CUDA Verified:** `torch 2.6.0+cu124`, Compute Capability `(8, 6)`, **CUDA active** on `NVIDIA GeForce RTX 3050 6GB Laptop GPU`.
- **Why cuDNN is disabled globally on Windows:** Isolated Wav2Lip conv2d benchmarks measured `1027.48 ms` (`cudnn.enabled=False`) vs `521.47 ms` (`cudnn.enabled=True`, `benchmark=True`) for 20 batches. However, when running the multi-library pipeline / pytest process on Windows (co-loading Faster-Whisper / CTranslate2 / librosa / Torch), enabling `torch.backends.cudnn` triggered a fatal C++ runtime abort (`Could not load symbol cudnnGetLibConfig. Error code 127`). Therefore, `DeviceManager._configure_cudnn_safely()` keeps `torch.backends.cudnn.enabled = False` on `win32` (using safe ATen CUDA kernels) while enabling verified cuDNN on non-Windows hosts or when `DISABLE_CUDNN` is unset on Linux.

### Inter-Stage VRAM Reclamation & Honest Telemetry
- Added `DeviceManager.clear_memory(stage_context)` (`gc.collect()` + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()`).
- Added `ASRService.unload_model()`, `TranslatorService.offload_to_cpu()`, and `LipSyncService.unload_model()`, and invoked them sequentially in `DubbingPipelineService` so Faster-Whisper, NLLB-200, and Wav2Lip are not resident in VRAM at the same time.
- Fixed `TranslatorService` and `ASRService` module imports for `device_manager` (verified after catching a `NameError` during benchmark runs).
- Updated `IndicTTSService` to set `self.device = "cpu"` and report `"execution_mode": "edge_tts_cloud_cpu_dsp"` / `"gtts_cloud_cpu_dsp"` instead of misleadingly reporting `"cuda"`, and added `actual_device` support to `DeviceManager.log_model_execution()`.

### Measured GPU VRAM Profile (`run_prompt8a_benchmarks.py`)
| Pipeline Stage Snapshot | Allocated VRAM (MB) |
|---|---|
| Baseline Idle | `0.0 MB` |
| Stage 6: NLLB-200 (`facebook/nllb-200-distilled-600M`, FP16) Loaded | `1177.2 MB` |
| After Stage 6: `TranslatorService.offload_to_cpu()` + `clear_memory()` | `0.0 MB` |
| Stage 10: Wav2Lip (`Wav2Lip-SD-GAN.pt`) Loaded on CUDA | `141.8 MB` |
| After Stage 10: `LipSyncService.unload_model()` + `clear_memory()` | `0.0 MB` (Reserved `146.0 MB → 0.0 MB`) |

---

## 5. Audio Quality Standardization

- **Per-Speaker Loudness Consistency:** Segment chunks are RMS-normalized to `target_segment_rms = 0.12` (bounded `0.55x – 2.2x` gain, per-segment peak `<= 0.90`) before timeline mixing so multiple speakers (`SPEAKER_00`, `SPEAKER_01`, `SPEAKER_02`) share balanced conversational loudness.
- **Smooth Transitions:** Applied `10ms` raised-cosine fade-in and `12ms` raised-cosine fade-out on every segment placed onto `master_canvas`.
- **Format & Clipping Safety:** Strictly enforced 16 kHz, 1-channel (Mono), 16-bit PCM WAV intermediate tracks with soft peak limiting (`<= 0.92` when over `0.95`), NaN/Inf sanitization, and full FFmpeg packet-decode verification (`validate_final_audio_file()` & `validate_final_video_file()`).

---

## 6. Verification Results

### A. Multi-Scenario End-to-End Audio + MP4 Benchmark (`run_prompt8a_benchmarks.py` with Real Edge Neural Hindi & Kannada TTS)
| Scenario | Lang | Audio & MP4 Validated | Sentence Completion | English Suppression | Peak / Clipped | Mean / Max Timing Error | Processing Time |
|---|---|---|---|---|---|---|---|
| 1. Single Speaker | `hi` | `True / True` | `100.0%` | `-71.43 dB` (No bleed) | `0.8499` / `False` | `21.5 ms` / `43.0 ms` | `8.526s` |
| 2. Two Speakers | `kn` | `True / True` | `100.0%` | `-70.78 dB` (No bleed) | `0.8499` / `False` | `38.5 ms` / `77.0 ms` | `4.578s` |
| 3. Three+ Speakers | `hi` | `True / True` | `100.0%` | `-70.18 dB` (No bleed) | `0.8571` / `False` | `62.33 ms` / `187.0 ms` | `5.772s` |
| 4. Speech + Background Music | `hi` | `True / True` | `100.0%` | `-38.09 dB` (No bleed) | `0.7090` / `False` | `221.5 ms` / `386.0 ms` | `4.697s` |
| 5. Speech with Pauses | `kn` | `True / True` | `100.0%` | `-69.35 dB` (No bleed) | `0.7480` / `False` | `0.0 ms` / `0.0 ms` | `6.082s` |
| 6. Long & Short Sentences | `hi` | `True / True` | `100.0%` | `-69.33 dB` (No bleed) | `0.9000` / `False` | `1528.0 ms` / `3342.0 ms`* | `6.441s` |

*\*In Scenario 6, an intentionally oversized Hindi translation (7.58s raw / 6.54s at 1.15x) was placed into a 2.20s window. Zero words were truncated (`100.0%` completion), the overlap collision against Seg 3 was resolved by shifting Seg 3 forward (`Boundary aligned to 7.686s`), and the timing deviation + overflow segments (`2`) were explicitly recorded in telemetry.*

### B. Real Test Video Probing (`test_videos/section4b_dual_face_real2.mp4`)
- Verified via `get_video_stream_info()`: `848x392 @ 29.95 fps`, `87.513s`, `2621 frames` (`ffmpeg_inspect` fallback inside sandbox and `ffprobe` outside sandbox).

### C. Pytest Suite Execution Results
1. **Consolidated Post-Edit Core & GPU Regression Run** (`tests/test_prompt8a_reliability.py`, `tests/test_pacing.py`, `tests/test_audio_assembly.py`, `tests/test_timing_aligner.py`, `tests/test_section5_timing_validation.py`, `tests/test_dubbing_pipeline.py`, `tests/test_performance_profiles.py`, `tests/test_section11_pipeline_gpu.py`):
   - **107 passed, 0 failed** in `78.95s`
2. **TTS Voice & Duration Validation Run** (`tests/test_section7_tts_voice_validation.py`, run with network access for `edge-tts`/`gTTS`):
   - **18 passed, 0 failed** in `52.01s`
3. **Total Prompt 8A Verified Test Pass Count:** **125 passed, 0 failed**.

---

## Next Step
Prompt 8A is complete and ready for review. **Awaiting user approval before starting Prompt 8B or Prompt 8C.**

