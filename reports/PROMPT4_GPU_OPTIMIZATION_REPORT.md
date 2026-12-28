# PROMPT 4 – DUBSYNC AI GPU OPTIMIZATION AND PIPELINE SPEED IMPROVEMENT REPORT

**Project:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Date:** 2026-11-26  
**Prerequisite Reports Reviewed:**
- [reports/PROMPT1_PROJECT_AUDIT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT1_PROJECT_AUDIT.md)
- [reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT2_PIPELINE_RELIABILITY_REPORT.md)
- [reports/PROMPT3_UPLOAD_LIMIT_REPORT.md](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/reports/PROMPT3_UPLOAD_LIMIT_REPORT.md)

---

## 1. Executive Summary & Detected Hardware / Software Environment

All targeted GPU, neural inference, and pipeline concurrency optimizations for **DubSync AI** were audited, implemented, and benchmarked on the target Windows 11 laptop without modifying the database schema, 1 GB upload limit, 25-minute (`1500s`) video duration limit, website UI, or CPU fallback safety.

### Probed Hardware & Runtime Stack
| Component | Detected Value |
|---|---|
| Operating System | `Windows-11-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (8 physical / 12 logical cores) |
| System RAM | `15.71 GB` total (`6.67 GB` available at idle probe; `8.26 GB` available at DC probe) |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6144 MiB` VRAM, Compute Capability `(8, 6)`, Driver `591.74`) |
| Python | `3.12.9` |
| PyTorch / CUDA / cuDNN | PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `90100` (`9.1.0`) |
| ASR / NLP Stack | CTranslate2 `4.8.2`, Faster-Whisper `1.2.1` (`BatchedInferencePipeline` available), Transformers `5.17.0` |
| Video / Vision Stack | OpenCV `5.0.0` (`CV2_CUDA: 0`, CPU YuNet ONNX), FFmpeg `imageio-ffmpeg v7.1` (`h264_nvenc` present) |

### Key Verified Gains (Controlled Same-Power-State A/B & AC-to-AC End-to-End Runs)
- **AC-to-AC 3-Video End-to-End Speedups (`prompt4_bench_baseline.json` vs `prompt4_bench_optimized_ac.json`):**
  - **24s English → Hindi (`hi_24s`):** `59.33s` → **`56.69s`** (`-4.5%`; `transcribing` `7.46s -> 6.58s`, `generating_speech` `17.46s -> 12.98s`).
  - **24s English → Kannada (`kn_24s`):** `39.91s` → **`37.45s`** (`-6.2%`; `generating_speech` `13.20s -> 8.26s`, `lip_sync` `7.12s -> 6.28s`).
  - **52.46s Dual-Face English → Hindi (`hi_52s_dual`):** `56.60s` → **`40.50s`** (**`-28.4%` / 1.40x faster**, sub-realtime for a 52.46s video; `transcribing` `2.90s -> 2.41s`, `generating_speech` `26.95s -> 6.49s` (**4.15x faster**), `lip_sync` `8.05s -> 7.50s`).
  - **Combined 3-Video Batch:** `155.84s` → **`134.64s`** (`-13.6%`), all finishing `COMPLETED` with `cudnn_enabled_during_run=True`, `decode_test_passed=True`, and `download_http_status=200`.
- **cuDNN Restored Safely:** Resolved silent cuDNN disablement (`cudnn_enabled: False -> True`) via DLL search path setup and live `Conv2d`/`ConvTranspose2d` FP16 verification in [services/device_manager.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/device_manager.py).
- **Wav2Lip Neural Inference (`384` frames, same DC state):** `5.714s` (`cuDNN OFF, batch=12`, peak `280.7 MB`) → **`1.478s`** (`cuDNN ON, batch=32`, peak `411.6 MB`) = **3.87x faster (-74.1%)**.
- **Full `LipSyncService.generate_lipsync()` (`5s` / `165` frames, same DC state):** `29.125s` (`cuDNN OFF, batch=12`, peak `279.2 MB`) → **`18.192s`** (`cuDNN ON, batch=32`, peak `411.8 MB`) = **1.60x faster (-37.5%)**, aided by removing per-batch Windows WDDM `.pin_memory()` calls (`7.894s -> 2.799s` across variable batches).
- **NLLB-200 Translation (`12` dialogue segments, same DC state):**
  - Hindi (`hi`): `16.221s` sequential → **`2.910s`** length-sorted deduplicated batching (`batch=16`) = **5.57x faster** (`1309.3 MB` VRAM).
  - Kannada (`kn`): `20.061s` sequential → **`3.679s`** length-sorted deduplicated batching (`batch=16`) = **5.45x faster** (`1313.3 MB` VRAM).
- **Parallel Cloud TTS (`TTS_CONCURRENCY=4` on AC power):** `hi_24s` `17.46s -> 12.98s` (`-25.7%`), `kn_24s` `13.20s -> 8.26s` (`-37.4%`), `hi_52s_dual` `26.95s -> 6.49s` (**`-75.9%` / 4.15x faster**).

---

## 2. Stage-by-Stage Execution Audit (GPU vs CPU vs Cloud Services)

| Pipeline Stage | Module / Service | Actual Compute Hardware | Telemetry Honesty Status |
|---|---|---|---|
| Validation & Quality Scaling | Upload / `QualityProfileManager` / FFmpeg | CPU + Disk I/O (`ffprobe` / `ffmpeg`) | CPU / I/O |
| Audio Extraction | `AudioExtractorService` (`ffmpeg`) | CPU (`16kHz` mono PCM WAV) | CPU DSP |
| Speech Recognition (ASR) | [services/asr_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py) (`Faster-Whisper base`) | **NVIDIA GPU** (CTranslate2 CUDA FP16) | CUDA GPU |
| Speaker Diarization & Gender Profiling | `PyAnnote` / `librosa` heuristics / `SpeakerClassifierService` | CPU (`librosa` / numpy DSP) | Honest `dsp_execution=cpu` |
| Visual Speaker Face Tracking | [services/visual_speaker_tracking_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py) | CPU (OpenCV `5.0.0` `CV2_CUDA=0` YuNet ONNX) | CPU Vision |
| Neural Translation | [services/translator_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py) (`NLLB-200-distilled-600M`) | **NVIDIA GPU** (PyTorch FP16 `cuda:0`) | CUDA GPU |
| Speech Synthesis (Hindi / Kannada TTS) | [services/indic_tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py) & [services/tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py) | **Cloud Network API** (EdgeTTS / gTTS) + **CPU DSP** | Honest `device="cloud"`, `gpu_accelerated=False` |
| Duration Stretching & Audio Assembly | [services/tts/duration_controller.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py) & [services/audio_assembly_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py) | CPU (`librosa` / `numpy` / `soundfile`) | CPU DSP |
| Lip Synchronization | [services/lipsync_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py) (`Wav2Lip-SD-GAN.pt`) | **NVIDIA GPU** (PyTorch FP16 autocast + cuDNN) + CPU blending/YuNet | CUDA GPU + CPU blend |
| Final Muxing & Validation | `FFmpegRawVideoWriter` + `verify_media_decodable` | CPU (`libx264` pipe mux / `ffmpeg`) | CPU Encode |

---

## 3. CUDA & cuDNN Root-Cause Analysis & Safe Enablement

### Root Cause
Prior Windows compatibility guards unconditionally set `torch.backends.cudnn.enabled = False`, leaving baseline `Wav2Lip` runs executing slower unoptimized fallback kernels (`cudnn_enabled_during_run: false` across all 3 baseline runs). Additionally, importing `faster_whisper` before `torch` without registering `torch/lib` DLL paths triggered `Library cublas64_12.dll is not found or cannot be loaded`.

### Fix Applied ([services/device_manager.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/device_manager.py))
- Added `DeviceManager.ensure_cuda_dll_paths()` via `os.add_dll_directory()` / `PATH` setup so CUDA/cuDNN DLLs resolve regardless of import order.
- Implemented `DeviceManager._configure_cudnn_safely()` running a live FP16 `Conv2d` + `ConvTranspose2d` probe mirroring Wav2Lip's decoder before setting `torch.backends.cudnn.enabled = True` (`cudnn 90100`).
- Initially tested `torch.backends.cudnn.benchmark = True`, then changed to **`torch.backends.cudnn.benchmark = False`** (keeping `cudnn.enabled = True` and `allow_tf32 = True`) after discovering that Wav2Lip filters silent frames per batch, causing variable batch sizes (`B` in `1..32`) that triggered repetitive cuDNN autotuning overhead on newly seen tensor shapes.
- Preserved clean override via `DISABLE_CUDNN=true` and automatic ATen CUDA/CPU fallback if cuDNN ever raises a runtime error.
- Updated superseded assertion in [tests/test_prompt8a_reliability.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8a_reliability.py) (`test_04_gpu_vram_management_and_honest_telemetry`) to assert `torch.backends.cudnn.enabled` matches `DeviceManager`'s verified cuDNN probe state rather than hardcoded `False`.

---

## 4. Faster-Whisper Optimization ([services/asr_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py))

- **Beam Size Accuracy Check (`task-2439`):** Measured Faster-Whisper `base` on the 24s English video:
  - `beam_size=3`: introduced word hallucination (`"Oh, I said, we shot."`).
  - **`beam_size=5` preserved:** preserved exact 97 words (`float16_std_b5: 1.312s / 7 segs`, `float16_batched16_b5: 0.578s / 1 seg`). Kept `WHISPER_BEAM_SIZE=5`.
- **Model Caching & Warm Retention:** Added thread-safe `_MODEL_CACHE` and `WHISPER_KEEP_WARM=true` retention across jobs when free VRAM permits (`ASR_COLD: 14.677s` -> `ASR_WARM: 12.844s` under DC throttling, eliminating model reload delay).
- **Length-Gated Batched Inference:** Initially enabled `BatchedInferencePipeline(batch_size=16)` unconditionally, which added Silero VAD startup overhead and over-fragmented `<60s` clips (creating 4.215s assembly overlap). Gated `BatchedInferencePipeline` to audio `>= 60.0s` (probed via `wave` / `soundfile` in <1ms) so `<60s` clips use fast sequential `model.transcribe(..., beam_size=5)` while `>=60s` long videos use `BatchedInferencePipeline`. Retained `_split_long_segment_by_words()` for long segments (`>8.0s`).

---

## 5. NLLB-200 Translation Optimization ([services/translator_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py))

- Enabled `use_fast=True` tokenizer loading, `dtype=torch.float16` (`cuda`), `non_blocking=True` tensor transfers, `use_cache=True`, and dynamic per-batch `max_new_tokens` bounded to source length.
- Implemented **length-sorted deduplicated batching** (`batch_size=16`, sorted descending by character length over `dict.fromkeys()` unique strings, then re-mapped back to exact original segment IDs and order).
- **Controlled Same-Power-State A/B Results (`task-2732`, 12 segments):**
  - **Hindi (`hi`):** `16.221s` (`1196.6 MB`) → **`2.910s`** (`1309.3 MB`) = **5.57x speedup**
  - **Kannada (`kn`):** `20.061s` (`1197.0 MB`) → **`3.679s`** (`1313.3 MB`) = **5.45x speedup**

---

## 6. Wav2Lip & Video Rendering Optimization ([services/lipsync_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py))

### Batch-Size Sweep on RTX 3050 6 GB (`128` frames, warmup complete, `task-2428`)
| Batch Size | Elapsed Time | Throughput | Peak VRAM |
|---|---|---|---|
| `12` (old default) | `0.214s` | `598.3 fps` | `346.4 MB` |
| `16` | `0.203s` | `629.2 fps` | `386.5 MB` |
| **`32` (new default / Standard & Fast)** | `0.186s` | `689.2 fps` | `552.5 MB` |
| **`48` (new High profile)** | `0.141s` | `904.9 fps` | `717.3 MB` |
| `64` | `0.182s` | `702.1 fps` | `688.5 MB` |
| `96` | `0.136s` | `940.4 fps` | `919.0 MB` |

Configured `WAV2LIP_BATCH_SIZE=32`, `FAST_WAV2LIP_BATCH_SIZE=32`, `STANDARD_WAV2LIP_BATCH_SIZE=32`, and `HIGH_WAV2LIP_BATCH_SIZE=48` in [.env](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env), [config.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py), and [services/quality_profile.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py), guarded by `_resolve_adaptive_batch_size()`.

### Key Fixes & Measurements
- **cuDNN Enablement + ATen Fallback:** Eliminated cuDNN OFF penalty (`384` frames in `task-2700`: `5.714s -> 1.478s` = **3.87x speedup**, `280.7 MB -> 411.6 MB` VRAM) and `task-2418` (`1.53s` cuDNN OFF @ `6555.3 MB` peak memory pressure vs `0.462s` steady cuDNN ON @ `552.8 MB`).
- **Windows WDDM `.pin_memory()` Regression Fix (`task-2596`):** Live variable-batch profiling showed per-batch `.pin_memory().to(device, non_blocking=True)` caused expensive WDDM host-page-lock allocations (`7.894s`), whereas direct `.to(self.device)` completed in **`2.799s` (2.82x faster)**. Removed per-batch `.pin_memory()`.
- **Model Caching + Single-Pass Mux:** Added `_MODEL_CACHE` offload/restore across CPU/GPU, suppressed PyTorch TorchScript load warnings safely, and integrated `FFmpegRawVideoWriter` single-pass H.264/AAC pipe muxing for even-dimension MP4s.
- **NVENC Micro-Benchmark Decision (`task-2439`):** Probed `h264_nvenc` (`1.649s`) vs `libx264 -preset veryfast` (`1.223s`) on `848x392` `24s` frames. Because NVENC hardware encoder session initialization exceeds encode time on short/medium clips while competing for GPU driver context, `libx264` was preserved as primary encoder.

---

## 7. TTS & Duration Controller Optimization

- **Parallel Cloud Synthesis ([services/tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py), [services/indic_tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py)):**
  - Added bounded `ThreadPoolExecutor(max_workers=TTS_CONCURRENCY=4)` for cloud segment synthesis while reassembling outputs in strict `segment_id` order.
  - Added thread-safe `_RAW_SYNTH_CACHE` deduplicating repeated phrases.
  - Corrected telemetry to honestly report `device="cloud"`, `actual_inference_device="cpu"`, `gpu_accelerated=False`.
- **`DurationController` Short-Segment Stability Fix ([services/tts/duration_controller.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py)):**
  - Initial post-edit live benchmark (`task-2569`) uncovered `librosa.util.exceptions.ParameterError: t_out values must be in the range [0, D.shape[-1])` when time-stretching short (`<0.15s` / `<2048` sample) Hindi/Kannada segments.
  - Fixed `DurationController.fit_audio_to_duration()` to guard `<512` and `<2048` sample waveforms with adaptive small-`n_fft` STFT/phase-vocoder checks and clean linear time-scale fallback (`np.interp`), avoiding deprecated `librosa.effects.time_stretch(n_fft=...)` kwargs. Verified by `test_06_duration_controller_short_segment_guard`.

---

## 8. Pipeline Concurrency & CPU Contention Analysis ([services/dubbing_pipeline.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py))

An experiment overlapping CPU OpenCV YuNet face tracking (`visual_speaker_tracking_service.track_video_faces`) concurrently during Stages 2–5 (`PARALLEL_VISUAL_TRACKING=true` in `task-2569`) caused heavy CPU core & memory bandwidth saturation on the 8-core Intel i5 laptop, slowing `speaker_diarization` (`2.47s -> 9.51s`), `speaker_classification` (`3.60s -> 13.80s`), and `translating` tokenization/loading (`12.03s -> 25.94s`). Setting **`PARALLEL_VISUAL_TRACKING=false` by default** eliminated this CPU contention while keeping the flag configurable.

---

## 9. Before vs After Benchmarks (AC-to-AC E2E & Controlled A/B)

### Table A: Controlled Same-Power-State A/B Stage Benchmarks
| Component / Benchmark | Baseline Config Timing | Optimized Config Timing | Measured Speedup | Peak PyTorch VRAM |
|---|---|---|---|---|
| Wav2Lip Neural (`384` frames, `task-2700`, DC) | `5.714s` (`cuDNN OFF, B=12`) | **`1.478s`** (`cuDNN ON, B=32`) | **3.87x (-74.1%)** | `280.7 MB -> 411.6 MB` |
| Wav2Lip Full Stage (`5s` / `165` frames, `task-2732`, DC) | `29.125s` (`cuDNN OFF, B=12`) | **`18.192s`** (`cuDNN ON, B=32`) | **1.60x (-37.5%)** | `279.2 MB -> 411.8 MB` |
| Wav2Lip Variable-Batch Transfer (`task-2596`, DC) | `7.894s` (`per-batch .pin_memory()`) | **`2.799s`** (`direct .to(device)`) | **2.82x (-64.5%)** | Same device |
| NLLB-200 Hindi (`12` segs, `task-2732`, DC) | `16.221s` (sequential) | **`2.910s`** (sorted dedup `B=16`) | **5.57x (-82.1%)** | `1196.6 MB -> 1309.3 MB` |
| NLLB-200 Kannada (`12` segs, `task-2732`, DC) | `20.061s` (sequential) | **`3.679s`** (sorted dedup `B=16`) | **5.45x (-81.7%)** | `1197.0 MB -> 1313.3 MB` |
| Faster-Whisper `base` (`24s`, `task-2700`, DC) | `14.677s` (cold load) | **`12.844s`** (warm cached) | **-1.83s reload saved** | `< 450 MB` CTranslate2 |
| Parallel Cloud TTS (`hi_24s`, AC E2E) | `17.460s` (`task-2460`) | **`12.978s`** (`task-2771`, `workers=4`) | **1.35x (-25.7%)** | N/A (Cloud/CPU) |
| Parallel Cloud TTS (`kn_24s`, AC E2E) | `13.199s` (`task-2460`) | **`8.263s`** (`task-2771`, `workers=4`) | **1.60x (-37.4%)** | N/A (Cloud/CPU) |
| Parallel Cloud TTS (`hi_52s_dual`, AC E2E) | `26.951s` (`task-2460`) | **`6.492s`** (`task-2771`, `workers=4`) | **4.15x (-75.9%)** | N/A (Cloud/CPU) |

### Table B: Full 3-Video End-to-End Runs on AC Power (`prompt4_bench_baseline.json` vs `prompt4_bench_optimized_ac.json`)

Both runs below executed under identical **AC plugged-in power** (`task-2460` baseline vs `task-2771` optimized AC).

| Metric | `hi_24s` (AC Base / AC Opt) | `kn_24s` (AC Base / AC Opt) | `hi_52s_dual` (AC Base / AC Opt) |
|---|---|---|---|
| Final Status & Download HTTP | `COMPLETED` (`200`) / `COMPLETED` (`200`) | `COMPLETED` (`200`) / `COMPLETED` (`200`) | `COMPLETED` (`200`) / `COMPLETED` (`200`) |
| `cudnn_enabled_during_run` | `False` / **`True`** | `False` / **`True`** | `False` / **`True`** |
| Decode & Final Audio Verified | `True` / `True` | `True` / `True` | `True` / `True` |
| Output Duration / Bytes (AC Opt) | `23.967s` (`2,181,570 B`) | `23.967s` (`2,175,954 B`) | `52.421s` (`1,401,822 B`) |
| `validation` | `0.238s` / `0.336s` | `0.233s` / `0.316s` | `2.847s` / `3.991s` |
| `audio_extraction` | `0.136s` / `0.171s` | `0.146s` / `0.161s` | `0.243s` / `0.341s` |
| `transcribing` (Faster-Whisper) | `7.460s` / **`6.581s`** | `6.277s` / **`5.950s`** | `2.902s` / **`2.407s`** |
| `speaker_diarization` | `2.465s` / `2.909s` | `0.298s` / `0.431s` | `0.570s` / `0.761s` |
| `speaker_classification` | `3.596s` / `4.464s` | `3.272s` / `4.777s` | `4.288s` / `6.438s` |
| `visual_tracking` (YuNet CPU) | `4.866s` / **`4.597s`** | `4.909s` / `5.459s` | `6.465s` / `7.249s` |
| `translating` (NLLB-200) | `12.034s` / `12.710s` (cold load) | `1.650s` / `2.113s` | `1.525s` / `1.818s` |
| `generating_speech` (Parallel TTS) | `17.460s` / **`12.978s`** | `13.199s` / **`8.263s`** | `26.951s` / **`6.492s`** |
| `aligning_audio` + `verification` | `0.786s` / `1.107s` | `0.663s` / `0.982s` | `0.710s` / `1.168s` |
| `lip_sync` (Wav2Lip + Mux) | `7.666s` / `8.036s` (incl. load) | `7.116s` / **`6.283s`** | `8.045s` / **`7.504s`** (`6.12s` svc) |
| `finalizing` | `0.696s` / `0.905s` | `0.698s` / `0.880s` | `0.600s` / `0.703s` |
| Avg / Max GPU Util (`%`) | `26.5%` (`86%`) / `23.0%` (**`99%`**) | `27.0%` (`100%`) / `19.7%` (`99%`) | `26.2%` (`99%`) / `13.8%` (`99%`) |
| Peak PyTorch VRAM | `1337.7 MB` / `1371.0 MB` | `1336.3 MB` / `1369.1 MB` | `1338.8 MB` / `1360.6 MB` |
| Peak `nvidia-smi` VRAM | `2083 MiB` / `2624 MiB` | `2098 MiB` / `2628 MiB` | `2092 MiB` / `2612 MiB` |
| Max GPU Temp (`°C`) | `55°C` / `56°C` | `57°C` / `56°C` | `57°C` / `54°C` |
| **Total E2E Wall Time** | `59.33s` / **`56.69s`** (`-4.5%`) | `39.91s` / **`37.45s`** (`-6.2%`) | `56.60s` / **`40.50s`** (**`-28.4%`**) |

> [!NOTE]
> **Earlier Battery Power-State Finding (`task-2680`):** An intermediate benchmark ([`prompt4_bench_optimized.json`](file:///C:/Users/User/.gemini/antigravity/brain/5ec9b17b-c341-450e-8628-844e11cbb4e2/scratch/prompt4_bench_optimized.json)) run while the laptop was unplugged at 37% battery (`power_plugged=False`) showed Windows DC CPU throttling (`2400 MHz`, `2M sqrt` `0.609s` vs `0.206s` on AC) slowing unmodified pure-CPU stages `4x–6x` (`hi_24s: 158.71s`, `kn_24s: 125.55s`, `hi_52s_dual: 108.46s`). Re-running on AC power in `task-2771` (`prompt4_bench_optimized_ac.json`) confirmed all 3 jobs outperform the AC baseline.

---

## 10. VRAM Safety & Thermal Budget Analysis (RTX 3050 6 GB)

- **Physical Limit:** `6144 MiB` dedicated VRAM.
- **Measured Peak PyTorch Allocation:** **`1360.6–1371.0 MB`** across all three optimized AC runs (`< 23%` of 6 GB VRAM), occurring briefly during FP16 NLLB-200 execution.
- **Measured Peak `nvidia-smi` Process + Context Memory:** **`2612–2628 MiB`** (`< 43%` of 6144 MiB), leaving > `3.5 GiB` headroom.
- **Thermal Behavior on AC Power:** Maximum GPU temperature stayed cool at **`54–56°C`** across all three AC runs (matching or cooler than the `55–57°C` baseline).
- **Safety Guards Preserved:**
  - Bounded `job_worker` GPU execution lock prevents concurrent jobs from exhausting VRAM.
  - Sequential stage offload (`offload_to_cpu()` / `unload_model()` + `torch.cuda.empty_cache()`) ensures NLLB-200 and Wav2Lip never fight for full VRAM simultaneously.
  - Wav2Lip OOM guard halves `sub_bs` dynamically if `torch.cuda.OutOfMemoryError` ever occurs on tighter allocations.
  - `DISABLE_CUDNN=true`, ATen kernel retry, and full CPU fallback remain intact.

---

## 11. Backups & Modified Files Inventory

Pre-edit backups were saved to `C:\Users\User\.gemini\antigravity\brain\5ec9b17b-c341-450e-8628-844e11cbb4e2\scratch\prompt4_backups\` before modifying files:
- [.env](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env) — Whisper (`WHISPER_BEAM_SIZE=5`, `WHISPER_BATCH_SIZE=16`, `WHISPER_USE_BATCHED=true`, `WHISPER_KEEP_WARM=true`), Wav2Lip (`WAV2LIP_BATCH_SIZE=32`, `FAST=32`, `STANDARD=32`, `HIGH=48`), `NLLB_BATCH_SIZE=32`, `TTS_CONCURRENCY=4`
- [config.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py) — Centralized defaults matching `.env` while keeping `MAX_CONTENT_LENGTH=1073741824` (1 GB) and `MAX_VIDEO_DURATION_SECONDS=1500` (25 min)
- [services/device_manager.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/device_manager.py) — `ensure_cuda_dll_paths()`, live FP16 `Conv2d`/`ConvTranspose2d` cuDNN verification (`cudnn.enabled=True`, `benchmark=False`, `allow_tf32=True`), `get_free_vram_mb()`, cuDNN telemetry
- [services/asr_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py) — `_MODEL_CACHE`, warm keep, `beam_size=5` preserved, duration-gated `BatchedInferencePipeline` (`>= 60.0s`), `_split_long_segment_by_words()`
- [services/translator_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py) — Length-sorted deduplicated batching, fast tokenizer, `dtype=float16`, dynamic `max_new_tokens`, `use_cache=True`, `non_blocking=True`
- [services/lipsync_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py) — cuDNN inference with ATen fallback, `_MODEL_CACHE`, `_resolve_adaptive_batch_size()`, direct `.to(device)` without slow Windows `.pin_memory()`, `FFmpegRawVideoWriter` single-pass muxing
- [services/quality_profile.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py) — Updated profile batch sizes (`32`/`32`/`48`)
- [services/tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py) & [services/indic_tts_service.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py) — Concurrent cloud synthesis (`TTS_CONCURRENCY=4`), thread-safe `_RAW_SYNTH_CACHE`, honest `device="cloud"` / `gpu_accelerated=False` telemetry
- [services/tts/duration_controller.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py) — Guarded `<512` / `<2048` sample segments against `librosa.phase_vocoder` `ParameterError` and deprecated `time_stretch(n_fft=...)` kwargs
- [services/dubbing_pipeline.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py) — `PARALLEL_VISUAL_TRACKING` defaulted `"false"` to avoid CPU contention on 8-core i5 laptops
- [tests/test_prompt8a_reliability.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt8a_reliability.py) — Updated cuDNN assertion in `test_04_gpu_vram_management_and_honest_telemetry`
- [tests/test_prompt4_gpu_optimization.py](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/tests/test_prompt4_gpu_optimization.py) — Added 6 Prompt 4 verification tests including short-segment `DurationController` regression guard

---

## 12. Test Verification Evidence

All regression and Prompt 4 test suites passed with **zero failures**:

| Command / Run Scope | Result | Notes |
|---|---|---|
| `task-2655`: `test_prompt4_gpu_optimization.py`, `test_prompt8a_reliability.py`, `test_prompt9_commercial_quality.py` (sandboxed, after final edit) | **16 / 16 PASSED** (`208.46s`) | Verifies `DeviceManager` cuDNN/fallback, ASR cache + `beam_size=5`, NLLB sorted dedup Hi/Kn, LipSync cuDNN/cache/single-pass, parallel TTS telemetry, `DurationController` `<0.15s` guard |
| `task-2670`: `test_tts.py`, `test_section15_voice_routing.py` (`BypassSandbox: true` for live cloud TTS endpoints, after final edit) | **19 / 19 PASSED** (`69.13s`) | Offline sandbox run failed 3 live DNS tests as expected (`NameResolutionError`); full pass with network enabled |
| `task-2629`: `test_prompt2_reliability.py` (8/8), `test_prompt3_upload_limit.py` (11/11), `test_prompt8c_lipsync_gpu_segmentation.py` (8/8), `test_asr.py`, `test_lipsync.py` | **48 / 48 PASSED** across these untouched suites | Ran in 70-item batch (`69/70`; only failure was pre-fix `test_06` dict key assertion fixed and re-verified 16/16 in `task-2655`) |

---

## 13. Honest Limitations & Recommendations

1. **Power-State Sensitivity on Gaming Laptops:** When unplugged on battery power (`power_plugged=False`), Windows DC throttling reduces CPU clock speed (`~3x` slower pure-CPU `2M sqrt` benchmark) and increases unmodified CPU/FFmpeg stage durations (OpenCV YuNet, librosa, FFmpeg) significantly. Running production or benchmark jobs plugged into AC power yields peak end-to-end speedups (`40.50s` total for a `52.46s` dual-face video).
2. **Cloud TTS Network Latency:** Hindi/Kannada synthesis relies on external EdgeTTS/gTTS servers (`device="cloud"`), so total TTS floor depends on network latency (`6.49s–12.98s` at concurrency `4` on AC power), not local RTX 3050 compute.
3. **OpenCV CPU Face Tracking (`CV2_CUDA=0`):** The pip `opencv-python` wheel has no CUDA DNN backend, so YuNet runs on CPU (`~4.6s–7.2s` per clip on AC power; `~24–30s` when battery-throttled).
4. **No Absolute Guarantees:** Neither 100% ASR/translation/lip-sync accuracy nor Hotstar-level studio dubbing quality is claimed; `beam_size=5` and FP16 NLLB preserve existing quality while accelerating GPU kernels cleanly.
