# DUBSYNC AI — PROMPT 7: COMPLETE BACKEND, AI PIPELINE AND MODEL AUDIT

**Audit Date:** November 12, 2026  
**Project Root:** `C:\Users\User\OneDrive\Desktop\projects\DubSync AI`  
**Audit Mode:** Strictly Read-Only Technical & Forensic Inspection (Zero Code/Model/Database Modifications)  
**Inspected Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.6.0+cu124`, CUDA 12.4, Compute Capability 8.6, 6,144 MB VRAM)

---

## 1. Executive Summary

DubSync AI is a Flask 3 + SQLAlchemy + PyTorch video dubbing platform designed to dub English videos (`indian`, `british`, `american`, `universal` accents) into **Hindi (`hi`)** and **Kannada (`kn`)**.

While the web frontend (Prompts 1–6), database schema, security controls (SSRF guard, path sanitization, user isolation), and end-to-end orchestration scaffolding are well-structured, **forensic code and runtime inspection revealed 16 concrete technical issues** (4 **Critical**, 6 **High**, 4 **Medium**, 2 **Low**) where the actual runtime behavior diverges from docstrings, UI labels, or previous benchmark claims:

### Key Audit Revelations (Genuinely Implemented vs. Fallbacks / Defects)

1. **System `ffmpeg` / `ffprobe` PATH Conflict Breaks Preprocessing, Mastering, and Long-Video Slicing (`Critical`):**
   - On this Windows host, `shutil.which("ffmpeg")` and `shutil.which("ffprobe")` resolve to broken `panda3d_tools` entrypoints in `C:\Users\User\AppData\Local\Programs\Python\Python312\Scripts\` that immediately exit with `returncode=1` (`WinError 623`), whereas the working FFmpeg 7.1 binary lives inside `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe`.
   - Only [`AudioExtractorService.get_ffmpeg_executable()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_extractor.py#L31-L58) and [`lipsync_service.get_ffmpeg_cmd()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L53-L64) resolve `imageio_ffmpeg`.
   - **8 other modules** ([`services/quality_profile.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py#L217), [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1298), [`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L672), [`services/timing_aligner.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/timing_aligner.py#L435), [`services/vad_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/vad_service.py#L391), [`services/tts/providers/edge_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py#L193), [`services/tts/providers/gtts_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/gtts_provider.py#L83), and [`services/incremental_pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/incremental_pipeline_orchestrator.py#L466)) invoke bare `"ffmpeg"` or `"ffprobe"`, causing **silent preprocessing bypass, silent audio mastering failure, and broken >10-minute video partition slicing**.
2. **TTS Is Cloud-Dependent (`edge-tts` / `gTTS`), Not Local GPU Neural TTS (`Critical`):**
   - Despite docstrings and telemetry claiming *"AI4Bharat Indic-TTS FastPitch + HiFi-GAN on CUDA"* and *"IndicF5 Zero-Shot TTS"*, **zero local neural TTS weights exist on disk**.
   - `ai4bharat/IndicF5` fails to load because `HF_TOKEN` is unset (gated repository).
   - [`IndicTTSService.synthesize_speech()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L213-L250) actually calls **Microsoft Edge Online TTS (`edge-tts`)** over the internet, falling back to **Google Translate TTS (`gTTS`)** with `librosa.effects.pitch_shift` (±0.75 semitones), while falsely logging `"inference_device": "cuda"` in telemetry.
3. **"Ghost English Voice Bleed" During Dubbed Audio Assembly (`Critical`):**
   - In [`DubbingPipelineService._run_pipeline_stages()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1131-L1141), `self.assembler.assemble_audio()` is called with `original_audio_path=raw_audio_path, preserve_background=True, ducking_db=-9.0`.
   - Because **no vocal/accompaniment stem separation** (e.g., Demucs / MDX-Net) exists, [`AudioAssemblyService._extract_and_duck_background()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L264-L325) mixes the **original English dialogue** directly underneath the Hindi/Kannada dubbed speech at `0.142x` amplitude (`-17 dB`) during speech turns and `0.40x` amplitude during pauses.
4. **Unconditional Centered Face Heuristic Corrupts Non-Face Video Frames (`Critical`):**
   - Both [`OpenCVFaceDetector.detect_face_bbox()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L850-L857) and [`VisualSpeakerTrackingService.detect_faces_in_frame()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L249-L258) never return `None` or `[]` when no face is present; they unconditionally return a synthetic centered box `(w*0.275, h*0.15, w*0.725, h*0.60)`.
   - On B-roll, slides, screen recordings, or off-camera speech, Wav2Lip hallucinates and blends a synthetic mouth onto the center of the non-face frame.
5. **Diarization Always Runs on CPU MFCC Clustering (`High`):**
   - `pyannote.audio` is not installed (`pyannote: False`) and `HF_TOKEN` is unset. [`DiarizationService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L86-L108) always falls back to [`_diarize_acoustic_clustering()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L161-L266) (13-MFCC + spectral centroid + ZCR over 1.5s windows with `AgglomerativeClustering`).
6. **Pre-Translation Dictionary Injection & Regex Patching (`High`):**
   - [`DubbingPipelineService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L969-L995) substitutes Hindi/Kannada Unicode script into English sentences *before* passing them to NLLB-200 (`src_lang="eng_Latn"`), corrupting sentence context.
   - [`TranslatorService._refine_conversational_translation()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L269-L387) relies on hardcoded regex replacements for specific test-video phrases rather than generalizable translation normalization.

---

## 2. End-to-End Pipeline Architecture Map

### 2.1 Co-Existing Pipeline Orchestrators

The repository contains **three** distinct pipeline orchestrator classes in `services/`:

| Orchestrator Class | File Location | Active Routes Calling It | Status & Role |
| :--- | :--- | :--- | :--- |
| **`DubbingPipelineService`** | [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L433) | `POST /upload` ([`routes/dubbing_routes.py:155`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py#L155))<br>`POST /api/upload-url` ([`routes/dubbing_routes.py:249`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/dubbing_routes.py#L249))<br>`POST /api/jobs` ([`routes/api_routes.py:141`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py#L141)) | **Primary Production Pipeline** (14-stage orchestrated workflow) |
| **`IncrementalPipelineOrchestrator`** | [`services/incremental_pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/incremental_pipeline_orchestrator.py#L197) | `POST /api/jobs/incremental` ([`routes/api_routes.py:399`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py#L399)) | **Secondary Streaming Pipeline** (segment-by-segment progressive SSE pipeline; lacks diarization, visual tracking, and custom dictionary stages) |
| **`PipelineOrchestrator`** | [`services/pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/pipeline_orchestrator.py#L21) | `POST /api/jobs/<job_id>/lipsync` ([`routes/api_routes.py:340`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/routes/api_routes.py#L340)) | **Legacy Orchestrator** (only its `run_optional_lipsync()` method is used by one API endpoint) |

### 2.2 Primary 14-Stage Execution Flow (`DubbingPipelineService`)

```mermaid
flowchart TD
    A["1. Upload / URL Ingestion<br/>(VideoUploadService / URLVideoService)"] --> B["2. Media Validation & Preprocessing<br/>(AudioExtractorService + prepare_processing_video)"]
    B --> C["3. Audio Extraction<br/>(FFmpeg 7.1 -> 16kHz Mono PCM WAV)"]
    C --> D["4. Pause & VAD Analysis<br/>(VADService: WebRTC VAD Mode 2)"]
    D --> E["5. Speech Recognition (ASR)<br/>(ASRService: Faster-Whisper base FP16 on CUDA)"]
    E --> F["6. Speaker Diarization<br/>(DiarizationService: Librosa MFCC + AgglomerativeClustering on CPU)"]
    F --> G["7. Acoustic Speaker & Emotion Profiling<br/>(SpeakerClassifierService + EmotionService + SpeakerVoiceRegistry)"]
    G --> H["8. Visual Face Tracking & Speaker Association<br/>(VisualSpeakerTrackingService: OpenCV YuNet ONNX + Haar Fallback)"]
    H --> I["9. Custom Dictionary & Neural Translation<br/>(CustomDictionaryService + TranslatorService: NLLB-200 FP16 on CUDA)"]
    I --> J["10. Multi-Speaker TTS & Duration Control<br/>(TTSService -> IndicTTSService -> EdgeTTS / gTTS + DurationController)"]
    J --> K["11. Pause-Preserving Master Audio Assembly<br/>(AudioAssemblyService: 16kHz Master Canvas + Background Ducking)"]
    K --> L["12. Safety Gate 1: Physical Audio Verification<br/>(validate_final_audio_file: RIFF/PCM/Peak/RMS Check)"]
    L --> M["13. Lip-Sync & Dynamic Segmentation<br/>(GlobalTimelineService + LipSyncService: Wav2Lip-SD-GAN FP16 on CUDA)"]
    M --> N["14. Safety Gate 2: Final MP4 Validation & Cleanup<br/>(validate_final_video_file -> Completed)"]
```

---

## 3. Stage-by-Stage Technical Audit

| Stage | Module & Function | Claimed Implementation | Actual Runtime Behavior | Audit Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ingestion** | [`services/upload_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/upload_service.py#L81)<br>[`services/url_video_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/url_video_service.py#L779) | File upload (MP4/MOV/WEBM/MKV) & URL download (YouTube/Instagram/Facebook/Direct) with SSRF guard | Genuine. Validates extensions, MIME types, SSRF IPs, and 25-min duration limit (`1500s`). Minor mismatch: `VideoUploadService` defaults to 50 MB in class init vs 100 MB in `BaseConfig`. | **Working** |
| **2. Video Preprocessing** | [`services/quality_profile.py:prepare_processing_video`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py#L265) | Downscales video to 360p (`fast`), 720p (`standard`), or 1080p (`high`) via FFprobe/FFmpeg | **Fails & Bypasses:** Calls `get_video_stream_info()` using bare `"ffprobe"` (`check=True`), which crashes on the broken system `ffprobe.EXE` shim (`rc=1`). Caught by `dubbing_pipeline.py:699`, silently falling back to unscaled source video. | **Broken (Silent Bypass)** |
| **3. Audio Extraction** | [`services/audio_extractor.py:extract_audio`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_extractor.py#L183) | Extracts 16kHz, 16-bit mono PCM WAV via FFmpeg | Genuine. `get_ffmpeg_executable()` tests `rc == 0` and resolves `.venv` `imageio_ffmpeg` (`ffmpeg-win-x86_64-v7.1.exe`). | **Working** |
| **4. VAD & Pause Analysis** | [`services/vad_service.py:analyze_audio`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/vad_service.py#L140) | WebRTC VAD 30ms frame pause detection (`>=250ms` pauses) | Genuine when input is already 16kHz mono WAV. However, `_standardize_audio()` (line 391) calls bare `"ffmpeg"`, which fails if non-standard WAV is passed. | **Working (with FFmpeg caveat)** |
| **5. ASR** | [`services/asr_service.py:transcribe`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L156) | `faster-whisper` (`base`) with word timestamps & accent conditioning | Genuine GPU inference (`float16` on RTX 3050). Uses `base` model (74M params) and prompt-only accent hints. | **Working (Suboptimal Model Size)** |
| **6. Speaker Diarization** | [`services/diarization_service.py:diarize_audio`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L110) | `pyannote/speaker-diarization-community-1` with acoustic fallback | **100% Fallback:** `pyannote.audio` is not installed and `HF_TOKEN` is missing. Always runs CPU MFCC + `AgglomerativeClustering` over 1.5s windows. | **Fallback Only** |
| **7. Speaker & Emotion Profiling** | [`services/speaker_classifier.py:classify_speakers`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/speaker_classifier.py#L229)<br>[`services/emotion_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/emotion_service.py#L188) | Pitch ($F_0$ via `librosa.pyin`) + spectral centroid + heuristic emotion classification | Genuine DSP feature extraction on CPU. Assigns persistent speaker voice IDs in `SpeakerVoiceRegistry`. | **Working (Heuristic DSP)** |
| **8. Visual Face Tracking** | [`services/visual_speaker_tracking_service.py:track_video_faces`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L345) | Multi-face tracking via OpenCV YuNet ONNX + IoU association | Runs YuNet ONNX on CPU (`sample_step=2`), but progress callback in `dubbing_pipeline.py:918` crashes with `AttributeError: 'DubbingPipelineService' object has no attribute 'broker'`, and missing faces trigger a fake centered bbox. | **Partially Defective** |
| **9. Dictionary & Translation** | [`services/custom_dictionary_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/custom_dictionary_service.py#L338)<br>[`services/translator_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L455) | Pre-translation glossary + `facebook/nllb-200-distilled-600M` (`float16` on CUDA) | Genuine NLLB-200 GPU inference, but pre-translation Indic script substitution corrupts English source context, and `_refine_conversational_translation` uses hardcoded test-phrase regexes. | **Working with Flaws** |
| **10. Hindi & Kannada TTS** | [`services/tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py#L168)<br>[`services/indic_tts_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L163) | AI4Bharat Indic-TTS / IndicF5 Zero-Shot Neural TTS on GPU | **100% Cloud Fallback:** Uses `edge-tts` (Microsoft Edge online API) or `gTTS` (Google Translate online API) + pitch shifting on CPU. Zero local neural TTS models exist. | **Cloud Fallback Only** |
| **11. Timing & Audio Assembly** | [`services/tts/duration_controller.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py#L39)<br>[`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L329) | Bounded time-stretch (`0.85x–1.15x`) + pause absorption + background bed ducking | Time-stretching and pause placement work via `librosa`, but `preserve_background=True` bleeds unseparated English speech into the dubbed track, and FFmpeg EBU R128 mastering fails silently. | **Defective Background Mix** |
| **12. Lip-Sync Generation** | [`services/lipsync_service.py:generate_lipsync`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1342) | `Wav2Lip-SD-GAN` on CUDA (`float16`) with feathered mouth-only mask | Genuine GPU inference (`Wav2Lip-SD-GAN.pt`) and lossless `FFmpegRawVideoWriter` pipe. However, bypasses `get_active_speaker_association_at_timestamp()` confidence gates and disables `cudnn`. | **Working with Flaws** |
| **13. Long-Video Segmentation** | [`services/global_timeline_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py#L89)<br>[`services/dubbing_pipeline.py:1270`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1270) | 10-minute partitioning (`0–10m`, `10–20m`, `20–25m`) + FFmpeg concat | Partition math works, but `dubbing_pipeline.py` lines 1298, 1309, 1418, and 1429 call bare `"ffmpeg"`, which fails on Windows when `len(partitions) > 1`. | **Broken for >10m Videos** |
| **14. Verification & Cleanup** | [`services/dubbing_pipeline.py:201-428`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L201-L428) | Independent FFprobe/FFmpeg verification of WAV and MP4 + temp cleanup | Falls back to Python `wave` and OpenCV `cv2.VideoCapture` checks because bare `"ffprobe"` fails (`rc=1`), skipping actual FFmpeg packet decode verification. | **Degraded Verification** |

---

## 4. Model Inventory and Checkpoint Verification

### 4.1 Local Workspace Checkpoints (`models/`)

| File Path | Size on Disk | Architecture / Format | Loaded By | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| [`models/checkpoints/Wav2Lip-SD-GAN.pt`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/models/checkpoints/Wav2Lip-SD-GAN.pt) | `145,829,145 B` (~139.1 MB) | TorchScript JIT Archive (`Wav2Lip` conv/transpose-conv generator) | [`LipSyncService.load_model()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1165) | **Verified & Functional** (Configured in `.env`) |
| [`models/checkpoints/Wav2Lip-SD-GAN.pth`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/models/checkpoints/Wav2Lip-SD-GAN.pth) | `145,411,310 B` (~138.7 MB) | PyTorch `state_dict` checkpoint | [`LipSyncService.load_model()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1165) | **Verified Redundant Copy** |
| [`models/checkpoints/face_detection_yunet_2023mar.onnx`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/models/checkpoints/face_detection_yunet_2023mar.onnx) | `232,589 B` (~227 KB) | OpenCV Zoo YuNet ONNX 5-landmark face detector | [`OpenCVFaceDetector`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L761) & [`VisualSpeakerTrackingService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L127) | **Verified & Functional** |
| [`models/haarcascade_frontalface_default.xml`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/models/haarcascade_frontalface_default.xml) | `930,127 B` (~908 KB) | OpenCV Haar Cascade frontal face XML | [`OpenCVFaceDetector`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L774) & [`VisualSpeakerTrackingService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L142) | **Verified Fallback** |
| `models/tts/indic_tts` / `models/checkpoints/indic_tts` | **0 B (Does Not Exist)** | Referenced in [`services/indic_tts_service.py:48`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L48) and [`services/model_license_registry.py:150`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/model_license_registry.py#L150) | Never loaded in code | **Missing / Unimplemented** |

### 4.2 Hugging Face Hub Local Cache (`~/.cache/huggingface/hub`)

| Cached Repository | Purpose | Active in Pipeline? | Notes |
| :--- | :--- | :--- | :--- |
| `models--Systran--faster-whisper-base` | English ASR (`WHISPER_MODEL_SIZE=base`) | **Yes (Default)** | CTranslate2 model (~145 MB) |
| `models--Systran--faster-whisper-tiny.en` | Lightweight English ASR | Only in tests | CTranslate2 model (~75 MB) |
| `models--facebook--nllb-200-distilled-600M` | Academic EN $\rightarrow$ HI/KN Translation | **Yes (Default)** | PyTorch weights (~2.46 GB) |
| `models--Helsinki-NLP--opus-mt-en-hi` | Commercial EN $\rightarrow$ HI Translation | Only when `DEPLOYMENT_MODE=commercial` | MarianMT weights (~306 MB) |
| `models--Helsinki-NLP--opus-mt-en-dra` | Commercial EN $\rightarrow$ Dravidian (`kn`) | Only when `DEPLOYMENT_MODE=commercial` | Requires target language token `>>kan<<` (missing in code; see Section 8) |
| `models--Helsinki-NLP--opus-mt-en-mul` | Commercial EN $\rightarrow$ Multilingual | Unused | Cached from earlier experiments |
| `ai4bharat/IndicF5` | Zero-shot Indic TTS | **No (Not Cached)** | Gated HF repo; fails to load without `HF_TOKEN` |
| `pyannote/speaker-diarization-community-1` | Neural Speaker Diarization | **No (Not Cached)** | `pyannote.audio` not installed; no `HF_TOKEN` |

---

## 5. Hardware and GPU Utilization Analysis

### 5.1 Detected Hardware & Runtime Environment
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MB` physical VRAM, Compute Capability `8.6`)
- **PyTorch / CUDA:** `torch 2.6.0+cu124` (`torch.cuda.is_available() == True`)
- **CPU / OS:** Windows 11 (`win32`), Python 3.12

### 5.2 Actual GPU vs. CPU Execution Per Stage

| Pipeline Stage | Claimed Device in Logs/Docs | Actual Execution Device | Peak Process VRAM | Technical Reality |
| :--- | :--- | :--- | :--- | :--- |
| **Faster-Whisper ASR** | `cuda` (`float16`) | **GPU (`cuda`, CTranslate2)** | ~350–480 MB | Genuinely runs on GPU via CTranslate2 CUDA backend. |
| **Speaker Diarization** | `cpu` / `cuda` | **CPU (`scikit-learn` / `librosa`)** | 0 MB | Runs 100% on CPU (`_diarize_acoustic_clustering`). |
| **Visual Face Tracking** | `cpu` | **CPU (OpenCV DNN YuNet)** | 0 MB | Runs on CPU (`cv2.FaceDetectorYN`). |
| **NLLB-200 Translation** | `cuda` (`float16`) | **GPU (`cuda`, PyTorch FP16)** | ~1,205–1,280 MB | Genuinely runs on GPU with `torch.float16`. |
| **Indic-TTS / IndicF5** | `cuda` (logged in telemetry) | **Remote Cloud HTTP + CPU (`librosa`)** | 0 MB | **Misleading telemetry:** `IndicTTSService` logs `self.device` (`cuda`), but performs zero GPU tensor operations. Synthesis happens remotely via Microsoft Edge (`edge-tts`) or Google (`gTTS`) servers, followed by CPU `librosa` time-stretching. |
| **Wav2Lip Lip-Sync** | `cuda` (`float16` autocast) | **GPU (`cuda`, PyTorch FP16)** | ~1,325–1,792 MB | Genuinely runs on GPU, **but with `torch.backends.cudnn.enabled = False` forced on Windows**, degrading convolution throughput. |

### 5.3 Identified Hardware & GPU Issues

#### Issue HW-1: Global Disabling of cuDNN on Windows Slows Down PyTorch Convolutions
- **Severity:** `High`
- **File & Function:**
  - [`services/device_manager.py:DeviceManager._initialize_device`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/device_manager.py#L64-L65)
  - [`services/lipsync_service.py:LipSyncService.load_model`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1187-L1188) and [`generate_lipsync`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1600-L1601)
- **Evidence:**
  ```python
  if sys.platform == "win32":
      torch.backends.cudnn.enabled = False
  ```
  Disabling cuDNN globally forces PyTorch to fall back to unoptimized native ATen convolution kernels for all `Conv2d` and `ConvTranspose2d` layers in `Wav2Lip` across every batch.
- **Recommended Solution:** Keep `torch.backends.cudnn.enabled = True` (and `torch.backends.cudnn.benchmark = True` for fixed $96 \times 96$ Wav2Lip inputs) by default on CUDA 12.4, and only retry with `cudnn.enabled = False` inside a `try/except RuntimeError` fallback if a specific cuDNN kernel error occurs.
- **Requirements:** Code change only (no new model, dataset, dependency, or hardware).

#### Issue HW-2: Cached Models Are Never Unloaded Between Pipeline Stages on 6GB VRAM
- **Severity:** `Medium`
- **File & Function:**
  - [`services/dubbing_pipeline.py:DubbingPipelineService.__init__`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L444-L458)
  - [`services/asr_service.py:ASRService._load_model`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L84)
  - [`services/translator_service.py:TranslatorService._load_model`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L121)
  - [`services/lipsync_service.py:LipSyncService.load_model`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1165)
- **Evidence:** `self.asr._model` (~480 MB), `self.translator._model` (~1,280 MB), and `self.lipsync._model` (~1,325 MB) remain resident in GPU VRAM simultaneously once loaded. While they fit within 6 GB when using Whisper `base`, upgrading Whisper to `medium` / `large-v3-turbo` or loading a local neural TTS model on GPU will exceed the 6,144 MB VRAM ceiling unless inactive stage models are offloaded to CPU or cleared with `device_manager.clear_memory()`.
- **Recommended Solution:** Add explicit stage-level model lifecycle management (`offload_to_cpu()` / `unload_model()` + `device_manager.clear_memory()`) after ASR, after Translation, and after Lip-Sync when operating on $\le 6\text{ GB}$ VRAM GPUs.
- **Requirements:** Code change only.

---

## 6. ASR and Accent Audit

### 6.1 Current Implementation
- **Engine:** `faster-whisper` ([`services/asr_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L84-L138))
- **Configured Model:** `WHISPER_MODEL_SIZE=base` in [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L14) and [`config.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/config.py#L51)
- **Inference Parameters:** `beam_size=5`, `word_timestamps=True`, `vad_filter=True` (`min_silence_duration_ms=250`, `speech_pad_ms=200`), `condition_on_previous_text=True`.

### 6.2 Identified ASR & Accent Issues

#### Issue ASR-1: `WHISPER_MODEL_SIZE=base` (74M Params) Underperforms on Rapid Indian English & Domain Entities
- **Severity:** `Medium`
- **File & Function:** [`services/asr_service.py:ASRService.__init__`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L55-L66) and [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env#L14)
- **Evidence:** The `base` Whisper checkpoint has only 74M parameters and exhibits higher Word Error Rate (WER) on rapid conversational Indian English, code-mixed Indian proper nouns, and technical terminology compared to `small.en` (244M) or `distil-large-v3` / `large-v3-turbo` (809M), which easily run in `< 1.5 GB` FP16 VRAM on the RTX 3050.
- **Recommended Solution:** Upgrade default `WHISPER_MODEL_SIZE` to `small` or `distil-large-v3` / `large-v3-turbo` on CUDA while keeping `base` as a low-memory fallback, and pass domain vocabulary from `CustomDictionaryService` into `hotwords` / `initial_prompt`.
- **Requirements:** New model checkpoint download (`Systran/faster-whisper-small` or `deepdml/faster-whisper-large-v3-turbo-ct2`, ~500 MB–1.5 GB).

#### Issue ASR-2: `estimate_accent_metadata()` Is a Hardcoded Stub
- **Severity:** `Low`
- **File & Function:** [`services/asr_service.py:ASRService.estimate_accent_metadata`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L140-L154)
- **Evidence:**
  ```python
  def estimate_accent_metadata(self, audio_path: str, requested_accent: str = "universal") -> Dict[str, Any]:
      norm_accent = self.validate_accent(requested_accent)
      return {
          "requested_accent": norm_accent,
          "inferred_accent": "universal",
          "accent_Adaptation_active": True,
          "whisper_language": "en"
      }
  ```
  It never inspects `audio_path` and always returns `"inferred_accent": "universal"`. Furthermore, accent adaptation in `transcribe()` (lines 47–53) consists solely of a one-sentence `initial_prompt` string.
- **Recommended Solution:** Either clearly document accent selection as `initial_prompt` conditioning + accent-specific VAD/beam tuning, or implement acoustic speech-rate/formant telemetry in `estimate_accent_metadata()`.
- **Requirements:** Code change only.

---

## 7. Speaker Diarization and Voice Assignment Audit

### 7.1 Current Implementation
- **Diarization Module:** [`services/diarization_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py)
- **Speaker Classifier Module:** [`services/speaker_classifier.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/speaker_classifier.py)
- **Voice Registry Modules:** [`services/tts/voice_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/voice_registry.py) and [`services/voice_cloning/speaker_voice_registry.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/speaker_voice_registry.py)

### 7.2 Identified Diarization & Voice Assignment Issues

#### Issue DIAR-1: Neural PyAnnote Diarization Is Completely Inactive; Always Uses CPU MFCC Clustering
- **Severity:** `High`
- **File & Function:** [`services/diarization_service.py:DiarizationService._load_pipeline`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L86-L108) and [`_diarize_acoustic_clustering`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L161-L266)
- **Evidence:**
  1. `pyannote.audio` is not in [`requirements.txt`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/requirements.txt) and is not installed in `.venv` (`find_spec('pyannote') == None`).
  2. `HF_TOKEN` is not set in [`.env`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/.env).
  3. Therefore, `_load_pipeline()` always returns `None` and falls back to `_diarize_acoustic_clustering()`, which slices audio into fixed `1.5s` windows (`hop_sec=0.75s`), extracts 28-dim hand-crafted Librosa features (13 MFCCs + 13 $\Delta$-MFCCs + spectral centroid + ZCR), and runs `AgglomerativeClustering` with a low silhouette threshold (`>= 0.06`).
  4. Hand-crafted MFCCs cannot reliably separate two speakers of the same gender with similar pitch or in noisy rooms, and cannot detect overlapping speech.
- **Recommended Solution:** Integrate a lightweight, non-gated neural speaker embedding model (such as `speechbrain/spkrec-ecapa-voxceleb` under Apache-2.0 or `resemblyzer` / ONNX ECAPA-TDNN) on GPU to extract 192-dim speaker embeddings per VAD/ASR sub-segment before spectral/agglomerative clustering, eliminating the gated `HF_TOKEN` barrier while achieving true neural speaker diarization.
- **Requirements:** New dependency/model (`speechbrain` or `onnxruntime` ECAPA-TDNN speaker encoder, Apache-2.0, ~80 MB).

#### Issue DIAR-2: `VoiceProfileService.create_global_voice_profile()` Computes One Pitch/MFCC Vector Over the Entire Multi-Speaker Audio Track
- **Severity:** `Medium`
- **File & Function:** [`services/dubbing_pipeline.py:DubbingPipelineService._run_pipeline_stages`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L880-L887) and [`services/voice_cloning/voice_profile_service.py:extract_acoustic_embedding`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/voice_profile_service.py#L43-L83)
- **Evidence:**
  In `services/dubbing_pipeline.py` lines 881–887:
  ```python
  vp = voice_profile_service.create_global_voice_profile(
      job_id=job.id,
      speaker_id=spk_id,
      reference_audio_path=raw_audio_path,
      ...
  )
  ```
  It passes the **entire unsegmented `raw_audio_path`** as `reference_audio_path` for every `spk_id`! Inside `extract_acoustic_embedding(audio_path)`, it loads the entire audio file (`librosa.load(audio_path, sr=16000)`) without slicing to that speaker's diarized timestamps, meaning `SPEAKER_00` and `SPEAKER_01` get identical `VoiceProfileData` embeddings and pitch metrics in `voice_profile_service`! (Fortunately, `SpeakerClassifierService` in Stage 5 *does* slice per speaker, and `SpeakerVoiceRegistry` uses `SpeakerClassifierService`'s metrics first, but `voice_profile_service` and any zero-shot reference audio extraction use the un-sliced full audio track.)
- **Recommended Solution:** Concatenate only the clean speech segments belonging to `spk_id` (e.g., top 5–15 seconds of highest-SNR non-overlapping turns for `spk_id`) into `temp/<job_id>/speakers/<spk_id>_reference.wav` and pass that speaker-specific reference WAV to `SpeakerVoiceRegistry` and `VoiceProfileService`.
- **Requirements:** Code change only.

---

## 8. Custom Dictionary and Translation Audit

### 8.1 Current Implementation
- **Custom Dictionary:** [`services/custom_dictionary_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/custom_dictionary_service.py)
- **Academic Translation:** [`services/translator_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py) (`facebook/nllb-200-distilled-600M`, `hin_Deva` / `kan_Knda`)
- **Commercial Translation:** [`services/providers/translation/commercial_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/translation/commercial_provider.py) (`Helsinki-NLP/opus-mt-en-hi` / `Helsinki-NLP/opus-mt-en-dra`)

### 8.2 Identified Dictionary & Translation Issues

#### Issue TRANS-1: Pre-Translation Indic Script Substitution Corrupts English Source Context for NLLB-200
- **Severity:** `High`
- **File & Function:** [`services/dubbing_pipeline.py:DubbingPipelineService._run_pipeline_stages`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L969-L995) and [`services/custom_dictionary_service.py:normalize_text`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/custom_dictionary_service.py#L338-L392)
- **Evidence:**
  In Stage 6a (`services/dubbing_pipeline.py:971`), `custom_dictionary_service.normalize_text()` replaces English terms (like `"machine learning"`, `"artificial intelligence"`, `"GPU"`) with Devanagari (`"मशीन लर्निंग"`) or Kannada (`"ಮಷಿನ್ ಲರ್ನಿಂಗ್"`) **before** sending the English sentence to `self.translator.translate_segments()`.
  NLLB-200 is initialized with `src_lang = "eng_Latn"` (`services/translator_service.py:553`). Feeding mixed Latin + Devanagari/Kannada script into an `eng_Latn` encoder degrades transformer attention around the substituted terms and causes NLLB-200 to re-translate, transliterate, or drop the injected Indic words.
- **Recommended Solution:** Keep English terms intact (or wrap with XML/token placeholders or apply post-translation glossary enforcement + transliteration verification) so the NMT model receives clean `eng_Latn` input, then enforce exact custom dictionary target terms on the translated output.
- **Requirements:** Code change only.

#### Issue TRANS-2: Hardcoded Benchmark-Specific Regex Rules in `_refine_conversational_translation()`
- **Severity:** `High`
- **File & Function:** [`services/translator_service.py:TranslatorService._refine_conversational_translation`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L269-L387)
- **Evidence:**
  Lines 269–387 of `services/translator_service.py` contain dozens of hardcoded regex substitutions tuned to specific test-video sentences (e.g., `"say I have a question in a class"`, `"that a lot of people end up making"`, `"Trump was just becoming president"`, `"better AQI"`). While these make benchmark test assertions pass, they do not generalize to arbitrary user videos and can inadvertently alter unrelated sentences matching partial regex patterns.
- **Recommended Solution:** Replace benchmark-specific sentence regexes with generalizable linguistic normalization:
  1. Proper-noun / acronym / number / year preservation across NMT decoding.
  2. Conversational discourse marker handling (`"right?"`, `"you know?"`, `"okay"`) via general syntactic rules.
  3. Better decoding hyperparameters (`num_beams=4`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`) or IndicTrans2 (`ai4bharat/indictrans2-en-indic-dist-200M`, MIT license).
- **Requirements:** Code change (and optional upgrade to `ai4bharat/indictrans2-en-indic-dist-200M`, MIT license).

#### Issue TRANS-3: `CommercialTranslationProvider` Fails to Translate Kannada (`kn`) Properly
- **Severity:** `High`
- **File & Function:** [`services/providers/translation/commercial_provider.py:CommercialTranslationProvider._get_model_and_tokenizer`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/translation/commercial_provider.py#L61-L123)
- **Evidence:**
  1. For Kannada (`kn`), `MODEL_MAPPINGS["kn"]` is `"Helsinki-NLP/opus-mt-en-dra"` (a multilingual Dravidian model covering Tamil, Telugu, Malayalam, and Kannada).
  2. `Helsinki-NLP/opus-mt-en-dra` requires prepending the target language token `>>kan<< ` to every source English string; without `>>kan<< `, MarianMT outputs **Tamil or Malayalam** or gibberish instead of Kannada!
  3. Furthermore, lines 77–79 state: if `local_files_only=True` raises an exception and `lang != "hi"`, it returns `None, None` and line 122 returns `normalized_text` (untranslated English text!).
- **Recommended Solution:** Prepend `">>kan<< "` to source text when using `Helsinki-NLP/opus-mt-en-dra`, or replace the commercial translation provider with **`ai4bharat/indictrans2-en-indic-dist-200M`** (released under the **MIT License**, commercially permitted, and vastly superior for both Hindi and Kannada).
- **Requirements:** Code fix for `>>kan<<` token (or `ai4bharat/indictrans2-en-indic-dist-200M` checkpoint).

---

## 9. Hindi and Kannada TTS Audit

### 9.1 Forensic Reality of the TTS Subsystem
Let's trace the exact execution path when `DubbingPipelineService` runs Stage 7 (`self.tts.synthesize_segments()`):
1. [`TTSService.__init__()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts_service.py#L84) calls `TTSProviderFactory.create_provider()`.
2. [`TTSProviderFactory`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/factory.py#L51) reads `TTS_PROVIDER=indic_tts` from `.env` and instantiates [`IndicTTSService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L35).
3. Inside [`IndicTTSService.synthesize_speech()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L213-L250):
   - First, it attempts to call [`EdgeTTSProvider`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py#L30) (`edge-tts` library), which sends the Hindi/Kannada text over the internet to Microsoft Edge's online Read-Aloud WebSocket service using 4 cloud voices:
     - Hindi Male: `hi-IN-MadhurNeural` (`hi_male_01`, `hi_male_02` with `+15Hz` pitch / `+3%` rate)
     - Hindi Female: `hi-IN-SwaraNeural` (`hi_female_01`, `hi_female_02` with `+15Hz` pitch / `+3%` rate)
     - Kannada Male: `kn-IN-GaganNeural` (`kn_male_01`, `kn_male_02` with `+15Hz` pitch / `+3%` rate)
     - Kannada Female: `kn-IN-SapnaNeural` (`kn_female_01`, `kn_female_02` with `+15Hz` pitch / `+3%` rate)
   - If the machine is offline or Microsoft throttles the WebSocket connection, line 248 falls back to **`gTTS`** (Google Translate TTS online HTTP endpoint), which has **only a single robotic female voice per language**, and shifts pitch by `±0.75` semitones via `librosa.effects.pitch_shift`!

### 9.2 Identified TTS Issues

#### Issue TTS-1: Zero Local Neural TTS Models Exist; 100% Dependent on Unofficial Cloud WebSockets/HTTP (`edge-tts` / `gTTS`)
- **Severity:** `Critical`
- **File & Function:**
  - [`services/indic_tts_service.py:IndicTTSService.synthesize_speech`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L213-L250)
  - [`services/tts/providers/indicf5_provider.py:IndicF5TTSProvider.initialize_model`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/indicf5_provider.py#L85-L112)
  - [`services/tts/xtts_service.py:XTTSService.synthesize_speech`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/xtts_service.py#L81)
- **Evidence:**
  1. `models/tts/indic_tts` does not exist on disk.
  2. `ai4bharat/IndicF5` is gated on Hugging Face and fails to initialize without `HF_TOKEN`.
  3. `TTS` (Coqui XTTS-v2) is not installed (`find_spec('TTS') == False`) and does not support Kannada (`kn`).
  4. Both `edge-tts` and `gTTS` require active internet access for every utterance, incur network latency (`0.5s–2.5s` per segment), and are **not licensed for commercial broadcast production** without official Azure Cognitive Services / Google Cloud TTS API keys.
  5. Furthermore, [`IndicTTSService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L346) misleadingly sets `"inference_device": self.device` (`"cuda"`) in its returned telemetry dictionary even though synthesis was performed remotely by `edge-tts` or `gTTS` and post-processed on CPU with `librosa`!
- **Recommended Solution:**
  1. **Local GPU Neural TTS Option (Offline & Commercially Permissive):** Integrate **Meta MMS-TTS (`facebook/mms-tts-hin` and `facebook/mms-tts-kan`)** or **AI4Bharat Indic Parler-TTS (`ai4bharat/indic-parler-tts`, Apache-2.0)** / **VITS / Piper / Kokoro** local checkpoints so DubSync AI has a genuine local GPU neural TTS engine that works offline.
  2. **High-Naturalness Multi-Speaker Option:** Keep `EdgeTTSProvider` (`hi-IN-MadhurNeural`, `hi-IN-SwaraNeural`, `kn-IN-GaganNeural`, `kn-IN-SapnaNeural`) clearly labeled as an online neural provider (with `"inference_device": "cloud_api"` in telemetry, never faking `"cuda"`), and improve multi-speaker differentiation for Speaker 2 (`_02`) beyond a tiny `+15Hz` pitch tweak.
- **Requirements:** Local TTS model weights if offline GPU TTS is desired (e.g., `ai4bharat/indic-parler-tts` or `mms-tts-hin`/`mms-tts-kan`), plus code fixes for honest device telemetry.

---

## 10. Pause Preservation and Speech Timing Audit

### 10.1 Current Implementation
- **Duration Fitting:** [`DurationController.fit_audio_to_duration()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py#L39-L150) clamps time-stretching to `[0.85x, 1.15x]` (`MIN_RATE = 0.85`, `MAX_RATE = 1.15`) using `librosa.effects.time_stretch`.
- **Timeline Planning & Overlap Resolution:** [`AudioAssemblyService._plan_assembly_timeline()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L813-L967) absorbs up to 70% of trailing pauses (`>0.15s`), scales tempo up to `1.28x` if consecutive segments overlap, and shifts `next_seg.adjusted_start` if overlap remains.

### 10.2 Identified Timing & Audio Assembly Issues

#### Issue AUDIO-1: `preserve_background=True` Mixes Unseparated Original English Speech Into the Dubbed Track ("Ghost English Voice Bleed")
- **Severity:** `Critical`
- **File & Function:**
  - [`services/dubbing_pipeline.py:DubbingPipelineService._run_pipeline_stages`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1131-L1141)
  - [`services/audio_assembly_service.py:AudioAssemblyService._extract_and_duck_background`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L264-L325)
- **Evidence:**
  `dubbing_pipeline.py` passes `original_audio_path=raw_audio_path, preserve_background=True, ducking_db=-9.0` to `assemble_audio()`.
  Inside `_extract_and_duck_background()`, `raw_audio_path` is the **raw original English dialogue track** (not an instrumental/background stem). It multiplies `raw_audio_path` by `0.40 * 10^(-9/20) = 0.1419` during dubbed speech and `0.40` during pauses, then adds it to `master_canvas` (`master_canvas = master_canvas + ducked_bg` at line 444).
  As a result, **the original English speaker is audible underneath the Hindi/Kannada dubbed voice throughout the entire video**, and any English words spoken during unaligned gaps play at 40% volume!
- **Recommended Solution:**
  1. Default `preserve_background=False` when no vocal-removed background stem is available, OR
  2. Integrate genuine vocal/accompaniment stem separation (e.g., `demucs` `htdemucs` two-stems=`vocals` or spectral vocal suppression) so only the non-vocal background ambience/music stem is ducked and mixed under the dubbed voices.
- **Requirements:** Code change (default `preserve_background=False` or add optional `demucs` vocal separation).

#### Issue AUDIO-2: Double Time-Stretching Risk & Hard Truncation When Clamped at `1.15x`
- **Severity:** `Medium`
- **File & Function:**
  - [`services/tts/duration_controller.py:DurationController.fit_audio_to_duration`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py#L108-L118)
  - [`services/audio_assembly_service.py:AudioAssemblyService.assemble_audio`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L405-L431)
- **Evidence:**
  1. Look at `services/tts/duration_controller.py` lines 108–118:
     ```python
     elif len(y_stretched) > target_samples:
         if was_clamped and allow_pause_redistribution:
             fade_len = min(int(0.02 * sr), target_samples)
             y_final = y_stretched[:target_samples].copy()
     ```
     Because Indic translations (especially Kannada agglutinative words and polite Hindi verb endings) often take 20%–35% longer to speak than terse English phrases, when `raw_rate > 1.15`, `DurationController` clamps the stretch rate to `1.15x` and then **slices off the end of the audio at `y_stretched[:target_samples]`** with a 20ms fade-out! That **cuts off the last words/syllables of the translated sentence** before `AudioAssemblyService` even gets a chance to absorb trailing pauses!
  2. Then, if `AudioAssemblyService` applies `seg.speed_factor` again at line 408, the already-stretched chunk is time-stretched a second time.
- **Recommended Solution:** Do **not** hard-truncate `y_stretched[:target_samples]` inside `DurationController.fit_audio_to_duration()` when `was_clamped` is `True`! Instead, let `DurationController` output the full `1.15x` (or up to `1.25x`) stretched utterance without cutting off syllables, and let `AudioAssemblyService._plan_assembly_timeline()` absorb trailing silence/pauses (`pause_after`) or slightly shift the window so zero Hindi/Kannada words are ever chopped off mid-sentence.
- **Requirements:** Code change only.

---

## 11. Face Tracking, Active Speaker and Lip-Sync Audit

### 11.1 Current Implementation
- **Face Detection & Tracking:** [`VisualSpeakerTrackingService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py) uses OpenCV `FaceDetectorYN` (`models/checkpoints/face_detection_yunet_2023mar.onnx`) with Haar Cascade fallback (`models/haarcascade_frontalface_default.xml`), grouping detections across frames by IoU (`>= 0.30`, `MAX_FRAME_GAP = 15`).
- **Lip-Sync Synthesis:** [`LipSyncService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py) loads `Wav2Lip-SD-GAN.pt` onto CUDA, runs batched FP16 inference on $96 \times 96$ crops, upscales via Lanczos-4, and blends using [`MouthMaskGenerator.generate_mouth_mask()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L649) (feathered elliptical mask restricted to lower-middle mouth region: `y` in `[55%, ~90%]`, `x` within mouth corners, keeping eyes, forehead, nose, cheeks, and chin untouched).

### 11.2 Identified Face Tracking & Lip-Sync Issues

#### Issue LIP-1: Unconditional Centered Face Heuristic Applies Lip-Sync to Slides, B-Roll, and Off-Camera Frames
- **Severity:** `Critical`
- **File & Function:**
  - [`services/lipsync_service.py:OpenCVFaceDetector.detect_face_bbox`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L850-L857)
  - [`services/visual_speaker_tracking_service.py:VisualSpeakerTrackingService.detect_faces_in_frame`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L249-L258)
- **Evidence:**
  In both `detect_face_bbox()` and `detect_faces_in_frame()`, if neither YuNet nor Haar Cascade detects a human face, step 3 executes unconditionally:
  ```python
  # 3. If no cascade detection, apply default centered speaker heuristic
  if not boxes:
      box_w = int(w * 0.45)
      box_h = int(h * 0.45)
      x1 = max(0, (w - box_w) // 2)
      y1 = max(0, int(h * 0.15))
      x2 = min(w, x1 + box_w)
      y2 = min(h, y1 + box_h)
      boxes.append((x1, y1, x2, y2))
  ```
  Consequently:
  1. When a video shows presentation slides, screen recordings, B-roll scenery, or an off-screen narrator, the detector fabricates a fake face box in the center of the screen, and Wav2Lip synthesizes a floating mouth patch onto the slide or background!
  2. `FaceDetectionError` (`if detected_faces == 0:` at [`services/lipsync_service.py:1469`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1469)) can never trigger because every frame is counted as having a detected face.
- **Recommended Solution:** Remove the unconditional centered-box fabrication when no face is detected (`return None` in `detect_face_bbox()` and `return []` in `detect_faces_in_frame()`). Only interpolate across brief missed-detection gaps ($\le 15$ frames) when a real YuNet/Haar face was detected before and after the gap; leave non-face frames 100% untouched.
- **Requirements:** Code change only.

#### Issue LIP-2: `DubbingPipelineService` Visual Tracking Progress Callback Crashes with `AttributeError: 'DubbingPipelineService' object has no attribute 'broker'`
- **Severity:** `High`
- **File & Function:** [`services/dubbing_pipeline.py:DubbingPipelineService._run_pipeline_stages`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L917-L924)
- **Evidence:**
  ```python
  def on_tracking_progress(cur_f: int, tot_f: int, pct: int):
      self.broker.publish(
          job_id,
          "VISUAL_TRACKING_PROGRESS",
          f"Tracking visible faces: frame {cur_f}/{tot_f} ({pct}%)",
          payload={"status": PipelineStage.DETECTING_SPEAKERS, "current_frame": cur_f, "total_frames": tot_f, "percentage": pct}
      )
  ```
  `DubbingPipelineService` has no `self.broker` attribute (it uses `self._emit_event(...)` which calls `PipelineEventBroker.publish(evt)`). On every progress tick in `track_video_faces`, `on_tracking_progress` raises `AttributeError`, which `track_video_faces` swallows (`except Exception: pass` at line 388), so live visual tracking progress is never emitted to the UI or database.
- **Recommended Solution:** Replace `self.broker.publish(...)` in `on_tracking_progress` with `self._emit_event(job_id=job_id, event_type="VISUAL_TRACKING_PROGRESS", message=..., progress=36 + int(pct * 0.04), payload=...)`.
- **Requirements:** Code change only.

#### Issue LIP-3: `LipSyncService.generate_lipsync()` Bypasses `get_active_speaker_association_at_timestamp()` and Uses Naive Overlap Matching
- **Severity:** `High`
- **File & Function:**
  - [`services/lipsync_service.py:LipSyncService.generate_lipsync`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1537-L1561)
  - [`services/visual_speaker_tracking_service.py:associate_speakers_with_visual_tracks`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L474-L592)
- **Evidence:**
  1. When two speakers are co-present on screen continuously (e.g., an interview or podcast), both `FACE_TRACK_01` (Person A) and `FACE_TRACK_02` (Person B) are visible in every frame (`100%` temporal overlap with both `SPEAKER_00` and `SPEAKER_01` speech turns).
  2. Look at `associate_speakers_with_visual_tracks()` in [`services/visual_speaker_tracking_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L507-L512): it scores speaker-to-track association purely by **frame presence overlap** (`if f in v_track.detections: dur_overlap += ...`), **NOT by visual mouth-motion / lip-aperture variance during that speaker's audio turn**! If both people sit on screen for the whole video, `track_active_frames` is identical for both tracks, so Speaker-to-Face assignment is an arbitrary tie-break!
  3. Furthermore, `LipSyncService.generate_lipsync()` (lines 1537–1561) does not call `get_active_speaker_association_at_timestamp()`, bypassing the overlapping-speech and low-confidence safety gates.
- **Recommended Solution:**
  1. In `VisualSpeakerTrackingService`, measure **visual mouth/lower-face pixel motion energy** (frame-to-frame optical flow or pixel variance in the lower-third of each face bbox) during each frame, and correlate visual mouth motion with acoustic speech turns to accurately associate `SPEAKER_00` and `SPEAKER_01` with their true physical face tracks when multiple faces are co-present.
  2. Call `visual_speaker_tracking_service.get_active_speaker_association_at_timestamp()` inside `LipSyncService.generate_lipsync()` so low-confidence and ambiguous overlapping turns safely skip mouth modification.
- **Requirements:** Code change only.

---

## 12. Long-Video Segmentation Audit

### 12.1 Current Implementation
- **Timeline Partitioner:** [`GlobalTimelineService.compute_partitions()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py#L89-L155) splits videos up to 25 minutes (`1500s`) into `600s` (10-minute) partitions (`dubbed_part_01.mp4`, `dubbed_part_02.mp4`, `dubbed_part_03.mp4`).
- **Execution in Pipeline:** [`DubbingPipelineService._run_pipeline_stages()`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1257-L1445)

### 12.2 Identified Long-Video Segmentation Issues

#### Issue SEG-1: Bare `"ffmpeg"` / `"ffprobe"` Subprocess Calls Break Partition Slicing, Concatenation, Quality Preprocessing, and Audio Mastering on Windows
- **Severity:** `Critical`
- **File & Function:**
  1. [`services/dubbing_pipeline.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1298) (lines 1298, 1309, 1418, 1429 — partition slicing & concat; lines 222, 274, 337, 411 — audio/video validation)
  2. [`services/quality_profile.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py#L217) (line 217 `get_video_stream_info` `"ffprobe"`, line 363 `prepare_processing_video` `"ffmpeg"`)
  3. [`services/audio_assembly_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L672) (lines 672, 683 `verify_assembled_audio`)
  4. [`services/timing_aligner.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/timing_aligner.py#L435) (line 435 `_time_stretch_audio`)
  5. [`services/vad_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/vad_service.py#L391) (line 391 `_standardize_audio`)
  6. [`services/lipsync_service.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1047) (line 1047 `check_environment_compatibility`)
  7. [`services/tts/providers/edge_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/edge_provider.py#L193) (line 193) & [`services/tts/providers/gtts_provider.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/providers/gtts_provider.py#L83) (line 83)
  8. [`services/incremental_pipeline_orchestrator.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/incremental_pipeline_orchestrator.py#L466) (lines 466, 548)
- **Empirical Evidence:**
  Running `subprocess.run(["ffmpeg", "-version"])` and `subprocess.run(["ffprobe", "-version"])` in `.venv` returns `returncode = 1` because `C:\Users\User\AppData\Local\Programs\Python\Python312\Scripts\ffmpeg.EXE` is a broken `panda3d_tools` shim on the Windows `PATH`, while the working FFmpeg 7.1 binary is at `.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe`.
  For any video $> 10\text{ minutes}$ (`len(partitions) > 1`), `dubbing_pipeline.py` lines 1298 and 1309 execute bare `"ffmpeg"` without checking `returncode`, failing to create `part_01_src.mp4` and `part_01_aud.wav`, which immediately crashes `self.lipsync.process()` with `InvalidInputVideoError: Input video file not found`!
- **Recommended Solution:** Create a single centralized utility (e.g., `utils/ffmpeg_utils.py` or `AudioExtractorService.get_ffmpeg_executable()`) that always resolves and caches the verified working `ffmpeg` binary (falling back to `imageio_ffmpeg.get_ffmpeg_exe()`) and replaces bare `"ffmpeg"` / `"ffprobe"` across all 8 modules.
- **Requirements:** Code change only.

#### Issue SEG-2: Fixed 600.0s Partition Boundaries Cut Across Active Sentences
- **Severity:** `Low`
- **File & Function:** [`services/global_timeline_service.py:GlobalTimelineService.compute_partitions`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py#L89-L155)
- **Evidence:** `compute_partitions()` splits strictly at `600.0s` and `1200.0s` without checking whether a speech segment straddles `t = 600.0s`. If a speaker is mid-word at `600.0s`, the video slice cuts mid-utterance.
- **Recommended Solution:** Snap partition cut points (`~600s`, `~1200s`) to the nearest detected silence/pause interval (`>= 250ms`) within $\pm 15\text{ seconds}$ of the nominal 10-minute mark.
- **Requirements:** Code change only.

---

## 13. Licensing and Commercial Readiness Audit

[`ModelLicenseRegistry`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/model_license_registry.py) implements dual-mode (`academic` vs `commercial`) compliance checks. Below is the verified legal status of every model/service in the codebase:

| Component | Model / Service | Actual License | Commercial Use Allowed? | Audit Finding |
| :--- | :--- | :--- | :---: | :--- |
| **ASR** | `Systran/faster-whisper-base` (OpenAI Whisper + CTranslate2) | MIT License | ✅ **YES** | Fully cleared for commercial and academic use. |
| **Translation (Default)** | `facebook/nllb-200-distilled-600M` | **CC-BY-NC-4.0** (Meta Non-Commercial) | ❌ **NO** | Restricted to non-commercial research. Blocked when `DEPLOYMENT_MODE=commercial`. |
| **Translation (Commercial)** | `Helsinki-NLP/opus-mt-en-hi` & `opus-mt-en-dra` | CC-BY-4.0 / Apache-2.0 | ✅ **YES** | Commercially cleared, but `opus-mt-en-dra` is currently broken for Kannada (missing `>>kan<<` token; see `TRANS-3`). |
| **TTS (Actual Runtime)** | `edge-tts` (Microsoft Edge Consumer WebSocket) & `gTTS` (Google Translate Endpoint) | Unofficial Consumer Web Service ToS | ⚠️ **NO (Without Paid Cloud API Key)** | **Unflagged in `ModelLicenseRegistry`:** `edge-tts` is not registered in `ModelLicenseRegistry`, and `ModelLicenseRegistry` claims `indic_tts_fastpitch` (MIT/CC-BY-4.0) is used when `edge-tts`/`gTTS` actually generate the audio. |
| **Face Detection** | OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) | Apache-2.0 / MIT | ✅ **YES** | Fully cleared for commercial use. |
| **Lip-Sync (Default)** | `Wav2Lip-SD-GAN.pt` (Trained on Oxford/BBC LRS2) | **Oxford LRS2 Non-Commercial Academic License** | ❌ **NO** | Pretrained weights are non-commercial only. In `DEPLOYMENT_MODE=commercial`, [`LipSyncService`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1377) disables neural lip-sync and muxes audio only (`modifies_mouth_pixels=False`). |

---

## 14. Dataset and Model Gap Analysis

### 14.1 Dataset Inventory Audit
Inspection of [`datasets/dataset_registry.json`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/datasets/dataset_registry.json) and [`services/datasets/dataset_manager.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/datasets/dataset_manager.py):
- Although `datasets/dataset_registry.json` lists 8 datasets (`kathbath`, `flores200_en_hi_kn`, `samanantar_en_hi_kn_samples`, `librispeech_mini_test`, `indic_speech_en_in_eval`, `ami_mini_diarization`, `indictts_hi_kn_samples`, `dubsync_heldout_multicondition`) with `"download_status": "ready"`, [`services/datasets/kathbath_adapter.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/datasets/kathbath_adapter.py) and [`services/datasets/indic_tts_adapter.py`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/datasets/indic_tts_adapter.py) actually generate **synthetic sine-wave / local sample manifests** in `temp/datasets/` rather than full downloaded AI4Bharat corpora.
- **Important:** DubSync AI is an inference pipeline using pretrained models; it does **not** require downloading multi-gigabyte training corpora to dub videos. However, evaluation scripts must not claim synthetic manifests are full external benchmark corpora.

### 14.2 Complete Summary Table of All 16 Identified Issues

| ID | Severity | Subsystem | Exact File & Function | Summary of Problem | Requires New Model / Dependency / Hardware? |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **SEG-1** | **Critical** | FFmpeg / Preprocessing / Segmentation | [`services/quality_profile.py:217,363`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/quality_profile.py#L217)<br>[`services/dubbing_pipeline.py:1298,1418`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1298) (+6 files) | Bare `"ffmpeg"` / `"ffprobe"` calls hit broken system `panda3d_tools` shim (`rc=1`) instead of `.venv` `imageio_ffmpeg` binary, bypassing quality scaling and breaking >10m slicing. | **No** (Code fix using bundled `imageio_ffmpeg`) |
| **TTS-1** | **Critical** | Hindi & Kannada TTS | [`services/indic_tts_service.py:213-250`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/indic_tts_service.py#L213-L250) | Zero local neural TTS models exist; relies 100% on online `edge-tts` / `gTTS` while logging `"cuda"` in telemetry. | **Optional** (Add local `mms-tts-hin`/`mms-tts-kan` or `indic-parler-tts` for offline GPU TTS; fix telemetry) |
| **AUDIO-1** | **Critical** | Audio Assembly / Background Mix | [`services/dubbing_pipeline.py:1138-1140`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L1138-L1140)<br>[`services/audio_assembly_service.py:264-325`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/audio_assembly_service.py#L264-L325) | `preserve_background=True` ducks raw unseparated English audio (`-17 dB`) and mixes original English voices underneath dubbed Hindi/Kannada voices. | **No** (Disable raw English bleed by default, or use spectral/Demucs vocal removal) |
| **LIP-1** | **Critical** | Face Detection / Lip-Sync | [`services/lipsync_service.py:850-857`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L850-L857)<br>[`services/visual_speaker_tracking_service.py:249-258`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L249-L258) | Unconditional centered face box fallback (`45%x45%`) when no face is detected causes Wav2Lip to synthesize mouths on slides, B-roll, and backgrounds. | **No** (Code fix) |
| **LIP-2** | **High** | Visual Tracking Progress | [`services/dubbing_pipeline.py:918`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L918) | `self.broker.publish(...)` raises `AttributeError` on every progress tick during Stage 5b face tracking. | **No** (Code fix) |
| **LIP-3** | **High** | Active Speaker Association | [`services/visual_speaker_tracking_service.py:474-592`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/visual_speaker_tracking_service.py#L474-L592)<br>[`services/lipsync_service.py:1537-1561`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1537-L1561) | Co-present speakers are associated by frame presence rather than visual mouth motion, and `generate_lipsync` bypasses `get_active_speaker_association_at_timestamp()`. | **No** (Code fix adding mouth-ROI motion correlation) |
| **TRANS-1** | **High** | Custom Dictionary & Translation | [`services/dubbing_pipeline.py:969-995`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L969-L995) | Pre-translation replacement injects Devanagari/Kannada script into English text before NLLB-200 (`src_lang="eng_Latn"`). | **No** (Code fix) |
| **TRANS-2** | **High** | Translation Refinement | [`services/translator_service.py:269-387`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/translator_service.py#L269-L387) | `_refine_conversational_translation()` relies on hardcoded test-sentence regexes instead of generalizable translation rules. | **No** (Code fix) |
| **TRANS-3** | **High** | Commercial Kannada Translation | [`services/providers/translation/commercial_provider.py:61-123`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/providers/translation/commercial_provider.py#L61-L123) | `Helsinki-NLP/opus-mt-en-dra` is called without the required `>>kan<<` target token (or falls back to untranslated English). | **No** (Code fix; `opus-mt-en-dra` is already cached in `~/.cache/huggingface/hub`) |
| **DIAR-1** | **High** | Speaker Diarization | [`services/diarization_service.py:86-266`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/diarization_service.py#L86-L266) | `pyannote.audio` is not installed; always falls back to 1.5s window Librosa MFCC clustering on CPU. | **Optional** (Improve spectral/pitch diarization in-place or add Apache-2.0 ECAPA-TDNN speaker embeddings) |
| **HW-1** | **High** | CUDA / cuDNN Performance | [`services/device_manager.py:64-65`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/device_manager.py#L64-L65)<br>[`services/lipsync_service.py:1187,1601`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/lipsync_service.py#L1187) | `torch.backends.cudnn.enabled = False` is forced globally on Windows, slowing down Wav2Lip GPU convolutions. | **No** (Code fix) |
| **AUDIO-2** | **Medium** | Duration Control / Pacing | [`services/tts/duration_controller.py:108-118`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/tts/duration_controller.py#L108-L118) | When speech rate is clamped at `1.15x`, `y_stretched[:target_samples]` truncates the end of longer Hindi/Kannada sentences before pause absorption. | **No** (Code fix) |
| **DIAR-2** | **Medium** | Speaker Reference Audio | [`services/dubbing_pipeline.py:880-887`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L880-L887)<br>[`services/voice_cloning/voice_profile_service.py:43`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/voice_cloning/voice_profile_service.py#L43) | Passes full un-sliced multi-speaker `raw_audio_path` to `VoiceProfileService` for every speaker. | **No** (Code fix slicing speaker-specific reference audio) |
| **HW-2** | **Medium** | VRAM Lifecycle Management | [`services/dubbing_pipeline.py:444-458`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/dubbing_pipeline.py#L444-L458) | ASR, NLLB-200, and Wav2Lip models stay resident in VRAM simultaneously without stage offloading. | **No** (Code fix) |
| **ASR-1** | **Medium** | ASR Accuracy | [`services/asr_service.py:55-66`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L55-L66) | `WHISPER_MODEL_SIZE=base` (74M params) has limited accuracy on fast Indian English and technical terms. | **Optional** (`faster-whisper-small` or `large-v3-turbo`) |
| **ASR-2 / SEG-2** | **Low** | Accent Metadata & Partition Cut | [`services/asr_service.py:140`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/asr_service.py#L140)<br>[`services/global_timeline_service.py:89`](file:///c:/Users/User/OneDrive/Desktop/projects/DubSync%20AI/services/global_timeline_service.py#L89) | `estimate_accent_metadata()` is a static stub; `compute_partitions()` cuts strictly at `600.0s` instead of snapping to a silence boundary. | **No** (Code fix) |

---

## 15. Prioritized Implementation Roadmap for Prompts 8–10

### Prompt 8 — Core Backend & Audio/Speech Pipeline Hardening (FFmpeg, ASR, Diarization, Translation, TTS, Audio Assembly)
1. **Unify FFmpeg / Media Probing Resolution (`SEG-1`):**
   - Create a central `get_ffmpeg_exe()` / media info helper using `.venv`'s `imageio_ffmpeg` binary (`ffmpeg-win-x86_64-v7.1.exe`) and OpenCV/soundfile fallbacks where `ffprobe` is absent, fixing `services/quality_profile.py`, `services/dubbing_pipeline.py`, `services/audio_assembly_service.py`, `services/timing_aligner.py`, `services/vad_service.py`, `services/lipsync_service.py`, `services/tts/providers/`, and `services/incremental_pipeline_orchestrator.py`.
2. **Eliminate "Ghost English Voice Bleed" & Syllabic Truncation (`AUDIO-1`, `AUDIO-2`):**
   - Fix `AudioAssemblyService` so unseparated English speech is never mixed underneath dubbed Hindi/Kannada dialogue (use vocal-suppressed ambient bed or clean silence during speech turns).
   - Remove hard `y_stretched[:target_samples]` truncation in `DurationController.fit_audio_to_duration()` when clamped, allowing `AudioAssemblyService` to absorb natural trailing pauses (`pause_after`) or expand tempo smoothly up to `1.25x` without cutting off Hindi/Kannada word endings.
3. **Fix Pre-Translation Dictionary Injection & Kannada Commercial Translation (`TRANS-1`, `TRANS-2`, `TRANS-3`):**
   - Preserve English sentence integrity for NLLB-200 (`eng_Latn`) using placeholder/post-translation glossary enforcement so technical terms and proper nouns translate cleanly into Hindi and Kannada.
   - Add the required `>>kan<<` target token to `CommercialTranslationProvider` (`Helsinki-NLP/opus-mt-en-dra`) so commercial-mode Kannada translation outputs valid Kannada script.
4. **Upgrade Speaker Diarization, Reference Slicing & Multi-Speaker TTS Differentiation (`DIAR-1`, `DIAR-2`, `TTS-1`):**
   - Extract per-speaker isolated reference audio WAVs (`<spk_id>_reference.wav`).
   - Enhance acoustic speaker clustering with pitch ($F_0$), formant/spectral envelope, and energy-weighted VAD sub-segments.
   - Ensure distinct, natural Hindi and Kannada multi-speaker voices (`hi_male_01/02`, `hi_female_01/02`, `kn_male_01/02`, `kn_female_01/02`) with honest telemetry reporting.

### Prompt 9 — Visual Face Tracking, Active-Speaker Lip-Sync & GPU Performance Optimization
1. **Remove Fake Centered Face Box Heuristic on Non-Face Frames (`LIP-1`):**
   - Ensure frames without detected faces (slides, B-roll, off-screen speakers) return `None` / `[]` and remain 100% unmodified.
2. **Fix Visual Tracking Progress Callback & Active-Speaker Mouth-Motion Correlation (`LIP-2`, `LIP-3`):**
   - Fix `on_tracking_progress` in `services/dubbing_pipeline.py:918` to use `self._emit_event(...)`.
   - Add mouth-ROI visual motion energy correlation to `VisualSpeakerTrackingService.associate_speakers_with_visual_tracks()` so co-present speakers are matched to the face whose lips are actually moving during each speech turn.
   - Wire `get_active_speaker_association_at_timestamp()` into `LipSyncService.generate_lipsync()`.
3. **Enable cuDNN Acceleration & Stage-Wise VRAM Management on RTX 3050 (`HW-1`, `HW-2`):**
   - Re-enable `torch.backends.cudnn.enabled = True` (with safe fallback) for faster Wav2Lip FP16 inference and add stage-level GPU cache management.
4. **Silence-Aware Long-Video Partitioning (`SEG-2`):**
   - Snap 10-minute partition boundaries (`~600s`, `~1200s`) to the nearest natural pause (`>= 250ms`) and verify end-to-end FFmpeg slicing and concatenation.

### Prompt 10 — End-to-End Verification, Real-Video Benchmarks & Final Production Sign-Off
1. Run full unit, integration, and real-video Hindi (`hi`) and Kannada (`kn`) dubbing benchmarks on the RTX 3050 GPU.
2. Verify zero regressions across all frontend and backend test suites.

