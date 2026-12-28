# DubSync AI — Commercial Provider & Licensing Matrix

**Document Version:** 2.0.0  
**Compliance Standard:** ISO/IEC 5230 (OpenChain Open Source License Compliance)  
**Target Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.4, FP16)  
**Status Date:** October 3, 2026

---

## 1. Comprehensive Component Matrix

| Component | Current Provider | Academic Provider | Commercial Provider | Actual Model / Engine | Checkpoint / Artifact ID | Code License | Weight License | Dataset Restrictions | Commercial Inference? | Commercial Redistribution? | CUDA? | Fallback Provider | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASR (Speech-to-Text)** | `FasterWhisperASRProvider` | Faster-Whisper Base | `FasterWhisperASRProvider` | OpenAI Whisper / Faster-Whisper | `model.bin` (Base/Small) | MIT | Apache-2.0 / MIT | None (Open Web Corpus) | **YES** | **YES** | Yes (FP16) | Standard Whisper / Fallback Segment | **CLEARED** |
| **VAD (Voice Activity)** | `SileroVADProvider` | Silero VAD | `SileroVADProvider` | Silero VAD | `silero_vad.onnx` | MIT | MIT | None | **YES** | **YES** | Yes | Energy-based VAD | **CLEARED** |
| **Speaker Diarization** | `AcousticClusteringDiarizationProvider` | PyAnnote 3.1 / Acoustic | `AcousticClusteringDiarizationProvider` | Local Acoustic Clustering + MFCC/Embeddings | Local Algorithmic Clustering | MIT / BSD | MIT / BSD | None | **YES** | **YES** | Yes | Single Speaker Baseline | **CLEARED** |
| **Speaker Diarization (Neural)** | `PyAnnoteDiarizationProvider` | `pyannote/speaker-diarization-3.1` | *Disabled in Commercial* | PyAnnote 3.1 Neural Pipeline | Gated HF Weights | MIT | Gated / Academic terms | VoxCeleb / DIHARD | **REVIEW_REQUIRED** | **NO** | Yes | Acoustic Clustering | **REVIEW_REQUIRED** (Academic Only) |
| **Speaker Embedding** | `SpeakerEmbeddingService` | ResNet-34 / MFCC 64-dim | `SpeakerEmbeddingService` | Acoustic Embedding Extractor | Local 64-dim Vector | MIT | MIT | None | **YES** | **YES** | Yes | MFCC Mean Vector | **CLEARED** |
| **Machine Translation (Academic)** | `NLLBTranslationProvider` | NLLB-200-Distilled-600M | *Blocked in Commercial* | Meta NLLB-200 | `facebook/nllb-200-distilled-600M` | CC-BY-NC 4.0 | **CC-BY-NC 4.0** | Non-Commercial Meta Terms | **NO** | **NO** | Yes (FP16) | Dictionary Normalization | **BLOCKED** for Commercial |
| **Machine Translation (Commercial)** | `CommercialTranslationProvider` | NLLB-200 | `CommercialTranslationProvider` | OPUS-MT / MarianMT (`opus-mt-en-hi`, `opus-mt-en-mul`) | `Helsinki-NLP/opus-mt-en-hi` | Apache-2.0 | **CC-BY 4.0** | Open Parallel Alignments | **YES** | **YES** | Yes (FP16) | Custom Dictionary Normalizer | **CLEARED** |
| **Neural TTS Synthesis** | `IndicTTSProvider` | AI4Bharat Indic-TTS | `IndicTTSProvider` | Indic-TTS (FastSpeech2 + HiFi-GAN) | `hindi_fastspeech2.pt`, `hifigan_hi.pt` | CC-BY 4.0 | **CC-BY 4.0** | Curated Indian Speech Corpus | **YES** | **YES** | Yes (FP16) | gTTS / Silence Padding | **CLEARED** |
| **Voice Assignment / Cloning** | `VoiceProfileService` | Acoustic Profile Matching | `VoiceProfileService` (Consent Gated) | Speaker-Consistent Voice Assignment | Predefined Studio Profiles | MIT | CC-BY 4.0 | None (Studio Voice Assets) | **YES** (Assignment) / **Gated** (Cloning) | **YES** | No | Default Studio Profile | **CLEARED** (Consent Required for Cloning) |
| **Lip-Sync (Academic Neural)** | `Wav2LipProvider` | Wav2Lip-SD-GAN | *Blocked in Commercial* | Wav2Lip + Wav2Lip-GAN | `Wav2Lip-SD-GAN.pt`, `s3fd.pth` | MIT | **Non-Commercial EULA** (BBC LRS2) | Oxford BBC LRS2 EULA | **NO** | **NO** | Yes (FP16) | Audio-Sync Compositor | **BLOCKED** for Commercial |
| **Lip-Sync (Commercial Compositor)**| `CommercialAudioSyncCompositor` | Zero-Drift Compositor | `CommercialAudioSyncCompositor` | FFmpeg Audio/Video Multiplexer | FFmpeg 6.x / 7.x Executable | LGPL 2.1 / GPL | LGPL 2.1 / Apache-2.0 | N/A (Video Stream Muxer) | **YES** | **YES** | No | FFmpeg Copy Stream | **CLEARED** (Audio-Sync Stream Only) |
| **Lip-Sync (Commercial Neural)** | `CommercialNeuralLipSyncProvider` | Wav2Lip | `CommercialNeuralLipSyncProvider` | In-House Enterprise Viseme GAN | Enterprise Cleared Weights | Apache-2.0 | Permissive Enterprise | Permissive Synthetic Data | **YES** (When Cleared) | **YES** | Yes (Target) | `CommercialAudioSyncCompositor` | **UNAVAILABLE** (No Cleared Weights Mounted) |
| **Audio Assembly & Pacing** | `TimingAligner` / `DurationController` | Master Audio Assembly | `TimingAligner` / `DurationController` | Phase Vocoder / DTW Pacing Controller | Algorithmic Pacing Engine | MIT / BSD | MIT / BSD | N/A | **YES** | **YES** | Yes | Linear Interpolation | **CLEARED** |
| **Video Processing & Slicing**| `VideoPreprocessor` / `GlobalTimelineService` | 25-Min Slicing Engine | `VideoPreprocessor` / `GlobalTimelineService` | FFmpeg Stream Slicer & Reassembly | FFmpeg Executable | LGPL 2.1 | LGPL 2.1 | N/A | **YES** | **YES** | No | Single Segment Pass | **CLEARED** |

---

## 2. Summary of Gating Policies

1. **Academic Mode (`DEPLOYMENT_MODE=academic`):**
   - Permits all research models including `Wav2Lip-SD-GAN.pt` and `NLLB-200-Distilled-600M`.
   - Used for research validation, academic benchmarking, and non-commercial evaluations.

2. **Commercial Mode (`DEPLOYMENT_MODE=commercial`):**
   - Automatically blocks `Wav2Lip-SD-GAN.pt` and `NLLB-200-Distilled-600M` at initialization time.
   - Throws `CommercialLicenseViolationError` if any non-commercial checkpoint is invoked.
   - Routes translation to `CommercialTranslationProvider` (OPUS-MT / CC-BY 4.0).
   - Routes lip-sync to `CommercialAudioSyncCompositor` unless enterprise-cleared neural weights are mounted (`COMMERCIAL_LIPSYNC_STATUS=CLEARED`).
   - Requires explicit `voice_consent_status == "authorized"` before executing any voice cloning features.
