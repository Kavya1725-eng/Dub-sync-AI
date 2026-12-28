# DubSync AI - Model & Dataset License Audit

## Overview
This document provides a comprehensive legal and technical audit of all AI/ML models, checkpoints, and training datasets utilized or evaluated within DubSync AI. 

DubSync AI maintains a strict policy regarding license compliance:
- Models with research-only restrictions are strictly isolated to **Research/Academic Mode**.
- Commercial deployment requires explicit clearance of code, model weights, and training datasets.
- No non-commercial model will be silently invoked in a commercial environment.

---

## 1. Complete Model Inventory & Licensing Audit

| Pipeline Component | Active Model / Checkpoint | Code License | Checkpoint / Weights License | Dataset License Terms | Commercial Permission | Windows & CUDA Compatibility | Status in DubSync AI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASR (Transcription)** | Faster-Whisper (`base` / `small` / `medium`) | MIT License | MIT (OpenAI Whisper weights ported via CTranslate2) | Public domain / Diverse web audio | **APPROVED for Commercial Use** | Windows 11, CUDA 12.4 (cuDNN 9.1) | **Active Primary Engine** |
| **Translation (MT)** | NLLB-200 (`nllb-200-distilled-600M`) | MIT License | CC-BY-NC 4.0 / Research | FLORES-200, CCMatrix | **Research Cleared; Commercial Requires Meta Grant / Custom Model** | PyTorch CUDA 12.4 FP16 | **Active Primary Engine** |
| **Voice Activity Detection** | WebRTC VAD + Librosa | BSD-3-Clause / ISC | N/A (Algorithmic & DSP) | N/A | **APPROVED for Commercial Use** | Windows 11, CPU/DSP | **Active Primary Engine** |
| **Speaker Diarization** | PyAnnote Audio / Audio Embeddings | MIT License | CC-BY-NC 4.0 (Pretrained Checkpoints) | VoxCeleb / DIHARD | **Research Cleared; Commercial Requires Custom Fine-tune** | PyTorch CUDA 12.4 | **Active Primary Engine** |
| **TTS Synthesis (Indic)** | Indic-TTS / AI4Bharat Indic-TTS / gTTS | MIT / Apache 2.0 | Apache 2.0 / Permissive | IndicVoices / Permissive Corpus | **APPROVED for Research & Commercial** | PyTorch / Python API | **Active Primary Engine** |
| **TTS Synthesis (Cloning)** | XTTS-v2 / Coqui TTS | MPL-2.0 | Coqui Public Model License (CPML - Non-Commercial) | Multi-speaker audio | **Research Mode Only** (Requires Consent Gate) | CUDA 12.4 | **Architecture Defined** |
| **Lip Synchronization** | Wav2Lip-GAN (`Wav2Lip-SD-GAN.pt`) | MIT License | Non-Commercial (Restricted by LRS2 dataset terms) | LRS2 (BBC Broadcasts, Non-Commercial) | **Research Mode Only** | Windows 11, CUDA 12.4 (RTX 3050 Optimized) | **Active Primary Engine** |
| **Advanced Lip-Sync** | Sync-3 / LatentSync | Apache 2.0 (LatentSync) | CC-BY-NC 4.0 | VoxCeleb2 / HDTF | **Research Mode Only** | Requires High VRAM (12GB+) | **Provider Interface Defined** |

---

## 2. Voice Cloning Safety & Authorization Controls

1. **User Authorization Gate**:
   - Voice cloning is strictly gated by `voice_consent_status="authorized"`.
   - Users must explicitly declare authorization to reproduce the voice profile of the speaker.
   - Unauthorized cloning or impersonation is blocked in application routes.

2. **Global Speaker Identity Integrity**:
   - Voice profiles are generated **once** per video across the unified 25-minute timeline (`GLOBAL_SPEAKER_00`, `GLOBAL_SPEAKER_01`).
   - Slices and segments reuse the exact same profile to guarantee consistency without vocal drift.

---

## 3. Commercial Deployment Policy

- If `DEPLOYMENT_MODE=commercial` is set in configuration, DubSync AI will:
  1. Permit: Faster-Whisper ASR, Indic-TTS / gTTS, WebRTC VAD, Custom Dictionary Normalization, and FFmpeg Video Processing.
  2. For Lip Sync: Use commercially cleared checkpoints or fall back to high-fidelity audio-synchronized video output (`is_fallback=True`, `sync_label="audio-synchronized output"`).
  3. Prohibit: Unlicensed Wav2Lip-GAN or CPML checkpoints.

---

## 4. Verification & Audit Date
- **Audit Date**: 2026-10-02
- **Auditor**: DubSync AI Engineering Team
- **Compliance Status**: Compliant with Academic & Research Distribution guidelines.
