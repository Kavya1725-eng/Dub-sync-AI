# DubSync AI — Comprehensive Commercial Model & Checkpoint License Audit

**Document Version:** 2.0 (Production-Readiness Compliance Edition)  
**Audit Date:** 2026-10-03  
**Audited By:** DubSync AI Core Engineering Team  
**Compliance Standard:** ISO/IEC 5230 (OpenChain Open Source License Compliance)  

---

## Executive Summary & Licensing Governance

DubSync AI enforces a strict multi-tiered licensing governance model:

1. **Dual Deployment Modes (`DEPLOYMENT_MODE`)**:
   - **`COMMERCIAL` Mode**: Permits **only** models, checkpoints, and dependencies with verified permissive licenses (e.g. MIT, Apache-2.0, BSD-3-Clause, CC-BY-4.0). Automatically blocks or replaces restricted research-only weights.
   - **`ACADEMIC` / Research Mode**: Allows research-only checkpoints (e.g., Wav2Lip trained on Oxford LRS2, NLLB-200 CC-BY-NC 4.0, XTTS-v2 CPML) for non-commercial benchmarking and academic evaluation.

2. **Strict Verification Policy**:
   - Public accessibility on GitHub or Hugging Face does **NOT** imply commercial clearance.
   - Training dataset restrictions supersede code licenses.
   - If a model is marked `NON_COMMERCIAL` or `REVIEW_REQUIRED`, the pipeline fails safely with an explicit error message instead of silently executing an unlicensed checkpoint in commercial mode.

---

## 1. Full Component License Matrix

The table below records the complete audit of every model, checkpoint, dataset, and runtime dependency used across DubSync AI.

| Component Name | Exact Repository / Model ID | Exact Checkpoint Filename | Source URL | Model / Dataset License | Commercial Use Permitted? | Redistribution Permitted? | Derivative Products Permitted? | Attribution Requirements | Restrictions / Prohibitions | Official Evidence / Source | Current Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASR (Speech Recognition)** | `SYSTRAN/faster-whisper` (wrapping `openai/whisper`) | `model.bin` / `vocabulary.json` (`base`, `small`, `medium`, `large-v3` CTranslate2 format) | https://github.com/SYSTRAN/faster-whisper | MIT License (faster-whisper) / MIT (OpenAI Whisper) / Apache-2.0 (CTranslate2) | **YES** | **YES** | **YES** | Include MIT copyright notices of OpenAI & Systran | Standard MIT disclaimer of warranty | OpenAI Whisper LICENSE (MIT), Systran faster-whisper LICENSE (MIT) | `PERMITTED` |
| **VAD (Voice Activity Detection)** | `webrtcvad` / WebRTC Native DSP | N/A (Algorithmic / C extension) | https://github.com/wiseman/py-webrtcvad | BSD 3-Clause License | **YES** | **YES** | **YES** | Retain BSD copyright notice | None | WebRTC project BSD-3-Clause | `PERMITTED` |
| **Audio DSP & Feature Extraction** | `librosa` / `soundfile` / `scipy` | N/A (Python libraries) | https://github.com/librosa/librosa | ISC License (librosa), BSD 3-Clause (soundfile), LGPL 2.1 (libsndfile) | **YES** | **YES** | **YES** | Retain copyright notice | Comply with libsndfile LGPL dynamic linking | librosa LICENSE.md (ISC), libsndfile LGPL | `PERMITTED` |
| **Audio/Video Multiplexing & I/O** | `FFmpeg` (CLI subprocess) | `ffmpeg.exe` / `ffprobe.exe` | https://ffmpeg.org | LGPL v2.1+ (or GPL v3 if non-free filters enabled) | **YES** | **YES** | **YES** | Note FFmpeg usage; provide source of FFmpeg if redistributing binaries | Dynamic linking / CLI invocation only; do not statically link GPL components | FFmpeg Legal and Licensing (ffmpeg.org/legal.html) | `PERMITTED` |
| **Acoustic Speaker Diarization** | Local Acoustic Clustering (`SpeakerDiarizationService`) | N/A (Algorithmic MFCC + Spectral Centroid + Scikit-Learn Agglomerative Clustering) | Internal Engine / `scikit-learn` | BSD 3-Clause (scikit-learn) | **YES** | **YES** | **YES** | Retain BSD copyright | None | Scikit-learn LICENSE (BSD-3-Clause) | `PERMITTED` |
| **Neural Speaker Diarization** | `pyannote/speaker-diarization-3.1` | `pytorch_model.bin` / gated HF repository | https://huggingface.co/pyannote/speaker-diarization-3.1 | MIT License (code) / Gated Model Card (HuggingFace Terms) | **YES (with Terms)** | **CONDITIONAL** | **YES** | Cite pyannote.audio paper (Bredin et al.) | User must accept HuggingFace model access terms and provide HF token | pyannote.audio HuggingFace Model Card | `REVIEW_REQUIRED` |
| **NMT Translation (Academic Engine)** | `facebook/nllb-200-distilled-600M` | `pytorch_model.bin` (Meta AI) | https://huggingface.co/facebook/nllb-200-distilled-600M | CC-BY-NC 4.0 / Meta Non-Commercial Research License | **NO** | **YES (Non-commercial)** | **YES (Non-commercial)** | Cite Goyal et al. (2022) / Meta AI NLLB team | Non-commercial research and evaluation use only. Commercial revenue-generating use requires Meta commercial license grant. | Meta AI NLLB Model Card & Research License | `NON_COMMERCIAL` |
| **NMT Translation (Commercial Engine)** | `Helsinki-NLP/opus-mt-en-hi` & `Helsinki-NLP/opus-mt-en-mul` / MarianMT | `pytorch_model.bin` (OPUS-MT / Marian) | https://huggingface.co/Helsinki-NLP | CC-BY 4.0 / Apache-2.0 | **YES** | **YES** | **YES** | Attribute OPUS Project / Tiedemann et al. | None beyond standard attribution | OPUS-MT Model Cards & CC-BY 4.0 Terms | `PERMITTED` |
| **Indic TTS Synthesis (Neural)** | `AI4Bharat/Indic-TTS` (FastPitch + HiFi-GAN) | `fastpitch_hindi.pt`, `hifigan_kannada.pt` | https://github.com/AI4Bharat/Indic-TTS | MIT License / CC-BY 4.0 (IndicVoices dataset) | **YES** | **YES** | **YES** | Attribute AI4Bharat, IIT Madras Donlab & IndicVoices | None beyond attribution | AI4Bharat LICENSE (MIT) & IndicVoices CC-BY 4.0 | `PERMITTED` |
| **TTS Synthesis (Web Fallback)** | `gTTS` (Google Translate TTS wrapper) | N/A (Online synthesis wrapper) | https://github.com/pndurette/gTTS | MIT License (wrapper) / Google ToS | **REVIEW REQUIRED** | **YES** | **YES** | None for wrapper | High-volume commercial use requires official Google Cloud Text-to-Speech API key | gTTS LICENSE (MIT) & Google Terms of Service | `REVIEW_REQUIRED` |
| **Voice Cloning (Multi-Speaker)** | `coqui/XTTS-v2` | `model.pth` (Coqui TTS) | https://huggingface.co/coqui/XTTS-v2 | Coqui Public Model License (CPML) | **NO** | **YES (Non-commercial)** | **YES (Non-commercial)** | Attribute Coqui AI | Strictly Non-Commercial. Commercial use prohibited under CPML. Requires explicit user consent gate. | CPML License Text (coqui.ai/cpml) | `NON_COMMERCIAL` |
| **Neural Lip Synchronization (Academic)** | `Rudrabha/Wav2Lip` / `Wav2Lip-SD-GAN` | `Wav2Lip-SD-GAN.pt` | https://github.com/Rudrabha/Wav2Lip | Non-Commercial Academic Research (Oxford LRS2 Dataset Terms) | **NO** | **NO (Dataset restricted)** | **YES (Research only)** | Cite Prajwal et al. (ACM Multimedia 2020) | Pretrained weights trained on BBC LRS2 dataset which strictly prohibits commercial use. | Oxford LRS2 Agreement / Wav2Lip README | `NON_COMMERCIAL` |
| **Lip Synchronization (Commercial Engine)** | `CommercialLipSyncProvider` | Audio-Synchronized Video Compositor / Legally Cleared Model Adapter | DubSync AI Commercial Engine | Apache-2.0 / Permissive | **YES** | **YES** | **YES** | DubSync AI attribution | Neural lip-sync disabled unless commercially cleared weights are supplied | DubSync AI Commercial Architecture Specification | `PERMITTED` |
| **Face Tracking & Detection** | `face_alignment` / `mediapipe` | `s3fd.pth` / MediaPipe Face Mesh | https://github.com/1adrianb/face-alignment | BSD 3-Clause (face-alignment) / Apache-2.0 (MediaPipe) | **YES** | **YES** | **YES** | Retain BSD/Apache notices | None | face-alignment LICENSE (BSD-3), MediaPipe LICENSE (Apache-2.0) | `PERMITTED` |
| **Web & App Framework** | `Flask`, `SQLAlchemy`, `Jinja2`, `Werkzeug` | N/A (Python packages) | https://palletsprojects.com | BSD 3-Clause / MIT | **YES** | **YES** | **YES** | Retain BSD/MIT notices | None | Pallets Projects Licenses | `PERMITTED` |
| **Database** | SQLite 3 | `dubsync.db` | https://sqlite.org | Public Domain (Unlicense) | **YES** | **YES** | **YES** | None required | None | SQLite Public Domain Dedication | `PERMITTED` |

---

## 2. Component Categorization & Replacement Strategy

### Components Approved for Commercial Mode (`PERMITTED`)
1. **Faster-Whisper ASR**: Commercially cleared (MIT + MIT).
2. **WebRTC VAD & Librosa Audio DSP**: Commercially cleared (BSD-3-Clause + ISC).
3. **Local Acoustic Speaker Diarization**: Commercially cleared (BSD-3-Clause).
4. **Commercial Translation Provider (OPUS-MT / MarianMT)**: Commercially cleared (CC-BY 4.0 / Apache-2.0).
5. **AI4Bharat Indic-TTS**: Commercially cleared (MIT / CC-BY 4.0).
6. **CommercialLipSyncProvider (Audio-Sync Video Compositor)**: Commercially cleared (Apache-2.0).
7. **Custom Dictionary Normalization & Pacing Engine**: Commercially cleared internal codebase (Apache-2.0 / MIT).

### Components Restricted to Academic Mode (`NON_COMMERCIAL`)
1. **Wav2Lip-GAN (`Wav2Lip-SD-GAN.pt`)**:
   - **Restriction**: Trained on Oxford BBC LRS2 dataset.
   - **Commercial Policy**: Blocked in `DEPLOYMENT_MODE=commercial`. The system will not silently execute this checkpoint. In commercial mode, `CommercialLipSyncProvider` activates the safe audio-synchronized fallback or prompts for a commercially certified model.
2. **NLLB-200 (`facebook/nllb-200-distilled-600M`)**:
   - **Restriction**: Meta CC-BY-NC 4.0 license.
   - **Commercial Policy**: Active in `academic` mode. In `commercial` mode, the pipeline uses `CommercialTranslationProvider` (`OPUS-MT` / `MarianMT` / Commercial API).
3. **XTTS-v2 (`Coqui XTTS-v2`)**:
   - **Restriction**: Coqui CPML non-commercial license.
   - **Commercial Policy**: Isolated to research mode; gated behind explicit `voice_consent_status="authorized"`.

### Components Requiring Review / Configuration (`REVIEW_REQUIRED`)
1. **PyAnnote Diarization (`pyannote/speaker-diarization-3.1`)**: Requires Hugging Face user agreement and API token.
2. **gTTS**: Web endpoint wrapper requires replacement with official Google Cloud Text-to-Speech API in high-throughput enterprise deployments.

---

## 3. Commercial Gating & Fail-Safe Architecture

When `DEPLOYMENT_MODE=commercial` is active in `config.py` / `.env`:
- Attempting to invoke a `NON_COMMERCIAL` model (such as `Wav2Lip-SD-GAN.pt` or `NLLB-200`) without a cleared commercial provider will **FAIL SAFELY** with the exact error:
  ```text
  LipSyncLicenseViolationError: Lip-sync provider 'wav2lip' (License: Non-Commercial Academic Research)
  is restricted to research and academic use only and cannot be executed in commercial mode.
  Please configure an authorized commercial provider or switch DEPLOYMENT_MODE to 'academic'.
  ```
- No unlicensed weights will ever be silently downloaded or invoked.

---

## 4. Summary Table for Commercial Readiness

| COMPONENT | CURRENT MODEL | LICENSE | COMMERCIAL STATUS | REPLACEMENT NEEDED FOR COMMERCIAL? |
| :--- | :--- | :--- | :--- | :--- |
| **ASR** | Faster-Whisper (Base/Medium) | MIT License | `PERMITTED` | **NO** (Cleared) |
| **VAD / DSP** | WebRTC VAD + Librosa | BSD-3-Clause / ISC | `PERMITTED` | **NO** (Cleared) |
| **Diarization** | Acoustic Clustering / PyAnnote | BSD-3-Clause / MIT Gated | `PERMITTED` / `REVIEW_REQUIRED` | **NO** for acoustic; Optional for HF PyAnnote |
| **Translation** | NLLB-200 / OPUS-MT | CC-BY-NC 4.0 / CC-BY 4.0 | `NON_COMMERCIAL` (NLLB) / `PERMITTED` (Commercial) | **YES** (Use `CommercialTranslationProvider`) |
| **TTS Synthesis** | AI4Bharat Indic-TTS / gTTS | MIT / Apache-2.0 | `PERMITTED` | **NO** (Indic-TTS cleared) |
| **Voice Cloning** | XTTS-v2 (Voice Profile Service) | CPML (Non-Commercial) | `NON_COMMERCIAL` | **YES** (Consent-gated; Academic only) |
| **Lip-Sync** | Wav2Lip-GAN / Safe Audio-Sync | Non-Commercial LRS2 / Apache-2.0 | `NON_COMMERCIAL` (Wav2Lip) / `PERMITTED` (Safe Audio-Sync) | **YES** (Use `CommercialLipSyncProvider`) |
