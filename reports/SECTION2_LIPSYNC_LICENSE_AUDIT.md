# SECTION 2 — LIP-SYNC LICENSING & COMMERCIAL SAFETY AUDIT

**Audit Date:** 2026-10-04 08:52:00 UTC  
**Standard:** ISO/IEC 5230 OpenChain Open Source Compliance  
**Scope:** Pretrained neural checkpoints, training datasets, and third-party dependencies for lip-synchronization candidates.

---

## 1. Executive Summary & Legal Compliance Rules

> [!IMPORTANT]
> **Core Principle:** A permissive repository license (such as MIT or Apache-2.0) on GitHub does **NOT** grant commercial usage rights for the underlying trained neural network weights if the weights were trained on academic-only datasets (e.g. LRS2, LRS3, VoxCeleb, HDTF) or depend on non-commercial upstream components (e.g. InsightFace).

DubSync AI strictly isolates:
1. **Academic / Research / Evaluation Mode (`DEPLOYMENT_MODE="academic"`):** Local execution of state-of-the-art models (Wav2Lip-SD-GAN, MuseTalk, LatentSync) for evaluation, research, and non-commercial dubbing.
2. **Commercial Production Mode (`DEPLOYMENT_MODE="commercial"`):** Strict gating that blocks non-commercial checkpoints and requires enterprise-cleared neural viseme weights or licensed commercial APIs.

---

## 2. Comprehensive Candidate Model Audit Matrix

| Model Candidate | Code License | Weights License | Training Data Restrictions | Key Upstream Dependencies | Commercial Ready? | Legal Risk Summary |
|---|:---:|:---:|:---:|:---|:---:|---|
| **Wav2Lip-SD-GAN** | CC BY-NC 4.0 | Non-Commercial Research | LRS2 / LRS3 (BBC / Oxford non-commercial terms) | PyTorch (BSD-3), Librosa (ISC), OpenCV (Apache-2.0) | **NO (Research Only)** | Trained on LRS2/LRS3. Commercial SaaS distribution strictly prohibited without license from dataset creators. |
| **MuseTalk / MuseTalk 1.5** | MIT License | Non-Commercial / Evaluation | HDTF / VoxCeleb / Proprietary | **InsightFace (Non-Commercial Research License)**, DWPose (Apache-2.0), VAE (OpenRAIL-M) | **NO (Blocked by InsightFace)** | Code is MIT, but mandatory face-alignment dependency (`InsightFace`) is strictly non-commercial. Must replace InsightFace with an Apache-2.0 detector before commercial clearance. |
| **LatentSync (ByteDance)** | Apache-2.0 | CC BY-NC 4.0 | LRS3 / VoxCeleb / HDTF | Diffusers (Apache-2.0), Whisper (MIT) | **NO (Research Only)** | Pretrained checkpoints carry CC BY-NC 4.0 non-commercial restriction. |
| **DubSync Audio-Video Multiplexer** | Apache-2.0 / MIT | N/A (Algorithmic / FFmpeg) | N/A | FFmpeg (LGPL v2.1+) | **YES (Commercial Safe)** | Pure deterministic timing alignment, dynamic ducking, and video container re-muxing. 100% commercially compliant. |

---

## 3. Detailed Audit of MuseTalk 1.5 Dependencies

1. **GitHub Repository Code:** Licensed under the MIT License by Tencent Music Lyra Lab.
2. **Pretrained Checkpoints:** Released under Non-Commercial Research / Academic Evaluation terms.
3. **Face Landmark / Parsing Dependency (`InsightFace`):**
   * **License:** InsightFace Non-Commercial Research License.
   * **Clause:** Prohibits commercial use, closed-source SaaS wrapping, or monetization without an enterprise license agreement from DeepInsight / InsightFace team.
4. **VRAM Footprint on RTX 3050 Laptop GPU (6GB):**
   * Requires VAE encoder/decoder, Whisper audio feature extractor, UNet denoiser, and InsightFace in GPU memory (~5.5 GB to 7.0 GB peak).
   * Exceeds 6GB unless aggressive FP16 and sequential CPU offloading are employed.

---

## 4. Architectural Safeguards in DubSync AI

1. In `services/lipsync/musetalk_provider.py` and `services/providers/lipsync/commercial_neural_provider.py`:
   * `is_commercial_cleared = False`
   * `check_license_compliance(mode)` raises `LipSyncLicenseViolationError` when `DEPLOYMENT_MODE="commercial"`.
2. In `config.py`:
   * `DEPLOYMENT_MODE` defaults to `"academic"` for development/evaluation, enabling local Wav2Lip-SD-GAN.
