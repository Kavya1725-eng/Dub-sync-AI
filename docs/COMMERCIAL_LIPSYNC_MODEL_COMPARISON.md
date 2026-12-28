# Commercial Lip-Sync Model Comparison & Legal Audit

**Document Version:** 1.0.0  
**Standard:** ISO/IEC 5230 (OpenChain Open Source License Compliance)  
**Hardware Target:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.4, FP16)  
**Objective:** Evaluate open-source audio-driven neural lip-synchronization candidates for commercial inference and redistribution.

---

## 1. Executive Summary & Legal Principles

In neural video processing, **code license and model checkpoint weight licenses are legally distinct**:
1. A repository with an **MIT License** on GitHub only covers the Python source code.
2. The **binary model weights (`.pt`, `.safetensors`, `.onnx`, `.bin`)** inherit the legal restrictions of the **training datasets** used to train the neural network parameters.
3. If an upstream dataset (such as Oxford BBC LRS2, LRS3, HDTF, or VoxCeleb) has a non-commercial End User License Agreement (EULA), any derivative neural weights trained on that data cannot be utilized in commercial production without violating copyright and licensing contracts.

---

## 2. Comprehensive Candidate Evaluation Matrix

| Model Candidate | Repository / Authors | Code License | Checkpoint Weight License | Training Datasets | Commercial Inference? | Commercial Redistribution? | Local GPU Compatible? (RTX 3050 6GB) | Real Neural Mouth Gen? | Status & Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wav2Lip / Wav2Lip-GAN** | `Rudrabha/Wav2Lip` | MIT | **Non-Commercial EULA** (Derived from BBC LRS2) | Oxford BBC LRS2 | **NO** | **NO** | Yes (CUDA FP16, ~1.2 GB VRAM) | **YES** | **BLOCKED** for Commercial (Active in Academic) |
| **Wav2Lip-HD / GFPGAN Enhanced** | `OpenTalker/Wav2Lip` | MIT | **Non-Commercial EULA** | BBC LRS2 + HDTF | **NO** | **NO** | Yes (~2.8 GB VRAM) | **YES** | **BLOCKED** for Commercial |
| **SadTalker** | `OpenTalker/SadTalker` | MIT | **Non-Commercial Research** | VoxCeleb, HDTF | **NO** | **NO** | Yes (~3.4 GB VRAM) | **YES** (Still image driven) | **BLOCKED** for Commercial |
| **MuseTalk** | `TMElyralab/MuseTalk` | MIT | **Tencent Research Non-Commercial** | HDTF, VoxCeleb, MEAD | **NO** (Restricted by Model Card) | **NO** | Challenging (Requires 8-12 GB VRAM) | **YES** | **BLOCKED** for Commercial |
| **Hallo / Hallo2** | `fudan-generative-ai/hallo` | Apache-2.0 | **CC-BY-NC 4.0 / Research** | HDTF, CelebV-HQ | **NO** | **NO** | No (>16 GB VRAM diffusion) | **YES** (Diffusion based) | **BLOCKED** for Commercial |
| **LatentSync** | `bytedance/latentsync` | Apache-2.0 | **ByteDance Research Non-Commercial** | Internal ByteDance + VoxCeleb | **NO** | **NO** | No (>12 GB VRAM diffusion) | **YES** | **BLOCKED** for Commercial |
| **EchoMimic** | `antgroup/echomimic` | Apache-2.0 | **AntGroup Non-Commercial License** | HDTF, CelebV | **NO** | **NO** | No (>16 GB VRAM) | **YES** | **BLOCKED** for Commercial |
| **VideoReTalking** | `OpenTalker/video-retalking`| Custom Research | **Non-Commercial Academic** | LRS3, VoxCeleb, HDTF | **NO** | **NO** | Yes (~4.5 GB VRAM) | **YES** | **BLOCKED** for Commercial |
| **LivePortrait** | `KwaiVGI/LivePortrait` | MIT | **CC-BY-NC 4.0 (Kwai)** | Proprietary + Non-Commercial Video | **NO** | **NO** | Yes (~3.8 GB VRAM) | **YES** (Keypoint driven) | **BLOCKED** for Commercial |
| **Zero-Drift Audio Compositor** | `DubSync AI (Internal)` | Apache-2.0 | **Apache-2.0 / FFmpeg Permissive** | N/A (Algorithmic Muxer) | **YES** | **YES** | Yes (< 0.1 GB VRAM) | **NO** (A/V stream sync only) | **CLEARED** (As Audio-Sync Fallback Only) |
| **Commercial In-House Neural Viseme GAN** | `DubSync AI Commercial Spec` | Apache-2.0 | **Commercially Cleared Weights** | CC0 / Permissive Synthetic Visemes | **YES** | **YES** | Yes (Target: RTX 3050 6GB) | **YES** | **CLEARED** (Requires Cleared Weights) |

---

## 3. Deep-Dive Candidate Audits

### 3.1 Wav2Lip (`Rudrabha/Wav2Lip`)
- **Official Repository:** [https://github.com/Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip)
- **Code License:** MIT License.
- **Weights Provenance:** Pretrained on Oxford BBC LRS2 (Lip Reading Sentences 2).
- **Dataset License Terms:** The BBC LRS2 dataset agreement explicitly stipulates that the data and any representations or derivative models extracted from it may only be used for scientific academic research and not for commercial or revenue-bearing applications.
- **Finding:** Checkpoint `Wav2Lip-SD-GAN.pt` is **strictly prohibited for commercial use**.
- **Action:** Retained exclusively for `DEPLOYMENT_MODE=academic`. Blocked by `CommercialLicenseViolationError` in `DEPLOYMENT_MODE=commercial`.

### 3.2 SadTalker (`OpenTalker/SadTalker`)
- **Official Repository:** [https://github.com/OpenTalker/SadTalker](https://github.com/OpenTalker/SadTalker)
- **Code License:** MIT License.
- **Weights Provenance:** Trained on VoxCeleb1, VoxCeleb2, and HDTF datasets.
- **Dataset Terms:** VoxCeleb and HDTF contain web-scraped video interviews under YouTube Standard Licenses and research-only terms with no commercial sublicensing rights.
- **Finding:** **Non-commercial only**.

### 3.3 MuseTalk (`TMElyralab/MuseTalk`)
- **Official Repository:** [https://github.com/TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk)
- **Code License:** MIT License.
- **Model Card Terms:** Model weights released by Tencent Lyra Lab explicitly restrict usage to academic research and personal non-commercial experiments. Commercial SaaS deployment is forbidden.
- **Hardware Footprint:** Exceeds RTX 3050 6GB (requires ~10GB VRAM during VAE/Whisper/U-Net forward passes).
- **Finding:** **Blocked commercially** and incompatible with 6GB VRAM target.

### 3.4 LatentSync (`bytedance/latentsync`)
- **Official Repository:** [https://github.com/bytedance/latentsync](https://github.com/bytedance/latentsync)
- **Code License:** Apache-2.0.
- **Model Weights License:** ByteDance Research Agreement (Non-Commercial). Commercial rights reserved by ByteDance.
- **Finding:** **Blocked commercially**.

---

## 4. DubSync AI Production Architecture Strategy

Because no third-party open-source neural lip-sync checkpoint currently carries an unconditional commercial license with sublicensing rights:

1. **Strict Metric and Role Decoupling:**
   - The system **never** describes the `Zero-Drift Audio Compositor` as a "neural lip-sync model".
   - The audio compositor is explicitly labeled as: `Commercial Audio-Synchronized Multiplexer (Non-Neural)`.
   - `modifies_mouth_pixels` is set to `False` for the audio compositor and `True` for neural generators.
   - `AV_DRIFT_MS` (audio/video temporal stream alignment) and `NEURAL_LIPSYNC_METRIC` (mouth viseme deformation / SyncNet score) are tracked as independent variables.

2. **Commercial Neural Lip-Sync Provider (`CommercialNeuralLipSyncProvider`):**
   - Implements the neural interface with dynamic status: `COMMERCIAL_LIPSYNC_STATUS = UNAVAILABLE` (when no legally cleared commercial neural checkpoint is mounted) or `CLEARED` (when an enterprise-trained, legally cleared checkpoint is mounted).
   - In commercial mode, if `COMMERCIAL_LIPSYNC_STATUS == "UNAVAILABLE"`, the pipeline safely routes to the audio-synchronized multiplexer with explicit user notifications.
   - Under no circumstances does the commercial pipeline silently load `Wav2Lip-SD-GAN.pt`.
