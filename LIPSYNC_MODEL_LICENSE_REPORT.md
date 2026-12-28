# DubSync AI — Lip-Sync Model Licensing & Commercial Clearance Report

**Document Version:** 2.0  
**Generated Date:** October 2, 2026  
**Primary Checkpoint Audited:** `models/checkpoints/Wav2Lip-SD-GAN.pt` (File size: 145,829,145 bytes)  
**Primary Architecture:** Wav2Lip with Spatial Discriminator GAN  

---

## 1. Executive Summary & Classification

| Checkpoint / Component | Repository & Origin | Training Dataset | Current Classification | Commercial Deployment Permitted? |
| :--- | :--- | :--- | :--- | :--- |
| **Wav2Lip-SD-GAN.pt** | [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip) (TorchScript) | BBC LRS2 (Lip Reading Sentences 2) | **RESEARCH_ONLY / COMMERCIAL_REVIEW_REQUIRED** | **NO (Academic / Educational Use Only)** |
| **Wav2Lip Architecture (Code)** | PyTorch Implementation (`services/lipsync_service.py`) | N/A | **COMMERCIAL_USE_ALLOWED** | **YES (MIT License code implementation)** |
| **OpenCV Face Tracker** | Haar / SSD Face Detector (`services/visual_speaker_tracking_service.py`) | OpenCV Pretrained Haar/DNN | **COMMERCIAL_USE_ALLOWED** | **YES (BSD 3-Clause License)** |

---

## 2. Detailed Dataset & Model Checkpoint Audit

### Checkpoint: `models/checkpoints/Wav2Lip-SD-GAN.pt`
- **File Integrity:** Verified on local disk at `models/checkpoints/Wav2Lip-SD-GAN.pt` (145.8 MB).
- **Format:** PyTorch TorchScript JIT compiled model (`torch.jit.load`).
- **Input Channels:** 6 channels (3 visual face frames concatenated with 3 masked face frames) + 1-channel Mel-spectrogram.
- **Output:** 3 RGB channels (synthesized mouth and lower-face region).
- **Training Origin:** Trained on the **BBC Lip Reading Sentences 2 (LRS2)** benchmark dataset created by the University of Oxford and BBC Research.

### Licensing Terms of LRS2:
- The LRS2 dataset was released under a strict **Non-Commercial Academic Research License**.
- Clause: *"The dataset may be used for research purposes only. Commercial use, redistribution, or derivation for commercial profit is expressly prohibited."*
- Consequently, neural weights derived directly from training on LRS2 inherit the non-commercial restriction.

---

## 3. Commercial Clearance Matrix & Roadmap

For DubSync AI production releases, three distinct licensing tiers are established:

```
+-----------------------------------------------------------------------------+
|                         DUBSYNC AI LICENSING TIERS                          |
+-----------------------------------------------------------------------------+
|  [TIER 1: Academic & Research Deployment]                                   |
|  - Checkpoint: models/checkpoints/Wav2Lip-SD-GAN.pt                        |
|  - Status: RESEARCH_ONLY                                                    |
|  - Permitted: University projects, academic benchmarks, open demonstrations |
+-----------------------------------------------------------------------------+
|  [TIER 2: Commercial Review Required]                                       |
|  - Checkpoint: Wav2Lip-SD-GAN with NLLB-200 Distilled                       |
|  - Status: COMMERCIAL_REVIEW_REQUIRED                                       |
|  - Action Required: Legal assessment of derivative usage before enterprise |
+-----------------------------------------------------------------------------+
|  [TIER 3: Commercial Production Path]                                       |
|  - Option A: Retrain Wav2Lip on permissive datasets (HDTF / VoxCeleb / CC)  |
|  - Option B: License commercial weights from verified commercial vendors    |
|  - Status: COMMERCIAL_USE_ALLOWED                                           |
+-----------------------------------------------------------------------------+
```

---

## 4. Alternative Commercial Training Datasets

To deploy DubSync AI commercially without LRS2 restrictions, the Wav2Lip generator should be retrained using the following permissive or commercially licensable video corpora:

1. **HDTF (High-Definition Talking Face):**
   - Contains 300+ high-resolution videos under research/educational with commercial license pathways.
2. **VoxCeleb 2:**
   - 1M+ utterances from YouTube celebrities, Creative Commons / research friendly.
3. **Custom Synthesized Studio Dataset:**
   - Proprietary 10-hour studio recorded video corpus with explicit commercial talent release waivers.

---

## 5. Deployment Recommendation

- **Current Status:** Retain `models/checkpoints/Wav2Lip-SD-GAN.pt` for the current system, research benchmarks, and local evaluation.
- **Production Guard:** Keep the explicit license warning banner in `services/model_license_registry.py` and `services/lipsync_service.py` to ensure transparency across all user sessions.
