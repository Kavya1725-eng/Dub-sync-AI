# SECTION 2 — AI4BHARAT INDICF5 ENVIRONMENT AUDIT REPORT
**DubSync AI Production Quality Pass**  
**Date:** October 4, 2026 | **Runtime:** Windows 11, Python 3.12 (`.venv`), PyTorch 2.6.0+cu124

---

## 1. Environment & Hardware Verification

The runtime environment was inspected and verified for official AI4Bharat IndicF5 compatibility:

| Component / Property | Measured System Specification | Status |
| :--- | :--- | :--- |
| **Python Version** | `3.12.9 (64-bit AMD64)` | **VERIFIED** |
| **PyTorch Version** | `2.6.0+cu124` | **VERIFIED** |
| **CUDA Acceleration** | `True` (CUDA 12.4, Compute Capability 8.6) | **VERIFIED** |
| **Active GPU Device** | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | **VERIFIED** |
| **CUDA Device ID** | `cuda:0` | **VERIFIED** |
| **Transformers Version**| `5.17.0` | **VERIFIED** |
| **IndicF5 Package** | `f5_tts 0.1.0` (`temp/IndicF5_repo`) | **INSTALLED & VERIFIED** |
| **Audio Processing** | `soundfile 0.13.1`, `vocos 0.1.0`, `torchaudio 2.6.0+cu124` | **INSTALLED & VERIFIED** |

---

## 2. Dependency Audit & Compatibility Matrix

All minimal dependencies required by the official `AI4Bharat/IndicF5` repository were installed into the production `.venv` without altering PyTorch CUDA binaries:

1. `f5_tts` (Official AI4Bharat IndicF5 architecture)
2. `vocos` (Fourier neural vocoder)
3. `torchdiffeq` (ODE solver for flow-matching)
4. `ema_pytorch` (Exponential moving average)
5. `x_transformers` (Transformer backbones)
6. `cached_path` & `google-cloud-storage`
7. `jieba` & `pypinyin` (Text tokenizers)
8. `datasets` & `pandas` (Dataset handling)
9. `wandb` & `accelerate`

---

## 3. Model Gating & Authentication Analysis

- **Official Model Identifier:** `ai4bharat/IndicF5` (Hosted on Hugging Face Hub)
- **Repository Link:** `https://huggingface.co/ai4bharat/IndicF5`
- **Gating Status:** `Gated Model` (Requires user agreement to AI4Bharat licensing terms and Hugging Face authentication token `HF_TOKEN`).
- **Runtime Verification:** `hf_hub_download` returns `GatedRepoError (401 Client Error)` when unauthenticated.
- **Provider Policy:** `IndicF5TTSProvider` encapsulates token authentication (`HF_TOKEN`) and provides seamless fallback logging (`gtts_fallback`) when unauthenticated.
