# DubSync AI: Dataset & Pretrained Model Licensing Governance Report

**Document Version**: 2.0.0  
**Updated**: October 2026  
**Status**: Formal Provenance, Licensing & Commercial Status Audit  

---

## 1. Executive Licensing Summary

DubSync AI uses a combination of open-source architectures, permissive benchmarks, and research-licensed neural models. This document details the exact legal status, dataset provenance, permitted usage scope, and commercial considerations for every integrated asset.

---

## 2. Pretrained AI Model Licensing Matrix

| Component | Model Name | Source Repository | Training Dataset | License | Commercial Status | Attribution & Citation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Speech Recognition (ASR)** | Faster-Whisper | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | OpenAI Whisper (680k hrs) | `MIT / Apache 2.0` | **COMMERCIALLY_CLEARED** | Systran / OpenAI (Radford et al., 2022) |
| **Translation (NMT)** | NLLB-200 Distilled 600M | [facebook/nllb-200](https://huggingface.co/facebook/nllb-200-distilled-600M) | NLLB Parallel Corpora | `CC-BY-NC-4.0` | **COMMERCIAL_USE_REVIEW_REQUIRED** | Meta AI (Goyal et al., 2022) |
| **Speaker Diarization** | pyannote.audio | [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) | VoxCeleb / DIHARD / AMI | `MIT License` | **COMMERCIALLY_CLEARED** | Hervé Bredin (pyannote team, 2023) |
| **Voice Synthesis (TTS)** | Indic-TTS (FastPitch) | [AI4Bharat/Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) | IndicTTS Multilingual DB | `MIT / CC-BY-4.0` | **COMMERCIALLY_CLEARED** | AI4Bharat & IIT Madras Donlab |
| **Lip Synchronization** | Wav2Lip-SD-GAN | [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip) | Oxford LRS2 BBC Corpus | `Non-Commercial Academic` | **COMMERCIAL_USE_REVIEW_REQUIRED** | Prajwal et al., ACM Multimedia 2020 |

> [!IMPORTANT]
> **Commercial Use Warning**:
> - **Wav2Lip** weights (`Wav2Lip-SD-GAN.pt`) were derived from the Oxford BBC LRS2 dataset and carry a non-commercial academic license. For production commercial offerings, custom retraining on permissible video corpora (e.g. VoxCeleb or synthetic commercial datasets) is recommended.
> - **NLLB-200** carries Meta's non-commercial research license. For enterprise deployments, open commercial alternatives (e.g., fine-tuned open MarianMT / IndicTrans2) are suitable replacements.

---

## 3. Dataset Registry & Evaluation Benchmarks

| Dataset Identifier | Domain & Task | Official Repository / URL | License | Commercial Permitted | Storage Footprint | Split Ratio (Train/Val/Test) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`kathbath_hi_kn_subset`** | IndicSUPERB / Kathbath Speech | [AI4Bharat IndicSUPERB](https://github.com/AI4Bharat/indicSUPERB) | `CC-BY-4.0` | Yes (with attribution) | ~40 MB | 70% / 15% / 15% (Strict speaker isolation) |
| **`indictts_reference_samples`** | IndicTTS Speech Corpus | [AI4Bharat Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) | `CC-BY-4.0` | Yes (with attribution) | ~60 MB | Reference subset (M/F balanced) |
| **`flores200_en_hi_kn`** | FLORES-200 Evaluation | [facebook/flores](https://huggingface.co/datasets/facebook/flores) | `CC-BY-SA-4.0` | Yes (with attribution) | ~15 MB | Dev / Devtest (1012 sentences) |
| **`samanantar_samples`** | Samanantar Parallel Corpus | [AI4Bharat Samanantar](https://ai4bharat.iitm.ac.in/samanantar) | `CC-BY-4.0` | Yes (with attribution) | ~25 MB | Curated test split (500 pairs) |
| **`ami_diarization_slice`** | AMI Multi-Speaker Meeting | [Edinburgh AMI Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | `CC-BY-4.0` | Yes (with attribution) | ~40 MB | 10 multi-party evaluation sessions |
| **`librispeech_mini_test`** | LibriSpeech Clean/Other | [OpenSLR LibriSpeech](https://www.openslr.org/12) | `CC-BY-4.0` | Yes | ~50 MB | 100 test utterances |
| **`dubsync_heldout_suite`** | Multi-Condition Video QA | DubSync AI Evaluation Suite | `MIT License` | Yes | ~45 MB | 8 unseen multi-speaker videos |

---

## 4. Leakage Prevention & Data Separation

To prevent benchmark contamination and overfitting:
1. **Speaker Isolation**: A speaker ID assigned to a training manifest is strictly prohibited from appearing in the validation or held-out test manifests.
2. **Held-Out Test Partition**: The `datasets/heldout/` suite contains previously unseen recordings across diverse speaking styles (lectures, conversational, overlapping turns, noisy audio, high/low pitch speakers).
3. **No In-Repository Weight Bloat**: All downloaded datasets and large checkpoints are stored in `temp/datasets/` or `models/checkpoints/` and excluded from git version control.
