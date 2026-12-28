# DubSync AI — Datasets & Pretrained Models Documentation

This directory documents the benchmark datasets and speech corpora recommended for testing, evaluating, and fine-tuning DubSync AI's speaker-aware pipeline.

> [!IMPORTANT]
> Raw datasets and multi-gigabyte weight checkpoints are **never automatically downloaded** during application startup. To download optional models and dataset partitions on demand, use the dedicated management scripts in `scripts/`.

---

## 1. AI4Bharat IndicSUPERB & Kathbath
- **Languages**: Hindi (`hi`) and Kannada (`kn`)
- **Purpose**: Indian language acoustic modeling, ASR evaluation, and speaker identity benchmark testing across regional dialects.
- **Metadata**: Contains speaker ID, gender tags (male/female), dialect regions, and verbatim audio transcriptions.
- **Source**: [AI4Bharat IndicSUPERB](https://github.com/AI4Bharat/IndicSUPERB) | [Kathbath Dataset](https://github.com/AI4Bharat/kathbath)

---

## 2. AI4Bharat Indic-TTS
- **Languages**: Hindi (`hi-IN`) and Kannada (`kn-IN`)
- **Purpose**: FastSpeech2 and VITS neural acoustic models for natural Indian voice synthesis with native phoneme pronunciation.
- **Voice Configurations**:
  - Hindi: Male (`hi_male_01`, `hi_male_02`), Female (`hi_female_01`, `hi_female_02`)
  - Kannada: Male (`kn_male_01`, `kn_male_02`), Female (`kn_female_01`, `kn_female_02`)
- **Source**: [AI4Bharat Indic-TTS Repository](https://github.com/AI4Bharat/indic-tts)

---

## 3. LRS2 (Lip Reading Sentences 2)
- **Purpose**: High-fidelity visual speech recognition and Wav2Lip lip synchronization validation benchmark.
- **Usage**: Used for evaluating sync error metrics (`sync_error_ms`) and landmark tracking accuracy.
- **Source**: BBC / University of Oxford LRS2 Benchmark.

---

## 4. VoxCeleb (1 & 2)
- **Purpose**: Multi-speaker identification, speaker embedding clustering, and acoustic speaker diarization validation across varied acoustic environments.
- **Source**: [VoxCeleb Audio-Visual Dataset](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/)

---

## 5. pyannote.audio Diarization Models
- **Preferred Model**: `pyannote/speaker-diarization-community-1` (or `pyannote/speaker-diarization-3.1`)
- **Device Acceleration**: Loaded onto NVIDIA CUDA GPU automatically (`pipeline.to(torch.device("cuda"))`).
- **Token Requirements**: Optional Hugging Face User Access Token (`HF_TOKEN` in `.env`). If unset, the pipeline gracefully leverages the built-in acoustic MFCC-centroid clustering fallback.

---

## On-Demand Scripts

- **Download Models**:
  ```bash
  python scripts/download_models.py --model wav2lip
  python scripts/download_models.py --model indic_tts
  python scripts/download_models.py --all
  ```

- **Prepare Evaluation Datasets**:
  ```bash
  python scripts/prepare_datasets.py --dataset kathbath --language hi
  python scripts/prepare_datasets.py --dataset kathbath --language kn
  ```
