# PHASE 2A — `ai4bharat/IndicF5` Download, Strict Checkpoint Verification & Smoke Test Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Isolated Environment:** `C:\Users\User\dubsync_voice\venv` (`Python 3.12.10`, `torch 2.6.0+cu124`, `transformers 4.46.1`, `numpy 2.5.5`, `vocos 0.1.0`, `x-transformers 1.42.10`)  
**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6143.5 MiB` VRAM, CUDA `True`, `bfloat16` `True`)  
**HF Account:** `KavyaJoijode` (token read from `C:\Users\User\.cache\huggingface\token`; never printed or exposed)  
**Machine-Readable Results:** [indicf5_checkpoint_verification.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_checkpoint_verification.json)  
**Overall Readiness Verdict:** **READY FOR FULL 48-SENTENCE BENCHMARK** (pending user approval; **full benchmark NOT run yet**)

---

## 1. Hugging Face Authentication & Cache Verification

- **Token storage verified before overriding `HF_HOME`:** `C:\Users\User\.cache\huggingface\token` (both default path and `huggingface_hub.constants.HF_TOKEN_PATH`).
- **Explicit env order preserved:** `HF_TOKEN_PATH` set before `HF_HOME=C:\Users\User\dubsync_voice\hf_cache`.
- **Authenticated user:** `KavyaJoijode` (`type: user`).
- **Repository access check (`auth_check`):** `ai4bharat/IndicF5` → **`OK`** (revision SHA `fb652a96e508091045890dae5bb99fe511facbcf`).
- **Offline cache note:** Because `snapshot_download` pinned the commit SHA directly, `refs/main` was not auto-created; `C:\Users\User\dubsync_voice\hf_cache\hub\models--ai4bharat--IndicF5\refs\main` was created with the exact commit SHA so `HF_HUB_OFFLINE=1` + `local_files_only=True` loads cleanly offline.
- **Disk free on `C:` after download & smoke WAVs:** **`81.32 GiB`**.

---

## 2. Downloaded Model & Vocos Files (Exact Paths & Sizes)

| File | Exact Path | Size (Bytes) | Check |
|---|---|---:|---|
| **`model.safetensors`** | `C:\Users\User\dubsync_voice\hf_cache\hub\models--ai4bharat--IndicF5\snapshots\fb652a96e508091045890dae5bb99fe511facbcf\model.safetensors` | `1,402,789,408` | ✅ Exact match (`447` tensors in header) |
| **`config.json`** | `...\models--ai4bharat--IndicF5\snapshots\fb652a96...\config.json` | `350` | ✅ Complete |
| **`model.py`** | `...\models--ai4bharat--IndicF5\snapshots\fb652a96...\model.py` | `5,774` | ✅ Complete |
| **`checkpoints/vocab.txt`** | `...\models--ai4bharat--IndicF5\snapshots\fb652a96...\checkpoints\vocab.txt` | `11,283` | ✅ Complete |
| **Vocos `config.yaml`** | `C:\Users\User\dubsync_voice\hf_cache\hub\models--charactr--vocos-mel-24khz\snapshots\0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21\config.yaml` | `461` | ✅ Complete |
| **Vocos `pytorch_model.bin`** | `...\models--charactr--vocos-mel-24khz\snapshots\0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21\pytorch_model.bin` | `54,365,991` | ✅ Complete |

- Full `ai4bharat/IndicF5` snapshot fetched: **`76/76` files** (`1.31 GiB` total).
- Original repo under [temp/IndicF5_repo/](file:///d:/projects/DubSync%20AI/temp/IndicF5_repo/) was **not modified** (registered read-only via `dubsync_indicf5.pth`).

---

## 3. Strict `strict=True` Checkpoint Verification (447 / 447 Tensors)

In-memory `safetensors.torch.load_file(..., device="cpu")` → `model.load_state_dict(raw_sd, strict=True)` preserved from [bench_indicf5.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/bench_indicf5.py) with `TORCH_COMPILE_DISABLE=1` and the inference-only `_DisabledTrainer` guard (no inference modules mocked):

| Verification Check | Result |
|---|---|
| Checkpoint tensor count | **`447`** |
| Model state-dict tensor count | **`447`** |
| Missing keys | **`[]` (0)** |
| Unexpected keys | **`[]` (0)** |
| Extra model keys | **`[]` (0)** |
| Shape mismatches | **`[]` (0)** |
| Dtype mismatches | **`[]` (0)** |
| **`max_abs_diff` across all 447 tensors (post-reload)** | **`0.0`** |
| Cold load + strict reload + `.to("cuda")` time | **`7.965 s`** |
| Module devices | `wrapper=cuda:0`, `ema_model=cuda:0`, `vocoder=cuda:0` |
| Post-load VRAM (PyTorch alloc / reserved) | **`1,346.0 MiB` / `1,372.0 MiB`** |

### All 16 Previously Affected GRN & ConvNeXt Gamma Tensors

Measuring `pre_reload_max_abs_diff` **confirmed why the `strict=True` reload is mandatory**: `AutoModel.from_pretrained()` alone leaves all **8 GRN tensors** newly initialized (max error up to **`0.321738005`**), while all 16 match the checkpoint bit-for-bit (`0.0`) after `strict=True` reload.

| Tensor Key | Shape | Dtype | Pre-Reload Max Abs Diff | Post-Reload Max Abs Diff |
|---|---|---|---:|---:|
| `ema_model._orig_mod.transformer.text_embed.text_blocks.0.grn.beta` | `[1, 1, 1024]` | `torch.float32` | `0.123781532` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.0.grn.gamma` | `[1, 1, 1024]` | `torch.float32` | `0.273347110` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.1.grn.beta` | `[1, 1, 1024]` | `torch.float32` | `0.096660063` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.1.grn.gamma` | `[1, 1, 1024]` | `torch.float32` | **`0.321738005`** | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.2.grn.beta` | `[1, 1, 1024]` | `torch.float32` | `0.092683338` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.2.grn.gamma` | `[1, 1, 1024]` | `torch.float32` | `0.255381584` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.3.grn.beta` | `[1, 1, 1024]` | `torch.float32` | `0.100355074` | **`0.0`** |
| `ema_model._orig_mod.transformer.text_embed.text_blocks.3.grn.gamma` | `[1, 1, 1024]` | `torch.float32` | `0.263437092` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.0.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.1.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.2.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.3.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.4.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.5.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.6.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |
| `vocoder._orig_mod.backbone.convnext.7.gamma` | `[512]` | `torch.float32` | `0.0` | **`0.0`** |

---

## 4. Hindi & Kannada CUDA Smoke Tests (Offline)

> [!WARNING]
> **Cross-Lingual Reference Disclosure:** Both smoke tests used `temp\IndicF5_repo\prompts\PAN_F_HAPPY_00001.wav` (**Punjabi `pa`, Gurmukhi transcript from `README.md:38`**). This is **cross-lingual reference conditioning** — NOT native Hindi or native Kannada conditioning.

| Metric | Hindi (`hi`, `seg00_short`) | Kannada (`kn`, `seg00_short`) |
|---|---|---|
| **Input Text** | `एक बड़ी गलती` | `ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.` |
| **Output WAV** | `C:\Users\User\dubsync_voice\work\audio\indicf5_verify_smoke\hi_seg00_short.wav` | `C:\Users\User\dubsync_voice\work\audio\indicf5_verify_smoke\kn_seg00_short.wav` |
| **WAV Format / Decodable** | `24,000 Hz`, mono, 16-bit PCM, `23,040` frames (**PASS**) | `24,000 Hz`, mono, 16-bit PCM, `59,136` frames (**PASS**) |
| **Audio Duration (Slot)** | `0.960 s` (slot `1.06 s`) | `2.464 s` (slot `1.52 s`) |
| **Wall Time / RTF** | **`10.557 s` / `10.997×`** *(cold first call)* | **`10.709 s` / `4.346×`** |
| **Peak VRAM (Alloc / Reserved)** | **`1,397.1 MiB` / `1,430.0 MiB`** | **`1,404.2 MiB` / `1,432.0 MiB`** |
| **`nvidia-smi` Util / Temp / Power** | `0%` / `51°C` / `3.12 W` *(post-call)* | `99%` / `73°C` / `74.72 W` |
| **NaN / Inf / Clipping** | `False` / `False` / **`False` (0 clipped)** | `False` / `False` / **`False` (0 clipped)** |
| **Peak / RMS / DR (`p95–p10`)** | `0.6664` / `0.1001` / `68.25 dB` | `0.8110` / `0.1000` / `46.65 dB` |
| **Lead / Trail Silence** | `0.160 s` / `0.000 s` | `0.560 s` / `0.014 s` |
| **Rolloff95 / `e>4k` / `e>8k`** | `8,273.4 Hz` / `0.290%` / `0.027%` | `7,418.0 Hz` / `0.807%` / `0.272%` |
| **F0 Mean / Std (st) / Range (st)** | `195.73 Hz` / `2.528 st` / `7.98 st` | `232.93 Hz` / `3.963 st` / `12.00 st` |

---

## 5. Readiness Note & Safety Confirmation

- **Previous results preserved:** Earlier [indicf5_smoke_manifest.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2a/results/indicf5_smoke_manifest.json) was **not overwritten**; smoke WAVs wrote to `work\audio\indicf5_verify_smoke\`.
- **Minor prerequisite before full benchmark HI CER scoring:** `faster-whisper-small` is not yet cached under `C:\Users\User\dubsync_voice\hf_cache\whisper` (optional — `run_indicf5_full_benchmark.py` handles missing cache gracefully, or we can pre-cache it if you want automated HI Whisper CER alongside the full benchmark).
- **Safety checks:** Zero modifications to main DubSync AI app, PostgreSQL, Parler-TTS, `temp/IndicF5_repo`, PyTorch, CUDA, GPU drivers, or earlier benchmark reports. No credentials exposed.
- **STOP GATE:** Full 48-sentence benchmark was **NOT** run. Awaiting your approval to proceed.
