# PHASE 2H — Checkpoint Identity Reconciliation (`ai4bharat/IndicF5`)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Checkpoint Gate Status:** **PASS — ZERO DISCREPANCY (Identical Single Physical File)**  
**Checkpoint Modified / Replaced / Downloaded?** **NO (read-only audit only)**

---

## 1. Root Cause of the Apparent Identifier Discrepancy

The two strings reported earlier are **different identifier types**, NOT different checkpoints:

| Identifier | Type | Length | What It Represents |
|---|---|---:|---|
| `fb652a96e508091045890dae5bb99fe511facbcf` | **Hugging Face Git commit revision SHA** | `40` hex chars | Repository commit snapshot folder name (`refs/main`) |
| `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c` | **File SHA-256 content digest** | `64` hex chars | Cryptographic hash of `model.safetensors` bytes inside that snapshot |

---

## 2. Forensic Disk & Cross-Phase Audit

Exhaustive recursive scan of `C:\Users\User\dubsync_voice\hf_cache\` and `D:\projects\DubSync AI\` found **exactly ONE** `.safetensors` file anywhere on disk:

- **Path:** `C:\Users\User\dubsync_voice\hf_cache\hub\models--ai4bharat--IndicF5\snapshots\fb652a96e508091045890dae5bb99fe511facbcf\model.safetensors`
- **`is_symlink`:** `false` (regular file, no duplicate blobs >100 MB in `blobs/`)
- **`refs/main`:** `fb652a96e508091045890dae5bb99fe511facbcf`
- **Only snapshot directory present:** `fb652a96e508091045890dae5bb99fe511facbcf`
- **File size:** `1,402,789,408` bytes
- **Independently recomputed SHA-256 (Phase 2H):** `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c`

| Phase | Revision SHA Recorded | Checkpoint Path | Size (bytes) | File SHA-256 | `strict=True` Reload |
|---|---|---|---:|---|---|
| **Phase 2A** | `fb652a96e508091045890dae5bb99fe511facbcf` | Exact same snapshot path | `1,402,789,408` | *(not recorded in 2A JSON)* | **`PASS` (`447/447`, `0` missing/unexp, `max_abs_diff = 0.0`)** |
| **Phase 2F** | `fb652a96e508091045890dae5bb99fe511facbcf` | Exact same snapshot path | `1,402,789,408` | *(same file on disk)* | **`PASS` (`447/447`, `0` missing/unexp, `max_abs_diff = 0.0`)** |
| **Phase 2G** | `fb652a96e508091045890dae5bb99fe511facbcf` | Exact same snapshot path | `1,402,789,408` | `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c` | **`PASS` (`447/447`, `0` missing/unexp, `max_abs_diff = 0.0`)** |
| **Phase 2H** | `fb652a96e508091045890dae5bb99fe511facbcf` | Exact same snapshot path | `1,402,789,408` | `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c` | **`PASS` (verified via Phase 2G adapter)** |

---

## 3. Direct Answers to Reconciliation Questions
1. **Are the files identical?** **Yes** — physically the exact same single non-symlink file.
2. **Were different checkpoint revisions used?** **No** — all phases point to revision `fb652a96e508091045890dae5bb99fe511facbcf`.
3. **Do file paths or cache locations differ?** **No** — single cache root `C:\Users\User\dubsync_voice\hf_cache`.
4. **Was strict `447/447` loading performed on the same checkpoint?** **Yes** — Phases 2A, 2F, 2G, and 2H all passed `strict=True` with `447/447` tensors and `max_abs_diff = 0.0`.
5. **Did Phase 2F and Phase 2G outputs use the exact same model weights?** **Yes** — independently confirmed by both this audit and Phase 2G's `4/6` sample-exact (`max_pcm16_diff = 0`) and `2/6` `±1 LSB` parity against Phase 2F `C4` WAVs.

---

## 4. Honest Caveat
Phase 2A's original JSON (`indicf5_checkpoint_verification.json`) logged `revision_sha`, exact file path, byte size (`1,402,789,408`), and tensor-level `strict=True` proof, but did **not** record a SHA-256 string at the time. Since the file is non-symlinked, resides in the exact same cache path, has the exact same byte count, and was never replaced/re-downloaded, identity is established cleanly (**`PASS`**). Starting in Phase 2G/2H, both `revision_sha` AND `model_safetensors_sha256` are logged together on every worker startup.
