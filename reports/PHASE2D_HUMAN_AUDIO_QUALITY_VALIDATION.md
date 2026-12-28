# PHASE 2D — Blind Human Audio Quality Validation Package

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Phase 2C Audio Root:** `C:\Users\User\dubsync_voice\work\audio\phase2c_indicf5\stage4_full96\`  
**GPU Workload Run:** **ZERO** (100% CPU forensics + listening packet generation)  
**Human Listening Status:** **`PENDING`** *(zero MOS scores fabricated)*

---

## 1. Task 1 — 96-Clip Mapping Verification

All **96 / 96** Phase 2C clips were cross-mapped and file-existence verified via [prepare_phase2d.py](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/prepare_phase2d.py) into [phase2d_96clip_mapping.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/phase2d_96clip_mapping.json):

| Asset | Verified Present | Missing |
|---|---:|---:|
| Original English reference WAV (`speaker_voice_profiles/`) | **`96/96`** | **`0`** |
| Clean derived English reference WAV (`work\refs_derived\`) | **`96/96`** | **`0`** |
| Phase 2C limited WAV (`stage4_full96\limited\`) | **`96/96`** | **`0`** |
| Phase 2C trimmed WAV (`stage4_full96\trimmed\`) | **`96/96`** | **`0`** |
| Phase 2C `atempo` fitted WAV (`stage4_full96\atempo\`) | **`96/96`** | **`0`** |
| Phase 2A raw WAV (`indicf5_voice_pres\raw\`) | **`96/96`** | **`0`** |
| Phase 2B `B_deva_phonetic` limited WAV *(subset only, 10 exact pairs)* | **`10/10`** | **`0`** |

- Zero file mappings guessed; every speaker/language/sentence/slot/transcript/audio link verified on disk.

---

## 2. Task 3 — Randomized Blind Listening Materials (No Phase Labels Exposed)

A deterministic seeded permutation (`seed = 20260427`) randomized presentation order into blind labels **`Clip A` / `Clip B` / `Clip C`** per item (**14 Hindi + 14 Kannada** balanced across both speakers, `short`/`medium`/`long`, best/median/outliers, questions, years/numbers, and acronyms `NYU`/`AQI`).

| Deliverable | Purpose |
|---|---|
| [blind_listening_hi.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/blind_listening_hi.html) | Standalone local HTML blind player (Hindi): `EN Ref` + randomized `Clip A/B/C`, 1–5 ratings, dropdowns, notes, `localStorage` autosave, **Export CSV/JSON** |
| [blind_listening_kn.html](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/blind_listening_kn.html) | Standalone local HTML blind player (Kannada): same features, zero server required |
| [BLIND_LISTENING_SHEET_HI.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/BLIND_LISTENING_SHEET_HI.md) | Printable blind Markdown sheet (Hindi, zero phase names) |
| [BLIND_LISTENING_SHEET_KN.md](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/BLIND_LISTENING_SHEET_KN.md) | Printable blind Markdown sheet (Kannada, zero phase names) |
| [SEALED_BLIND_KEY.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/SEALED_BLIND_KEY.json) | **Sealed unblinding key** — do **not** open until evaluators finish exporting ratings |

### Recommended Evaluator Protocol
1. Minimum **3 native Hindi** + **3 native Kannada** evaluators wearing closed-back headphones in a quiet room.
2. Listen to `EN Reference` first, then `Clip A / B / C` **in order without viewing filenames or `SEALED_BLIND_KEY.json`**.
3. Rate all **8 dimensions** (1–5 for Naturalness, Pronunciation, Speaker ID Match, Emotional Similarity, Pause Quality, Overall Dubbing; categorical dropdowns for Sentence Completeness & Audio Artefacts).
4. Export `phase2d_ratings_hi.json`/`.csv` and `phase2d_ratings_kn.json`/`.csv` before unblinding against `SEALED_BLIND_KEY.json`.

---

## 3. Related Phase 2D Reports
- **Failure Forensics:** [PHASE2D_FAILURE_CASE_ANALYSIS.md](file:///d:/projects/DubSync%20AI/reports/PHASE2D_FAILURE_CASE_ANALYSIS.md) · [phase2d_failure_forensics.json](file:///d:/projects/DubSync%20AI/voice_engine/phase2d/phase2d_failure_forensics.json)
- **Human Evaluation Results (PENDING):** [PHASE2D_LISTENING_EVALUATION_RESULTS.md](file:///d:/projects/DubSync%20AI/reports/PHASE2D_LISTENING_EVALUATION_RESULTS.md)

---

## 4. Safety & Stop Gate Confirmation
- Zero modifications to Flask app, PostgreSQL, original speaker recordings, Parler-TTS, `temp/IndicF5_repo/`, Phase 2A/2B/2C results, or production language options.
- Production output languages remain **Hindi (`hi`) and Kannada (`kn`) ONLY** — zero Punjabi added.
- **STOP GATE:** No production integration started. Awaiting completed human ratings and explicit approval.
