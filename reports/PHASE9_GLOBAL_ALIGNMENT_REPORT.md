# DubSync AI — Phase 9: Global Elastic Cluster Alignment Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Modified Files:**
- [audio_assembly_service.py](file:///d:/projects/DubSync%20AI/services/audio_assembly_service.py) *(backup: `backups/pre_phase9_20261227/audio_assembly_service.py`)*
- [dubbing_pipeline.py](file:///d:/projects/DubSync%20AI/services/dubbing_pipeline.py#L618) *(honors `app.config["OUTPUT_FOLDER"]`)*

---

## 1. Algorithm Implemented (`_plan_assembly_timeline()` — 3-Pass Elastic Cluster Rebalancer)

1. **Preserve natural `1.0×` cadence** on turns shorter than their English slot (never artificially slow speech down).
2. **Record raw collisions detected** (`overlap=True`) before rebalancing (preserves backward compatibility with `tests/test_audio_assembly.py::test_d_no_unintended_overlap`).
3. **Group contiguous congested segments into clusters `[s .. e]`** whenever `adjusted_end + 0.06 s > next.adjusted_start` (absorbing neighbors iteratively across up to 3 passes).
4. **Borrow free silence on both sides of the cluster** (`left_floor = prev.adjusted_end + 0.06 s`, `right_ceiling = next.adjusted_start - 0.06 s` or `total_duration - 0.02 s`).
5. **Distribute uniform gentle pitch-preserving tempo (`1.00× – 1.18×`)** proportionally across all turns inside the cluster instead of slamming one turn and pushing a `+7 s` snowball onto downstream segments.
6. **Final monotonic safety net:** guarantees zero acoustic collisions (`adjusted_end <= next.adjusted_start`), clears `overlap_duration = 0.0` when the entire cluster fits inside `[0, total_duration]`, and **honestly reports any residual overflow** without truncating a single word or phoneme.

---

## 2. Unit & Multi-Speaker Verification (`scratch/test_phase9_alignment.py`)

| Scenario | Acoustic Collisions | Max Residual Overlap | Max Speed | Tail End / Timeline | Status |
|---|---:|---:|---:|---:|---|
| `single_speaker_rapid` (6 turns) | **`0`** | **`0.000 s`** | `1.150×` | `29.80 / 45.00 s` | **`PASS`** |
| `two_speaker_dialogue_with_interjection` (incl. short & long turns) | **`0`** | **`0.000 s`** | `1.150×` | `19.90 / 22.00 s` | **`PASS`** |
| `phase8_snowball_cluster_replay` (`Seg 63..71` replay) | **`0`** | **`0.000 s`** | `1.180×` | `389.54 / 425.71 s` | **`PASS`** |

### Existing Automated Regression Suites
- `tests/test_audio_assembly.py` + `tests/test_timing_aligner.py` + `tests/test_translation.py`: **`48/48 PASSED` (`27.51 s`, exit `0`)**.

---

## 3. Live `7.10 m` Hindi Verification Summary
- **`max_overlap_duration` plunged from `6.455 s` → `0.441 s` (`-93.2%`)**!
- **`unexpected_silence_count` dropped from `9` → `5` (`-44.4%`)**!
- **Cluster logs confirm gentle uniform tempo** (`1.061× – 1.072×`) instead of harsh single-turn spikes, zero words truncated, `0` clipped samples, and `0.0 s` A/V container drift.
- **`dubbing_pipeline.py` `OUTPUT_FOLDER` fix verified LIVE:** `parts=1` cleanly returned inside the isolated temp `OUTPUT_FOLDER`.
