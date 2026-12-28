# DubSync AI — Phase 9: Root Cause Analysis (`7.10 min` Long-Video Timing Expansion)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Baseline Run:** [phase8_long_7m10_hi.json](file:///d:/projects/DubSync%20AI/reports/phase8_long_7m10_hi.json) (`job 7e8e3c02-1d92-439a-9de1-d1375aeb3fba`)  
**Source Media:** `D:\projects\DubSync AI\uploads\youtube_a3073758d026.mp4` (`425.71 s` = `7.10 m`, `1280×720 @ 29.97 fps`, `en`, `1` detected speaker `SPEAKER_00`)

---

## 1. Exact Measured Evidence From Phase 8 Baseline

| Metric | Measured Baseline (`7.10 m` HI) |
|---|---:|
| Total video timeline duration | `425.71 s` |
| Raw Whisper segments → merged units | `95` → **`71`** |
| Original English speech duration | **`333.12 s`** (`78.3%` speech density!) |
| Remaining non-speech silence in source | `92.59 s` total (`21.7%`) |
| Synthesized Hindi duration (`IndicF5 C4`) | **`401.73 s`** (**`+68.61 s` = `+20.6%` expansion**) |
| Adjusted duration after Phase 5 aligner | `364.70 s` (`45` tempo adjustments, `52` pause absorptions) |
| Remaining silence on output canvas | `61.01 s` |
| **Raw overlaps detected** | **`32`** |
| **Maximum overlap (`Seg 67 → 68` / `68 → 69` / `70 → 71`)** | **`6.455 s`** metric / **`7.075 s`** log peak (`Seg 68→69`) |
| **Unexpected silences (`> 0.5 s` gaps)** | **`9`** |
| **Timing MAE** | **`995.2 ms`** |

---

## 2. Three Confirmed Root Causes (With Log Evidence)

1. **Inherent English→Hindi Syllable Expansion Under High Speech Density (`+20.6%`):**
   - With `333.12 s` of English speech inside `425.71 s`, Hindi naturally expanded to `401.73 s` (`+68.61 s`). Even after scaling at `1.15×`, `401.73 / 1.15 = 349.33 s` still exceeded `333.12 s` by `+16.21 s`.
   - Phase 9's conservative zero-meaning-loss calque cleanup later reduced total synthesized Hindi duration from `401.729 s` to `401.505 s` (`-0.224 s`), proving empirically that the bulk of the `+20.6%` expansion is **natural Hindi syllable length**, not runaway TTS bugs or verbose boilerplate.

2. **Greedy One-Pass Forward-Shift Cascade (`audio_assembly_service.py`):**
   - Verbatim snowball trace from [dubsync.log](file:///d:/projects/DubSync%20AI/logs/dubsync.log) (`13:13:25`):
     - `Seg 23→24`: `1.302 s` → `Seg 26→27`: `1.505 s`
     - `Seg 51→52`: `1.550 s` → `Seg 53→54`: `2.586 s` → `Seg 54→55`: `2.445 s`
     - `Seg 63→64`: `0.325 s` → `Seg 65→66`: `2.590 s` → `Seg 66→67`: `2.790 s` → `Seg 67→68`: **`6.455 s`** → `Seg 68→69`: **`7.075 s`** → `Seg 70→71`: **`7.059 s`**
   - **Why `9` unexpected silences AND `7.075 s` overlaps co-existed:** the greedy single-pass loop pushed `next_seg` forward on collision **without** grouping congested segments into a cluster to borrow unused silence *before* the cluster head or distributing mild uniform tempo across the whole cluster.

3. **Hardcoded `Path("outputs")` in `dubbing_pipeline.py:618`:**
   - Ignored `app.config["OUTPUT_FOLDER"]` (same pattern fixed in `routes/api_routes.py` during Phase 8), causing isolated temp-folder harnesses to see `parts=[]` even when the MP4 was generated properly.

---

## 3. What Was NOT a Root Cause
- **NOT** IndicF5 model instability or duration runaway: `71/71` clips completed cleanly on `IndicF5 C4` with `0` fallbacks, `0` clipping, and `0.0 s` A/V container drift.
- **NOT** sentence merging failure: `95 → 71` merged cleanly.
