# DubSync AI — Phase 9: Real `7.10-Minute` Long-Video Regression (HI & KN)

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Source Video:** `D:\projects\DubSync AI\uploads\youtube_a3073758d026.mp4` (`425.71 s` = `7.10 m`, `1280×720 @ 29.97 fps`, English, `95 → 71` merged units, `333.12 s` source speech)  
**JSON Evidence:**
- Baseline HI (Phase 8): [phase8_long_7m10_hi.json](file:///d:/projects/DubSync%20AI/reports/phase8_long_7m10_hi.json)
- Phase 9 HI: [phase8_long_p9_7m10_hi.json](file:///d:/projects/DubSync%20AI/reports/phase8_long_p9_7m10_hi.json)
- Phase 9 KN: [phase8_long_p9_7m10_kn.json](file:///d:/projects/DubSync%20AI/reports/phase8_long_p9_7m10_kn.json)

> **Scope note:** Per instruction, `14.23 m` and `25 m` GPU tests were **NOT** started.

---

## 1. Before vs. After Side-by-Side Comparison (`IndicF5 C4` + `Wav2Lip`, `fast` Profile)

| Metric | Phase 8 HI *(Baseline)* | **Phase 9 HI (`b3b079fb`)** | HI Delta | **Phase 9 KN (`043c2cf8`)** |
|---|---:|---:|---:|---:|
| **Job / Test Status** | `COMPLETED` *(script `parts=[]`)* | **`COMPLETED` (`PASS`, `parts=1`)** | Fixed `OUTPUT_FOLDER` | **`COMPLETED` (`PASS`, `parts=1`)** |
| **Output MP4** | `22,633,381 B` | **`22,624,384 B`** | — | **`22,619,911 B`** |
| **Decodable / Streams** | `True` (`640×360@15`, `aac 48k`) | **`True`** (`640×360@15`, `aac 48k`) | — | **`True`** (`640×360@15`, `aac 48k`) |
| **Video / Audio Dur / Drift** | `425.60 s` / `0.0 s` | **`425.60 s` / `0.0 s`** | — | **`425.60 s` / `0.0 s`** |
| **Peak / RMS / Clipped** | `0.9005` / `0.0960` / **`0`** | `0.9288` / `0.0966` / **`0`** | `0` clip | `0.9065` / `0.1003` / **`0`** |
| **TTS Provider / Fallbacks** | `indicf5` **`71/71` (`0` fb)** | `indicf5` **`71/71` (`0` fb)** | — | `indicf5` **`71/71` (`0` fb)** |
| **Source EN Speech Dur** | `333.12 s` | `333.12 s` | — | `333.12 s` |
| **Generated Target Speech** | `401.729 s` (`+20.6%`) | `401.505 s` (`+20.5%`) | `-0.224 s` | **`427.211 s` (`+28.2%`)** |
| **Adjusted Speech Dur** | `364.699 s` | `368.861 s` | `+4.16 s` *(gentler tempo)* | `385.351 s` |
| **Remaining Silence Dur** | `61.011 s` | `56.849 s` | `-4.16 s` | `40.359 s` |
| **Raw Overlaps Detected** | `32` | **`30`** | **`-2`** | `36` |
| **Max Overlap Duration** | **`6.455 s`** *(log `7.075 s`)* | **`0.441 s`** | **`-93.2%`** | **`3.897 s`** *(pre-final net)* |
| **Unexpected Silences** | **`9`** | **`5`** | **`-44.4%`** | **`4`** |
| **Timing MAE** | `995.2 ms` | `1,082.2 ms` | `+87.0 ms` | `1,497.3 ms` |
| **Speed Adj / Pause Absorbed** | `45` / `52` | `49` / `52` | — | `53` / `51` |
| **Ambient EN Suppression** | `-37.48 dB` | **`-38.24 dB`** | `-0.76 dB` | **`-39.29 dB`** |
| **TTS Stage / Wav2Lip (s)** | `577.34 / 25.95 s` | `564.54 / 25.75 s` | — | `560.77 / 27.44 s` |
| **Total Wall / Full RTF** | `658.03 s` (`1.546×`) | **`645.20 s` (`1.516×`)** | **`-12.8 s`** | **`642.66 s` (`1.510×`)** |
| **GPU Temp / VRAM** | `46°C → 63°C` / `1,876 MiB` | `50°C → 63°C` / `1,876 MiB` | Safe | `54°C → 64°C` / `1,876 MiB` |
| **Worker Exit / DB Intact** | `0` / `True` | `0` / `True` | — | `0` / `True` |

---

## 2. Exact Output Paths (All Preserved Intact)
- Phase 8 HI baseline: `D:\projects\DubSync AI\outputs\7e8e3c02-1d92-439a-9de1-d1375aeb3fba\dubbed_part_01.mp4`
- Phase 9 HI: `C:\Users\User\dubsync_voice\work\phase8_long_e2e\p9_7m10_hi_balanced\dubbed_part_01.mp4` (`22,624,384 B`) + `manifest.json`
- Phase 9 KN: `C:\Users\User\dubsync_voice\work\phase8_long_e2e\p9_7m10_kn_balanced\dubbed_part_01.mp4` (`22,619,911 B`) + `manifest.json`

---

## 3. Honest Interpretation
1. **Hindi `7.10 m` is a clear win:** `max_overlap_duration` collapsed **`6.455 s → 0.441 s` (`-93.2%`)** and unexpected silences dropped **`9 → 5` (`-44.4%`)** with `0` clipped samples and `0.0 s` A/V drift.
2. **Kannada `7.10 m` proves natural expansion is even steeper (`+28.2%`):** `427.211 s` of natural Kannada speech literally exceeded the `425.71 s` video duration at `1.0×`, yet cluster rebalancing fit all `71` complete sentences cleanly into `385.351 s` (`40.359 s` silence remaining, `0` clipping, `0.0 s` drift, `4` unexpected silences) **without truncating a single word**. Remaining raw overlap metric (`3.897 s`) reflects the pre-monotonic deficit of the densest Kannada cluster — showing LLM/NMT **meaning-preserving concise Kannada re-translation** (Phase 2E style) is still valuable for dense long Kannada videos!
