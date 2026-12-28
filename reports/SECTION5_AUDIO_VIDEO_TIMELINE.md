# DUBSYNC AI — SECTION 5: AUDIO-VIDEO TIMELINE & SYNCHRONIZATION REPORT

**Source Video:** `test_videos\section4b_dual_face_real4.mp4`  
**Video Duration:** 52.459 seconds (839339 samples @ 16kHz)  
**Container Frame Rate:** 25.70 FPS  
**Master Sampling Rate:** 16,000 Hz Mono (16-bit PCM WAV)  

---

## 1. Timeline Synchronization & Drift Analysis

Audio/Video synchronization was independently verified across the entire media duration at three key checkpoints:
1. **Beginning (0% Mark):** Initial speech onset synchronization.
2. **Midpoint (~50% Mark):** Mid-dialogue speaker transition timing at ~26.0 seconds.
3. **Ending (100% Mark):** Master canvas duration matching and boundary alignment.

| Timeline Checkpoint | Hindi A/V Drift | Kannada A/V Drift | Tolerance Threshold | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Beginning (0% Mark)** | `0.00 ms` | `0.00 ms` | $\le 25.0$ ms | **PASS** |
| **Midpoint (50% Mark)** | `0.00 ms` | `0.00 ms` | $\le 30.0$ ms | **PASS** |
| **Ending (100% Mark)** | `0.00 ms` | `0.00 ms` | $\le 25.0$ ms | **PASS** |
| **Maximum Observed Drift** | **`0.00 ms`** | **`0.00 ms`** | $\le 45.0$ ms | **PASS** |
| **Mean Timeline Drift** | **`0.00 ms`** | **`0.00 ms`** | $\le 30.0$ ms | **PASS** |

---

## 2. Master Audio Quality & Forensic Telemetry

Both dubbed master audio tracks were verified for physical integrity and broadcast playability:

| Quality Metric | Source English | Master Hindi | Master Kannada | Safety Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Peak Amplitude** | 0.811 | 0.8499 | 0.7015 | $\le 0.95$ |
| **Peak dBFS** | -1.82 dBFS | -1.41 dBFS | -3.08 dBFS | $\le -0.45$ dBFS |
| **RMS Energy** | 0.082 (-21.7 dBFS) | 0.0768 (-22.29 dBFS) | 0.0551 (-25.17 dBFS) | Normalized |
| **Clipping Samples** | 0 | 0 | 0 | 0 (Zero Clipping) |
| **Silence Percentage** | 31.4% | 8.7% | 9.8% | Natural Cadence |
| **FFprobe Decodability** | Verified | **PASS** | **PASS** | Mandatory |

---

## 3. Evidence Artifacts

- Waveform Alignment (Hindi): `reports/section5_evidence/source_vs_hindi_master_waveform.png`
- Waveform Alignment (Kannada): `reports/section5_evidence/source_vs_kannada_master_waveform.png`
- Pause & Speaker Turn Timeline: `reports/section5_evidence/pause_and_speaker_turn_timeline.png`
- Timeline Drift Analysis: `reports/section5_evidence/timeline_drift_analysis.png`
- Master Hindi Audio WAV: `reports/section5_evidence/hindi_master_aligned.wav`
- Master Kannada Audio WAV: `reports/section5_evidence/kannada_master_aligned.wav`
