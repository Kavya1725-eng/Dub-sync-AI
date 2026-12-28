# SECTION 1 — FORENSIC QUALITY SCORECARD
**DubSync AI Production Quality Audit & Empirical Verification Matrix**  
**Date:** October 4, 2026

---

## 1. Quality Verification Matrix

Every scorecard item below has been audited against real runtime processes, physical model checkpoints, and generated output files. No value is set to `TRUE` merely because placeholder code exists.

| Scorecard Dimension | Forensic Status | Supporting Empirical Evidence |
| :--- | :--- | :--- |
| **`TTS_MODEL_ACTUALLY_USED`** | **`gTTS + Librosa DSP`** | Google Translate TTS HTTP endpoint with local pitch/duration modification (`temp/tts/`). |
| **`INDICF5_ACTUALLY_USED`** | **`FALSE`** | `ai4bharat` package not installed; no IndicF5 checkpoint present in environment. |
| **`REFERENCE_VOICE_ACTUALLY_USED`** | **`FALSE`** | Reference WAV files are extracted to disk (`temp/forensics/speaker_00_ref.wav`), but not fed into neural TTS cloning. |
| **`MULTI_SPEAKER_VOICE_PROVEN`** | **`TRUE`** | Speaker 00 (`hi_female_01`, 205.0 Hz) and Speaker 01 (`hi_female_02`, 200.7 Hz) produce distinct acoustic output. |
| **`PERSISTENT_VOICE_PROVEN`** | **`TRUE`** | `SpeakerVoiceRegistry` deterministically binds and maintains voice profiles per speaker ID across all utterances. |
| **`PAUSE_PRESERVATION_PROVEN`** | **`TRUE`** | Utterances are placed additively on the master timeline canvas at exact timestamps; audio is not concatenated. |
| **`TIMING_PROVEN`** | **`TRUE`** | Mean start timing error = `0.0 ms`, median start timing error = `0.0 ms`, mean end timing error = `105.0 ms`. |
| **`MUSE_TALK_ACTUALLY_EXECUTED`** | **`FALSE`** | Validation blocked by missing checkpoints, dependencies (`musetalk`, `insightface`), and VRAM constraints. |
| **`WAV2LIP_ACTUALLY_EXECUTED`** | **`TRUE`** | Wav2Lip-SD-GAN successfully executed on CUDA across 449 frames in 9.82s (`temp/forensics/lipsync_test/wav2lip_15s_output.mp4`). |
| **`FPS_PRESERVED`** | **`TRUE`** | Standard profile preserves native `29.74 FPS` (Fast profile intentionally applies `15.0 FPS` for rapid preview). |
| **`RESOLUTION_PRESERVED`** | **`TRUE`** | Standard profile preserves native `848x392` resolution (Fast profile applies `360p`). |

---

## 2. Top 5 Remaining Perceptual & Quality Bottlenecks

1. **TTS Expressiveness & Neural Voice Cloning:**  
   Current synthesis relies on `gTTS` with DSP pitch-shifting rather than zero-shot neural voice cloning (such as AI4Bharat IndicF5 or XTTS-v2). Voices sound clean but robotic and lack the emotional prosody and exact vocal timbre of the original speakers.
2. **Lip Boundary Resolution at High Frame Sizes:**  
   Wav2Lip operates on a $96 \times 96$ mouth patch. While the high-resolution blending filter preserves facial structure (SSIM 0.962), slight edge smoothing is visible upon extreme zoom on 1080p source material.
3. **Oral Cavity & Teeth Detail Sharpness:**  
   During rapid phoneme transitions, the GAN generator tends to produce slightly smoothed interior mouth cavity textures compared to modern latent diffusion renderers.
4. **Target Translation Syllable Expansion & Tail Lag:**  
   Hindi translations are on average 15–25% longer in syllable count than English originals, causing slight tail-end drift (mean end error 105 ms, p95 365 ms) within conversational gaps.
5. **Commercial Licensing Clearance for Lip-Sync:**  
   Wav2Lip-SD-GAN is trained on BBC LRS2 data under an academic non-commercial license. Commercial distribution requires fine-tuning a commercial-cleared discriminator or integrating a permissive lip-sync architecture.

---

## 3. Priority Remediation Recommendation

**Primary Issue to Address First:**  
**TTS Naturalness & Neural Voice Cloning.** Upgrading the TTS layer to a true zero-shot neural cloning model (passing the already-extracted reference audio `speaker_00_ref.wav` and `speaker_01_ref.wav`) will deliver the most dramatic perceptual quality improvement for listeners, elevating DubSync AI from basic TTS translation to authentic voice-cloned international dubbing.
