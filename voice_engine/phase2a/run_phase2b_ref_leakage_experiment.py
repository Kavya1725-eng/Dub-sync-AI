"""PHASE 2B — Controlled Experiment: Fix IndicF5 English `ref_text` Prefix Leakage.

Tests 4 controlled conditioning modes using IDENTICAL:
  - Source English human recordings (clean derived slices; originals untouched)
  - Target sentences (3 Hindi + 2 Kannada = 5 per speaker -> 2 speakers × 5 × 4 = 40 clips)
  - Verified IndicF5 checkpoint (`strict=True`, 447/447 tensors, max_abs_diff = 0.0)
  - Fixed seed (20260412), `nfe_step=32`, `cfg_strength=2.0`, `speed=1.0`, eager CUDA

Conditions:
  A_en_exact      : Exact English Latin ref_text, default IndicF5 UTF-8 byte duration formula
  B_deva_phonetic : Devanagari phonetic transliteration of spoken English (NOT translation!)
  C_knda_phonetic : Kannada-script phonetic transliteration of spoken English (NOT translation!)
  D_en_char_dur   : Exact English Latin ref_text + character-proportional fix_duration
                    (isolates the UTF-8 3x byte-length bug in utils_infer.py:441-444!)

Also evaluates:
  - 4x-oversampled True-Peak (dBTP) before & after `-20 dBFS` gain boost
  - `-1.0 dBTP` soft-knee peak limiter candidate (gain reduction dB, DR delta, HI CER delta)
  - GPU thermal pacing (pauses briefly when temp >= 80°C to avoid sustained >85°C)

Does NOT modify main Flask app, PostgreSQL, original recordings, Parler-TTS,
`temp/IndicF5_repo`, or earlier benchmark results. Does NOT add Punjabi to production.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import types
import wave
from pathlib import Path

HOME = Path.home() / "dubsync_voice"
os.environ["HF_TOKEN_PATH"] = str(Path.home() / ".cache" / "huggingface" / "token")
os.environ["HF_HOME"] = str(HOME / "hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_trainer_guard = types.ModuleType("f5_tts.model.trainer")


class _DisabledTrainer:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Trainer disabled in inference-only mode.")


_trainer_guard.Trainer = _DisabledTrainer
sys.modules.setdefault("f5_tts.model.trainer", _trainer_guard)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as sig  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text  # noqa: E402
from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

MODEL_ID = "ai4bharat/IndicF5"
CKPT_REV = "fb652a96e508091045890dae5bb99fe511facbcf"
EVAL_SET_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
OUT_AUDIO = HOME / "work" / "audio" / "phase2b_ref_leak"
OUT_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "phase2b_reference_conditioning_results.json"

SEED = 20260412
SR = 24000

# Verified exact spoken English + carefully rendered phonetic Indic-script transliterations
# (phonetic sound of the spoken English — NOT meaning translation!)
REF_TEXTS = {
    "SPEAKER_00_HOST": {
        "en_exact": "Hello, and welcome back to the podcast. If you're new here, my name is Sheena. I'm your host, and today we're joined by the wonderful Dr. Sana Sajan.",
        "deva_phonetic": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
        "knda_phonetic": "ಹೆಲೋ, ಆಂಡ್ ವೆಲ್ಕಮ್ ಬ್ಯಾಕ್ ಟು ದ ಪಾಡ್‌ಕಾಸ್ಟ್. ಇಫ್ ಯುಆರ್ ನ್ಯೂ ಹಿಯರ್, ಮೈ ನೇಮ್ ಇಸ್ ಶೀನಾ. ಐಮ್ ಯುವರ್ ಹೋಸ್ಟ್, ಆಂಡ್ ಟುಡೇ ವಿಆರ್ ಜಾಯ್ನ್ಡ್ ಬೈ ದ ವಂಡರ್‌ಫುಲ್ ಡಾಕ್ಟರ್ ಸನಾ ಸಾಜನ್.",
    },
    "SPEAKER_01_GUEST": {
        "en_exact": "I'm so excited to be here because, you know, it's just every day.",
        "deva_phonetic": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
        "knda_phonetic": "ಐಮ್ ಸೋ ಎಕ್ಸೈಟೆಡ್ ಟು ಬಿ ಹಿಯರ್ ಬಿಕಾಸ್, ಯು ನೋ, ಇಟ್ಸ್ ಜಸ್ಟ್ ಎವ್ರಿ ಡೇ.",
    },
}

TARGETS = [
    ("hi", 0, "short"),
    ("hi", 8, "medium"),
    ("hi", 9, "medium"),
    ("kn", 0, "short"),
    ("kn", 8, "medium"),
]

CONDITIONS = [
    ("A_en_exact", "en_exact", False),
    ("B_deva_phonetic", "deva_phonetic", False),
    ("C_knda_phonetic", "knda_phonetic", False),
    ("D_en_char_dur", "en_exact", True),
]


def gpu_smi() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip().split(",")
    return {
        "gpu_util_pct": int(raw[0].strip()),
        "vram_used_mb": int(raw[1].strip()),
        "vram_free_mb": int(raw[2].strip()),
        "temp_c": int(raw[3].strip()),
        "power_w": float(raw[4].strip()),
    }


def thermal_guard(threshold_c: int = 80, max_wait_s: float = 12.0) -> int:
    waited = 0.0
    smi = gpu_smi()
    while smi["temp_c"] >= threshold_c and waited < max_wait_s:
        time.sleep(2.0)
        waited += 2.0
        smi = gpu_smi()
    return smi["temp_c"]


def true_peak_dbtp(x: np.ndarray) -> float:
    """Estimate true peak (dBTP) using 4x polyphase oversampling."""
    if x.size == 0:
        return -120.0
    up = sig.resample_poly(x.astype(np.float64), up=4, down=1)
    tp = float(np.max(np.abs(up)))
    return round(20.0 * math.log10(max(tp, 1e-9)), 2)


def apply_model_py_gain(x: np.ndarray, target_dbfs: float = -20.0) -> tuple[np.ndarray, float]:
    """Replicate IndicF5 model.py:117-120 gain normalization (no limiter -> clips!)."""
    rms = float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    cur_dbfs = 20.0 * math.log10(rms)
    gain_db = target_dbfs - cur_dbfs
    y = x * (10.0 ** (gain_db / 20.0))
    return np.clip(y, -1.0, 1.0).astype(np.float32), round(gain_db, 2)


def apply_soft_knee_limiter(x: np.ndarray, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, dict]:
    """Smooth sample-domain lookahead-free soft-knee true-peak limiter targeting -1.0 dBTP.

    Uses gentle tanh saturation above knee (0.75 * ceiling) plus post true-peak trim if needed,
    avoiding hard PCM clipping and envelope pumping on speech consonants.
    """
    ceil = 10.0 ** (ceiling_dbtp / 20.0)  # ~0.89125 for -1.0 dBTP
    knee = 0.75 * ceil
    ax = np.abs(x)
    y = x.copy().astype(np.float32)
    mask = ax > knee
    max_gr_db = 0.0
    if np.any(mask):
        over = ax[mask] - knee
        room = ceil - knee
        compressed = knee + room * np.tanh(over / room)
        y[mask] = np.sign(x[mask]) * compressed
        max_gr_db = round(float(np.max(20.0 * np.log10(ax[mask] / np.maximum(compressed, 1e-9)))), 2)
    # Final true-peak safety trim if 4x oversampled peak still exceeds ceiling
    tp_db = true_peak_dbtp(y)
    trim_db = 0.0
    if tp_db > ceiling_dbtp:
        trim_db = round(ceiling_dbtp - tp_db - 0.05, 2)
        y = y * (10.0 ** (trim_db / 20.0))
        tp_db = true_peak_dbtp(y)
    return y.astype(np.float32), {
        "ceiling_dbtp": ceiling_dbtp,
        "pct_samples_in_knee": round(100.0 * float(np.mean(mask)), 3),
        "max_gain_reduction_db": max_gr_db,
        "post_trim_db": trim_db,
        "final_tp_dbtp": tp_db,
    }


def char_error_rate(ref: str, hyp: str) -> float:
    r = "".join(ref.split())
    h = "".join(hyp.split())
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rc == hc else 1))
            prev = cur
    return round(dp[-1] / len(r), 4)


def main() -> int:
    t_all = time.perf_counter()
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))

    # 1. Load model + strict=True verification (447/447 tensors, max_abs_diff=0.0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt_path = HOME / "hf_cache" / "hub" / "models--ai4bharat--IndicF5" / "snapshots" / CKPT_REV / "model.safetensors"
    raw_sd = load_file(str(ckpt_path), device="cpu")
    load_res = model.load_state_dict(raw_sd, strict=True)
    msd = model.state_dict()
    max_diff = max(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in raw_sd)
    del raw_sd, msd
    assert not load_res.missing_keys and not load_res.unexpected_keys and max_diff == 0.0
    model = model.to("cuda").eval()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t0, 3)
    print(f"STRICT 447/447 OK (max_abs_diff=0.0) | load={cold_load_s}s", flush=True)

    # Pre-process reference audio once per (speaker, cond_text_key)
    ref_cache = {}
    for spk_id in REF_TEXTS:
        wav_p = profiles[spk_id]["derived_clean_wav"]
        for tk in ("en_exact", "deva_phonetic", "knda_phonetic"):
            rp_wav, rp_txt = preprocess_ref_audio_text(wav_p, REF_TEXTS[spk_id][tk])
            aud_t, sr_t = torchaudio.load(rp_wav)
            ref_dur_s = aud_t.shape[-1] / float(sr_t)
            ref_cache[(spk_id, tk)] = (rp_wav, rp_txt, ref_dur_s)

    items = []
    idx = 0
    total = len(REF_TEXTS) * len(TARGETS) * len(CONDITIONS)

    for spk_id in ("SPEAKER_00_HOST", "SPEAKER_01_GUEST"):
        for lang, seg_idx, bucket in TARGETS:
            entry = eval_set["languages"][lang]["selected"][seg_idx]
            norm_txt, _ = normalize_text(entry["text"], lang)
            slot_s = float(entry["target_duration"])

            for cond_id, text_key, use_char_dur in CONDITIONS:
                temp_pre = thermal_guard(threshold_c=80, max_wait_s=12.0)
                rp_wav, rp_txt, ref_dur_s = ref_cache[(spk_id, text_key)]

                fix_dur = None
                if use_char_dur:
                    # Character-proportional duration instead of UTF-8 byte length!
                    # (ref_chars excludes trailing whitespace; preserves natural char cadence)
                    ref_chars = max(1, len(rp_txt.strip()))
                    gen_chars = max(1, len(norm_txt.strip()))
                    fix_dur = round(ref_dur_s + ref_dur_s * (gen_chars / ref_chars), 3)

                # Identical seed across all conditions for strict controlled comparison
                torch.manual_seed(SEED)
                torch.cuda.manual_seed_all(SEED)
                np.random.seed(SEED)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                ti = time.perf_counter()
                wav_arr, sr_out, _ = infer_process(
                    rp_wav,
                    rp_txt,
                    norm_txt,
                    model.ema_model,
                    model.vocoder,
                    mel_spec_type="vocos",
                    nfe_step=32,
                    cfg_strength=2.0,
                    speed=1.0,
                    fix_duration=fix_dur,
                    device="cuda",
                )
                torch.cuda.synchronize()
                wall_s = time.perf_counter() - ti
                smi = gpu_smi()

                raw_f = np.asarray(wav_arr, dtype=np.float32)
                # Raw waveform stats (before any gain)
                tp_raw = true_peak_dbtp(raw_f)
                # Simulated model.py -20 dBFS hard gain (replicates clipping defect!)
                gain_f, gain_applied_db = apply_model_py_gain(raw_f, target_dbfs=-20.0)
                tp_gain_preclip = true_peak_dbtp(raw_f * (10.0 ** (gain_applied_db / 20.0)))
                clipped_gain = int(np.sum(np.abs(raw_f * (10.0 ** (gain_applied_db / 20.0))) >= 0.999))
                # Candidate: -20 dBFS gain followed by -1.0 dBTP soft-knee limiter
                lim_f, lim_stats = apply_soft_knee_limiter(
                    raw_f * (10.0 ** (gain_applied_db / 20.0)), ceiling_dbtp=-1.0
                )

                sub_dir = OUT_AUDIO / cond_id / spk_id / lang
                sub_dir.mkdir(parents=True, exist_ok=True)
                p_gain = sub_dir / f"seg{seg_idx:02d}_{bucket}_gain.wav"
                p_lim = sub_dir / f"seg{seg_idx:02d}_{bucket}_limited.wav"
                sf.write(str(p_gain), gain_f, sr_out, subtype="PCM_16")
                sf.write(str(p_lim), lim_f, sr_out, subtype="PCM_16")

                with wave.open(str(p_lim), "rb") as wf:
                    wav_ok = (wf.getframerate() == SR and wf.getnchannels() == 1 and wf.getnframes() > 0)

                qa_gain = analyze_wav(p_gain)
                qa_lim = analyze_wav(p_lim, compute_f0=False)
                dur_s = qa_gain["duration_s"]
                rtf = round(wall_s / max(0.05, dur_s), 3)

                items.append({
                    "idx": idx,
                    "cond_id": cond_id,
                    "speaker_id": spk_id,
                    "lang": lang,
                    "seg_idx": seg_idx,
                    "bucket": bucket,
                    "slot_s": slot_s,
                    "text_norm": norm_txt,
                    "ref_dur_s": round(ref_dur_s, 3),
                    "ref_chars": len(rp_txt.strip()),
                    "ref_utf8_bytes": len(rp_txt.encode("utf-8")),
                    "gen_chars": len(norm_txt.strip()),
                    "gen_utf8_bytes": len(norm_txt.encode("utf-8")),
                    "fix_duration_override_s": fix_dur,
                    "wav_gain": str(p_gain),
                    "wav_limited": str(p_lim),
                    "wav_decodable": wav_ok,
                    "wall_s": round(wall_s, 3),
                    "dur_s": dur_s,
                    "rtf": rtf,
                    "peak_vram_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                    "peak_vram_res_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
                    "temp_pre_c": temp_pre,
                    "gpu_smi": smi,
                    "tp_raw_dbtp": tp_raw,
                    "gain_applied_db": gain_applied_db,
                    "tp_after_gain_preclip_dbtp": tp_gain_preclip,
                    "clipped_samples_gain": clipped_gain,
                    "limiter": lim_stats,
                    "metrics_gain": qa_gain,
                    "metrics_limited": qa_lim,
                })
                print(
                    f"[{idx+1:02d}/{total}] {cond_id:15s} {spk_id[-5:]} {lang}/seg{seg_idx:02d} "
                    f"dur={dur_s:.2f}s(slot={slot_s:.2f}s) wall={wall_s:.2f}s RTF={rtf:.2f}x "
                    f"clip_gain={clipped_gain} tp_lim={lim_stats['final_tp_dbtp']}dBTP T={smi['temp_c']}C",
                    flush=True,
                )
                idx += 1

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2B Identity (Resemblyzer) + Hindi Whisper CER (prefix leak ratio!)
    print("Running Resemblyzer + Hindi Whisper small CER scoring...", flush=True)
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav

    enc = VoiceEncoder("cpu")
    ref_embs = {sp: enc.embed_utterance(preprocess_wav(profiles[sp]["derived_clean_wav"])) for sp in REF_TEXTS}
    for it in items:
        e = enc.embed_utterance(preprocess_wav(it["wav_limited"]))
        own = it["speaker_id"]
        oth = [s for s in REF_TEXTS if s != own][0]
        s_own = float(np.dot(e, ref_embs[own]))
        s_oth = float(np.dot(e, ref_embs[oth]))
        it["sim_to_own_ref"] = round(s_own, 4)
        it["sim_to_other_ref"] = round(s_oth, 4)
        it["margin_own_minus_other"] = round(s_own - s_oth, 4)

    wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
    for it in items:
        if it["lang"] != "hi":
            continue
        for label, path_k in (("gain", "wav_gain"), ("limited", "wav_limited")):
            x, sr = sf.read(it[path_k], dtype="float32")
            if sr != 16000:
                x = librosa.resample(x, orig_sr=sr, target_sr=16000)
            segs, _ = wm.transcribe(x, language="hi", beam_size=1, vad_filter=False)
            hyp = " ".join(s.text.strip() for s in segs).strip()
            it[f"hi_asr_{label}"] = hyp
            it[f"hi_cer_{label}"] = char_error_rate(it["text_norm"], hyp)
            if label == "limited":
                it["hi_len_ratio_asr_over_ref"] = round(
                    len(hyp.replace(" ", "")) / max(1, len(it["text_norm"].replace(" ", ""))), 2
                )
                it["prefix_leak_suspected"] = it["hi_len_ratio_asr_over_ref"] > 1.3

    # Aggregate by condition
    summary = {}
    for cond_id, _, _ in CONDITIONS:
        sub = [x for x in items if x["cond_id"] == cond_id]
        hi_sub = [x for x in sub if x["lang"] == "hi"]
        kn_sub = [x for x in sub if x["lang"] == "kn"]
        summary[cond_id] = {
            "n": len(sub),
            "dur_mean_s": round(statistics.mean(x["dur_s"] for x in sub), 3),
            "dur_hi_mean_s": round(statistics.mean(x["dur_s"] for x in hi_sub), 3),
            "dur_kn_mean_s": round(statistics.mean(x["dur_s"] for x in kn_sub), 3),
            "rtf_med": round(statistics.median(x["rtf"] for x in sub), 3),
            "rtf_mean": round(statistics.mean(x["rtf"] for x in sub), 3),
            "wall_mean_s": round(statistics.mean(x["wall_s"] for x in sub), 3),
            "peak_vram_alloc_max_mb": max(x["peak_vram_alloc_mb"] for x in sub),
            "temp_max_c": max(x["gpu_smi"]["temp_c"] for x in sub),
            "clipped_gain_count": sum(1 for x in sub if x["clipped_samples_gain"] > 0),
            "clipped_limited_count": sum(1 for x in sub if x["metrics_limited"]["clipped"]),
            "dr_gain_mean_db": round(statistics.mean(x["metrics_gain"]["dynamic_range_db_p95_p10"] for x in sub), 2),
            "dr_lim_mean_db": round(statistics.mean(x["metrics_limited"]["dynamic_range_db_p95_p10"] for x in sub), 2),
            "limiter_max_gr_db_max": max(x["limiter"]["max_gain_reduction_db"] for x in sub),
            "sim_to_own_mean": round(statistics.mean(x["sim_to_own_ref"] for x in sub), 4),
            "margin_own_minus_other_mean": round(statistics.mean(x["margin_own_minus_other"] for x in sub), 4),
            "hi_cer_gain_med": round(statistics.median(x["hi_cer_gain"] for x in hi_sub), 4),
            "hi_cer_lim_med": round(statistics.median(x["hi_cer_limited"] for x in hi_sub), 4),
            "hi_cer_lim_mean": round(statistics.mean(x["hi_cer_limited"] for x in hi_sub), 4),
            "hi_prefix_leak_count": sum(1 for x in hi_sub if x["prefix_leak_suspected"]),
            "hi_prefix_leak_pct": round(100.0 * sum(1 for x in hi_sub if x["prefix_leak_suspected"]) / len(hi_sub), 1),
        }

    payload = {
        "experiment": "PHASE2B_REF_LEAKAGE_AND_TRUE_PEAK_LIMITER",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cold_load_s": cold_load_s,
        "seed": SEED,
        "ref_texts": REF_TEXTS,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "summary_by_condition": summary,
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2B CONTROLLED SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
