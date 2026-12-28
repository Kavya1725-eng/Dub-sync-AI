"""PHASE 2F — GPU Performance Profiling & Safe Inference Acceleration Benchmark.

Stages:
  1. Fine-grained per-stage bottleneck profile (load, ref preprocess, text, mel, DiT ODE,
     Vocos decode, limiter+atempo, WAV write)
  2. Controlled 12-clip matrix (HOST/GUEST × HI short/med/long + KN short/med/long revised 2E)
     comparing:
       C0_baseline_fp32_nfe32     (unmodified infer_process path)
       C1_refcache_fp32_nfe32     (cached 3D ref mel tensor + inference_mode, zero pydub/IO)
       C2_refcache_bf16_nfe32     (C1 + bf16 autocast on DiT, fp32 Vocos)
       C3_refcache_bf16_nfe24     (C2 + nfe_step=24)
       C4_refcache_bf16_nfe16     (C2 + nfe_step=16)
       C5_refcache_fp16_nfe16     (C1 + fp16 autocast on DiT, fp32 Vocos)
       C6_batched_b2_bf16_nfe16   (true batch=2, independent speaker conditioning preserved)
       C7_batched_b2_bf16_nfe32   (true batch=2, full nfe_step=32)
  3. Objective quality regression (HI Whisper beam=5 CER, Resemblyzer sim/margin,
     F0 median & std, DR, true-peak dBTP, clipping, overflow w/ conditional +0.50s borrow)

Strict Thermal Safety:
  - Hard abort immediately if post-call GPU temp >= 85°C
  - Cools down between configs whenever temp >= 72°C

Does NOT modify Flask app, PostgreSQL, Parler-TTS, original WAVs, `temp/IndicF5_repo/`,
Phase 2A-2E results, CUDA drivers, or main `.venv`. Punjabi NEVER used or added.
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

_tg = types.ModuleType("f5_tts.model.trainer")


class _DisabledTrainer:
    def __init__(self, *a, **kw):
        raise RuntimeError("Trainer disabled in inference-only mode.")


_tg.Trainer = _DisabledTrainer
sys.modules.setdefault("f5_tts.model.trainer", _tg)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as sig  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text  # noqa: E402
from f5_tts.model.utils import convert_char_to_pinyin  # noqa: E402
from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.duration_fit import find_ffmpeg_executable, fit_duration_single_pass  # noqa: E402
from voice_engine.preprocessing.silence_trimmer import trim_edge_silence  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

MODEL_ID = "ai4bharat/IndicF5"
CKPT_REV = "fb652a96e508091045890dae5bb99fe511facbcf"
EVAL_SET_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
P2E_JSON = ROOT / "voice_engine" / "phase2e" / "results" / "phase2e_kannada_validation_results.json"
OUT_AUDIO = HOME / "work" / "audio" / "phase2f_perf"
RES_DIR = ROOT / "voice_engine" / "phase2f" / "results"
OUT_JSON = RES_DIR / "phase2f_performance_results.json"

SEED = 20260412
SR = 24000
HOP = 256
TARGET_RMS = 0.1
MIN_GEN_S = 1.1
CFG = 2.0
SWAY = -1.0
SPEAKERS = ["SPEAKER_00_HOST", "SPEAKER_01_GUEST"]
REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}

# 12 representative clips: both speakers × HI short/med/long + KN short/med/long (revised 2E)
MATRIX = [
    ("hi", 0, "short"),
    ("hi", 8, "medium"),
    ("hi", 22, "long"),
    ("kn", 0, "short"),
    ("kn", 14, "medium"),
    ("kn", 22, "long"),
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


def cool_gpu(hi_c: int = 62, lo_c: int = 58, max_wait_s: float = 45.0) -> tuple[int, float]:
    t0 = time.perf_counter()
    smi = gpu_smi()
    if smi["temp_c"] >= 70:
        time.sleep(15.0)
        smi = gpu_smi()
    elif smi["temp_c"] >= 62:
        time.sleep(5.0)
        smi = gpu_smi()
    if smi["temp_c"] >= hi_c:
        while smi["temp_c"] > lo_c and (time.perf_counter() - t0) < max_wait_s:
            time.sleep(3.0)
            smi = gpu_smi()
    return smi["temp_c"], round(time.perf_counter() - t0, 1)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo), 4)


def true_peak_dbtp(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    up = sig.resample_poly(x.astype(np.float64), up=4, down=1)
    return round(20.0 * math.log10(max(float(np.max(np.abs(up))), 1e-9)), 2)


def normalize_and_limit(raw_f: np.ndarray, target_dbfs: float = -20.0, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, dict]:
    rms = float(np.sqrt(np.mean(np.square(raw_f)))) + 1e-9
    gain_db = target_dbfs - 20.0 * math.log10(rms)
    g = raw_f * (10.0 ** (gain_db / 20.0))
    ceil = 10.0 ** (ceiling_dbtp / 20.0)
    knee = 0.75 * ceil
    ax = np.abs(g)
    y = g.copy().astype(np.float32)
    mask = ax > knee
    max_gr = 0.0
    if np.any(mask):
        over = ax[mask] - knee
        room = ceil - knee
        comp = knee + room * np.tanh(over / room)
        y[mask] = np.sign(g[mask]) * comp
        max_gr = round(float(np.max(20.0 * np.log10(ax[mask] / np.maximum(comp, 1e-9)))), 2)
    tp = true_peak_dbtp(y)
    if tp > ceiling_dbtp:
        y = y * (10.0 ** ((ceiling_dbtp - tp - 0.05) / 20.0))
        tp = true_peak_dbtp(y)
    return y.astype(np.float32), {"max_gr_db": max_gr, "tp_dbtp": tp}


def cer(ref: str, hyp: str) -> float:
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


def calc_duration_frames(ref_audio_frames: int, ref_dur_s: float, ref_txt: str, gen_txt: str) -> tuple[int, bool]:
    ref_b = max(1, len(ref_txt.encode("utf-8")))
    gen_b = max(1, len(gen_txt.encode("utf-8")))
    est_gen_s = ref_dur_s * (gen_b / ref_b)
    if est_gen_s < MIN_GEN_S:
        return int((ref_dur_s + MIN_GEN_S) * SR / HOP), True
    return ref_audio_frames + int(ref_audio_frames / ref_b * gen_b), False


def build_ref_mel_cache(model, profiles: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    cache = {}
    for spk in SPEAKERS:
        rp_w, rp_t = preprocess_ref_audio_text(profiles[spk]["derived_clean_wav"], REF_DEVA[spk])
        if len(rp_t[-1].encode("utf-8")) == 1:
            rp_t = rp_t + " "
        aud, sr_a = torchaudio.load(rp_w)
        if aud.shape[0] > 1:
            aud = aud.mean(dim=0, keepdim=True)
        rms = float(torch.sqrt(torch.mean(torch.square(aud))))
        if rms < TARGET_RMS:
            aud = aud * (TARGET_RMS / rms)
        if sr_a != SR:
            aud = torchaudio.transforms.Resample(sr_a, SR)(aud)
        aud = aud.to("cuda")
        with torch.inference_mode():
            mel = model.ema_model.mel_spec(aud).permute(0, 2, 1).contiguous()
        cache[spk] = {
            "rp_wav": rp_w,
            "rp_text": rp_t,
            "ref_wav_frames": aud.shape[-1] // HOP,
            "ref_mel_frames": mel.shape[1],
            "ref_dur_s": aud.shape[-1] / float(SR),
            "orig_rms": rms,
            "mel": mel,  # [1, T_ref, 100] on CUDA
        }
    torch.cuda.synchronize()
    return cache, round(time.perf_counter() - t0, 3)


def run_single_cached(model, ref_entry: dict, gen_txt: str, nfe_step: int, autocast_dtype):
    """Fast single-clip inference reusing cached 3D ref mel tensor on CUDA."""
    t_txt = time.perf_counter()
    txt_list = convert_char_to_pinyin([ref_entry["rp_text"] + gen_txt])
    dur_frames, floor_applied = calc_duration_frames(
        ref_entry["ref_wav_frames"], ref_entry["ref_dur_s"], ref_entry["rp_text"], gen_txt
    )
    txt_ms = (time.perf_counter() - t_txt) * 1000.0

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    torch.cuda.synchronize()
    t_dit = time.perf_counter()
    with torch.inference_mode():
        if autocast_dtype is not None:
            with torch.autocast("cuda", dtype=autocast_dtype):
                generated, _ = model.ema_model.sample(
                    cond=ref_entry["mel"],
                    text=txt_list,
                    duration=dur_frames,
                    steps=nfe_step,
                    cfg_strength=CFG,
                    sway_sampling_coef=SWAY,
                )
        else:
            generated, _ = model.ema_model.sample(
                cond=ref_entry["mel"],
                text=txt_list,
                duration=dur_frames,
                steps=nfe_step,
                cfg_strength=CFG,
                sway_sampling_coef=SWAY,
            )
    torch.cuda.synchronize()
    dit_ms = (time.perf_counter() - t_dit) * 1000.0

    t_voc = time.perf_counter()
    with torch.inference_mode():
        gen_sl = generated.to(torch.float32)[:, ref_entry["ref_mel_frames"] :, :].permute(0, 2, 1)
        wav = model.vocoder.decode(gen_sl)
        if ref_entry["orig_rms"] < TARGET_RMS:
            wav = wav * (ref_entry["orig_rms"] / TARGET_RMS)
        wav_np = wav.squeeze().cpu().numpy().astype(np.float32)
    torch.cuda.synchronize()
    voc_ms = (time.perf_counter() - t_voc) * 1000.0
    return wav_np, {"txt_ms": round(txt_ms, 2), "dit_ms": round(dit_ms, 2), "voc_ms": round(voc_ms, 2), "floor_applied": floor_applied}


def run_batched_pair_cached(model, ref_a: dict, txt_a: str, ref_b: dict, txt_b: str, nfe_step: int, autocast_dtype):
    """True batch=2 inference with independent speaker conditioning per item via lens masking."""
    t_len_a = ref_a["ref_mel_frames"]
    t_len_b = ref_b["ref_mel_frames"]
    max_ref = max(t_len_a, t_len_b)
    cond_a = torch.nn.functional.pad(ref_a["mel"], (0, 0, 0, max_ref - t_len_a))
    cond_b = torch.nn.functional.pad(ref_b["mel"], (0, 0, 0, max_ref - t_len_b))
    cond_bat = torch.cat([cond_a, cond_b], dim=0)
    lens_bat = torch.tensor([t_len_a, t_len_b], device="cuda", dtype=torch.long)

    dur_a, fl_a = calc_duration_frames(ref_a["ref_wav_frames"], ref_a["ref_dur_s"], ref_a["rp_text"], txt_a)
    dur_b, fl_b = calc_duration_frames(ref_b["ref_wav_frames"], ref_b["ref_dur_s"], ref_b["rp_text"], txt_b)
    # Match ref frame padding offset so generated lengths stay accurate
    dur_bat = torch.tensor([max_ref + (dur_a - t_len_a), max_ref + (dur_b - t_len_b)], device="cuda", dtype=torch.long)
    texts_bat = convert_char_to_pinyin([ref_a["rp_text"] + txt_a, ref_b["rp_text"] + txt_b])

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=autocast_dtype):
            gen_bat, _ = model.ema_model.sample(
                cond=cond_bat,
                text=texts_bat,
                duration=dur_bat,
                lens=lens_bat,
                steps=nfe_step,
                cfg_strength=CFG,
                sway_sampling_coef=SWAY,
            )
        gen_f = gen_bat.to(torch.float32)
        wa = model.vocoder.decode(gen_f[0:1, max_ref : int(dur_bat[0].item()), :].permute(0, 2, 1))
        wb = model.vocoder.decode(gen_f[1:2, max_ref : int(dur_bat[1].item()), :].permute(0, 2, 1))
        if ref_a["orig_rms"] < TARGET_RMS:
            wa = wa * (ref_a["orig_rms"] / TARGET_RMS)
        if ref_b["orig_rms"] < TARGET_RMS:
            wb = wb * (ref_b["orig_rms"] / TARGET_RMS)
        wa_np = wa.squeeze().cpu().numpy().astype(np.float32)
        wb_np = wb.squeeze().cpu().numpy().astype(np.float32)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    return (wa_np, fl_a), (wb_np, fl_b), round(total_s, 3)


def main() -> int:
    t_all = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)

    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))
    p2e = json.loads(P2E_JSON.read_text(encoding="utf-8"))
    rev_kn_map = {int(k): v["text"] for k, v in p2e["revised_translations_map"].items()}
    ff_exe = find_ffmpeg_executable()

    # Build 12 exact clips (shared across ALL configs)
    clips = []
    for spk in SPEAKERS:
        for lg, si, bucket in MATRIX:
            entry = eval_set["languages"][lg]["selected"][si]
            if lg == "kn" and si in rev_kn_map:
                txt = rev_kn_map[si]
            else:
                txt, _ = normalize_text(entry["text"], lg)
            clips.append({
                "speaker_id": spk,
                "lang": lg,
                "seg_idx": si,
                "bucket": bucket,
                "slot_s": float(entry["target_duration"]),
                "text": txt,
            })

    # Load model + strict=True 447/447
    torch.cuda.reset_peak_memory_stats()
    t_l0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt = HOME / "hf_cache" / "hub" / "models--ai4bharat--IndicF5" / "snapshots" / CKPT_REV / "model.safetensors"
    sd = load_file(str(ckpt), device="cpu")
    res = model.load_state_dict(sd, strict=True)
    msd = model.state_dict()
    max_diff = max(float((sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in sd)
    del sd, msd
    assert not res.missing_keys and not res.unexpected_keys and max_diff == 0.0
    model = model.to("cuda").eval()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t_l0, 3)

    # Precompute ref cache & measure one-time cost
    ref_cache, ref_cache_build_s = build_ref_mel_cache(model, profiles)
    print(f"STRICT 447/447 OK | cold_load={cold_load_s}s | ref_cache_build={ref_cache_build_s}s | init_smi={gpu_smi()}", flush=True)

    # Stage 1: Fine-grained warm bottleneck breakdown on HOST hi s08
    p_clip = [c for c in clips if c["speaker_id"] == "SPEAKER_00_HOST" and c["lang"] == "hi" and c["seg_idx"] == 8][0]
    t_p0 = time.perf_counter()
    _rp_w, _rp_t = preprocess_ref_audio_text(profiles["SPEAKER_00_HOST"]["derived_clean_wav"], REF_DEVA["SPEAKER_00_HOST"])
    t_ref_pydub_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
    t_p1 = time.perf_counter()
    _aud, _sr_a = torchaudio.load(_rp_w)
    _aud = _aud.to("cuda")
    with torch.inference_mode():
        _ = model.ema_model.mel_spec(_aud)
    torch.cuda.synchronize()
    t_load_mel_ms = round((time.perf_counter() - t_p1) * 1000.0, 2)

    # Warm-up 1 quick call so CUDA kernels & cuBLAS handles are initialized
    _w_warm, _ = run_single_cached(model, ref_cache["SPEAKER_00_HOST"], p_clip["text"], 16, torch.bfloat16)
    _pw, _prof_stage = run_single_cached(model, ref_cache["SPEAKER_00_HOST"], p_clip["text"], 32, None)
    t_post0 = time.perf_counter()
    _lim, _ = normalize_and_limit(_pw)
    _tx, _ = trim_edge_silence(_lim, SR)
    _tmp_w = OUT_AUDIO / "_profile_tmp.wav"
    sf.write(str(_tmp_w), _tx, SR, subtype="PCM_16")
    t_io_lim_ms = round((time.perf_counter() - t_post0) * 1000.0, 2)
    t_ff0 = time.perf_counter()
    fit_duration_single_pass(str(_tmp_w), str(OUT_AUDIO / "_profile_fit.wav"), p_clip["slot_s"], min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)
    t_atempo_ms = round((time.perf_counter() - t_ff0) * 1000.0, 2)

    stage1_profile = {
        "clip": "SPEAKER_00_HOST hi seg08 (medium, nfe=32, fp32)",
        "cold_model_load_s": cold_load_s,
        "one_time_ref_cache_build_s": ref_cache_build_s,
        "per_call_ref_pydub_preprocess_ms": t_ref_pydub_ms,
        "per_call_wav_load_plus_mel_ms": t_load_mel_ms,
        "per_call_text_pinyin_ms": _prof_stage["txt_ms"],
        "per_call_dit_ode_sample_ms": _prof_stage["dit_ms"],
        "per_call_vocos_decode_ms": _prof_stage["voc_ms"],
        "per_call_limiter_trim_wav_io_ms": t_io_lim_ms,
        "per_call_ffmpeg_atempo_ms": t_atempo_ms,
    }
    print("STAGE 1 PROFILE:", json.dumps(stage1_profile, indent=2), flush=True)

    # Single-clip configs
    SINGLE_CONFIGS = [
        ("C0_baseline_fp32_nfe32", "baseline", 32, None),
        ("C1_refcache_fp32_nfe32", "cached", 32, None),
        ("C2_refcache_bf16_nfe32", "cached", 32, torch.bfloat16),
        ("C3_refcache_bf16_nfe24", "cached", 24, torch.bfloat16),
        ("C4_refcache_bf16_nfe16", "cached", 16, torch.bfloat16),
        ("C5_refcache_fp16_nfe16", "cached", 16, torch.float16),
    ]
    BATCH_CONFIGS = [
        ("C6_batched_b2_bf16_nfe16", 16, torch.bfloat16),
        ("C7_batched_b2_bf16_nfe32", 32, torch.bfloat16),
    ]

    all_results = []
    thermal_abort = False

    def finalize_clip(cfg_name: str, c: dict, raw_f: np.ndarray, wall_s: float, smi: dict, pk_a: float, pk_r: float, floor_ap: bool, extra: dict | None = None):
        has_nan = bool(np.isnan(raw_f).any() or np.isinf(raw_f).any())
        if has_nan:
            return {
                "config": cfg_name, "speaker_id": c["speaker_id"], "lang": c["lang"], "seg_idx": c["seg_idx"],
                "bucket": c["bucket"], "slot_s": c["slot_s"], "text": c["text"],
                "has_nan_inf": True, "wall_s": round(wall_s, 3), "gpu_smi": smi,
            }
        lim_f, lim_meta = normalize_and_limit(raw_f)
        p_lim = OUT_AUDIO / cfg_name / f"{c['speaker_id']}_{c['lang']}_s{c['seg_idx']:02d}.wav"
        p_tr = OUT_AUDIO / cfg_name / f"{c['speaker_id']}_{c['lang']}_s{c['seg_idx']:02d}_trim.wav"
        p_fit = OUT_AUDIO / cfg_name / f"{c['speaker_id']}_{c['lang']}_s{c['seg_idx']:02d}_fit.wav"
        p_lim.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p_lim), lim_f, SR, subtype="PCM_16")
        tx, trim_rep = trim_edge_silence(lim_f, SR)
        sf.write(str(p_tr), tx, SR, subtype="PCM_16")
        fit_strict = fit_duration_single_pass(str(p_tr), str(p_fit), c["slot_s"], min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)
        # Conditional +0.50 s pause borrow ONLY when strict overflow > 0.05 s
        if fit_strict.overflow_s > 0.05:
            fit_final = fit_duration_single_pass(str(p_tr), str(p_fit), c["slot_s"] + 0.50, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)
            borrowed = True
        else:
            fit_final = fit_strict
            borrowed = False
        qa = analyze_wav(p_lim)
        dur_s = qa["duration_s"]
        ref_f0 = profiles[c["speaker_id"]]["f0_median_hz"]
        gf0 = qa.get("f0_median_hz")
        row = {
            "config": cfg_name, "speaker_id": c["speaker_id"], "lang": c["lang"], "seg_idx": c["seg_idx"],
            "bucket": c["bucket"], "slot_s": c["slot_s"], "text": c["text"],
            "floor_applied": floor_ap, "has_nan_inf": False,
            "wall_s": round(wall_s, 3), "dur_s": dur_s, "rtf": round(wall_s / max(0.05, dur_s), 4),
            "peak_vram_alloc_mb": pk_a, "peak_vram_res_mb": pk_r, "gpu_smi": smi,
            "tp_dbtp": lim_meta["tp_dbtp"], "max_gr_db": lim_meta["max_gr_db"], "clipped": qa["clipped"],
            "dr_db": qa["dynamic_range_db_p95_p10"], "rolloff95_hz": qa["rolloff95_hz"],
            "e_gt_8k_pct": qa["energy_above_8k_pct"], "lead_sil_s": qa["lead_sil_s"], "trail_sil_s": qa["trail_sil_s"],
            "f0_med_hz": gf0, "f0_std_st": qa.get("f0_std_semitones"),
            "f0_delta_vs_ref_st": round(12.0 * math.log2(gf0 / ref_f0), 3) if (ref_f0 and gf0 and gf0 > 0) else None,
            "strict_overflow_s": fit_strict.overflow_s,
            "final_overflow_s": fit_final.overflow_s,
            "pause_borrowed": borrowed,
            "wav_limited": str(p_lim),
            "wav_trimmed": str(p_tr),
        }
        if extra:
            row.update(extra)
        return row

    for cfg_name, mode, nfe, dtype in SINGLE_CONFIGS:
        if thermal_abort:
            break
        cool_gpu(hi_c=68, lo_c=58, max_wait_s=45.0)
        print(f"\n--- Running {cfg_name} (12 clips) ---", flush=True)
        for c in clips:
            cool_gpu(hi_c=64, lo_c=58, max_wait_s=45.0)
            torch.cuda.reset_peak_memory_stats()
            if mode == "baseline":
                re = ref_cache[c["speaker_id"]]
                dur_f, fl_ap = calc_duration_frames(re["ref_wav_frames"], re["ref_dur_s"], re["rp_text"], c["text"])
                fix_d = round((dur_f * HOP) / SR, 3) if fl_ap else None
                torch.manual_seed(SEED)
                torch.cuda.manual_seed_all(SEED)
                np.random.seed(SEED)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                rp_w, rp_t = preprocess_ref_audio_text(profiles[c["speaker_id"]]["derived_clean_wav"], REF_DEVA[c["speaker_id"]])
                warr, _, _ = infer_process(
                    rp_w, rp_t, c["text"], model.ema_model, model.vocoder,
                    mel_spec_type="vocos", nfe_step=nfe, cfg_strength=CFG, speed=1.0,
                    fix_duration=fix_d, device="cuda",
                )
                torch.cuda.synchronize()
                ws = time.perf_counter() - t0
                raw_f = np.asarray(warr, dtype=np.float32)
                extra = None
            else:
                t0 = time.perf_counter()
                raw_f, extra = run_single_cached(model, ref_cache[c["speaker_id"]], c["text"], nfe, dtype)
                ws = time.perf_counter() - t0
                fl_ap = extra.pop("floor_applied")
            smi = gpu_smi()
            pk_a = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            pk_r = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
            row = finalize_clip(cfg_name, c, raw_f, ws, smi, pk_a, pk_r, fl_ap, extra)
            all_results.append(row)
            print(f"  {c['speaker_id'][-5:]} {c['lang']} s{c['seg_idx']:02d} dur={row.get('dur_s')}s wall={ws:.2f}s RTF={row.get('rtf')}x vram={pk_a}MiB T={smi['temp_c']}C nan={row['has_nan_inf']}", flush=True)
            if smi["temp_c"] >= 85:
                print(f"THERMAL HARD STOP at {smi['temp_c']}C >= 85C!", flush=True)
                thermal_abort = True
                break

    for cfg_name, nfe, dtype in BATCH_CONFIGS:
        if thermal_abort:
            break
        cool_gpu(hi_c=68, lo_c=58, max_wait_s=45.0)
        print(f"\n--- Running {cfg_name} (6 pairs = 12 clips, true batch=2) ---", flush=True)
        # Pair HOST + GUEST of exact same (lang, seg_idx) — tests independent speaker conditioning in one batch!
        for lg, si, bucket in MATRIX:
            cool_gpu(hi_c=64, lo_c=58, max_wait_s=45.0)
            ca = [c for c in clips if c["speaker_id"] == "SPEAKER_00_HOST" and c["lang"] == lg and c["seg_idx"] == si][0]
            cb = [c for c in clips if c["speaker_id"] == "SPEAKER_01_GUEST" and c["lang"] == lg and c["seg_idx"] == si][0]
            torch.cuda.reset_peak_memory_stats()
            (wa, fla), (wb, flb), pair_wall = run_batched_pair_cached(
                model, ref_cache["SPEAKER_00_HOST"], ca["text"], ref_cache["SPEAKER_01_GUEST"], cb["text"], nfe, dtype
            )
            smi = gpu_smi()
            pk_a = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            pk_r = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
            # Amortized wall time = pair_wall / 2 for fair per-clip throughput comparison
            ra = finalize_clip(cfg_name, ca, wa, pair_wall / 2.0, smi, pk_a, pk_r, fla, {"pair_wall_s": pair_wall})
            rb = finalize_clip(cfg_name, cb, wb, pair_wall / 2.0, smi, pk_a, pk_r, flb, {"pair_wall_s": pair_wall})
            all_results.extend([ra, rb])
            print(f"  PAIR {lg} s{si:02d} pair_wall={pair_wall:.2f}s amort={pair_wall/2:.2f}s RTF=({ra.get('rtf')},{rb.get('rtf')})x vram={pk_a}MiB T={smi['temp_c']}C", flush=True)
            if smi["temp_c"] >= 85:
                print(f"THERMAL HARD STOP at {smi['temp_c']}C >= 85C!", flush=True)
                thermal_abort = True
                break

    del model, ref_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 4: Objective Quality Regression (Resemblyzer + Whisper HI beam=5!)
    print("\nRunning Resemblyzer + Hindi Whisper small (beam=5) regression across all configs...", flush=True)
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav

    enc = VoiceEncoder("cpu")
    ref_embs = {sp: enc.embed_utterance(preprocess_wav(profiles[sp]["derived_clean_wav"])) for sp in SPEAKERS}
    for r in all_results:
        if r.get("has_nan_inf") or "wav_trimmed" not in r:
            continue
        e = enc.embed_utterance(preprocess_wav(r["wav_trimmed"]))
        own = r["speaker_id"]
        oth = [s for s in SPEAKERS if s != own][0]
        so = float(np.dot(e, ref_embs[own]))
        st = float(np.dot(e, ref_embs[oth]))
        r["sim_own"] = round(so, 4)
        r["margin"] = round(so - st, 4)
        r["own_beats_other"] = so > st

    wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
    for r in all_results:
        if r.get("has_nan_inf") or r["lang"] != "hi" or "wav_limited" not in r:
            continue
        x, sr = sf.read(r["wav_limited"], dtype="float32")
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        segs, _ = wm.transcribe(x, language="hi", beam_size=5, temperature=0.0, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        r["hi_asr_beam5"] = hyp
        r["hi_cer_beam5"] = cer(r["text"], hyp)
        r["prefix_leak"] = len(hyp.replace(" ", "")) > 1.3 * max(1, len(r["text"].replace(" ", "")))

    summary = {}
    for cfg_name in [c[0] for c in SINGLE_CONFIGS] + [c[0] for c in BATCH_CONFIGS]:
        sub = [r for r in all_results if r["config"] == cfg_name]
        if not sub:
            continue
        valid = [r for r in sub if not r.get("has_nan_inf")]
        hi_v = [r for r in valid if r["lang"] == "hi" and "hi_cer_beam5" in r]
        walls = [r["wall_s"] for r in valid]
        rtfs = [r["rtf"] for r in valid]
        summary[cfg_name] = {
            "n": len(sub),
            "nan_inf_count": len(sub) - len(valid),
            "wall_mean_s": round(statistics.mean(walls), 3) if walls else None,
            "wall_med_s": round(statistics.median(walls), 3) if walls else None,
            "wall_total_12_s": round(sum(walls), 2) if walls else None,
            "rtf_med": round(statistics.median(rtfs), 3) if rtfs else None,
            "rtf_mean": round(statistics.mean(rtfs), 3) if rtfs else None,
            "rtf_p95": percentile(rtfs, 95) if rtfs else None,
            "rtf_min": round(min(rtfs), 3) if rtfs else None,
            "rtf_le_1_achieved": any(v <= 1.0 for v in rtfs),
            "peak_vram_alloc_max_mb": max(r["peak_vram_alloc_mb"] for r in valid) if valid else None,
            "peak_vram_res_max_mb": max(r["peak_vram_res_mb"] for r in valid) if valid else None,
            "gpu_temp_max_c": max(r["gpu_smi"]["temp_c"] for r in sub),
            "clipped_count": sum(1 for r in valid if r["clipped"]),
            "tp_max_dbtp": max(r["tp_dbtp"] for r in valid) if valid else None,
            "dr_mean_db": round(statistics.mean(r["dr_db"] for r in valid), 2) if valid else None,
            "f0_std_st_mean": round(statistics.mean(r["f0_std_st"] for r in valid if r.get("f0_std_st") is not None), 3) if valid else None,
            "sim_own_mean": round(statistics.mean(r["sim_own"] for r in valid), 4) if valid else None,
            "margin_mean": round(statistics.mean(r["margin"] for r in valid), 4) if valid else None,
            "own_beats_other_pct": round(100.0 * sum(1 for r in valid if r["own_beats_other"]) / len(valid), 1) if valid else None,
            "hi_cer_beam5_med": round(statistics.median(r["hi_cer_beam5"] for r in hi_v), 4) if hi_v else None,
            "hi_cer_beam5_mean": round(statistics.mean(r["hi_cer_beam5"] for r in hi_v), 4) if hi_v else None,
            "hi_prefix_leak_count": sum(1 for r in hi_v if r["prefix_leak"]) if hi_v else None,
            "strict_ovf_count": sum(1 for r in valid if r["strict_overflow_s"] > 0.05),
            "final_ovf_count": sum(1 for r in valid if r["final_overflow_s"] > 0.05),
        }

    payload = {
        "phase": "2F",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cold_load_s": cold_load_s,
        "ref_cache_build_s": ref_cache_build_s,
        "thermal_abort": thermal_abort,
        "stage1_bottleneck_profile": stage1_profile,
        "summary_by_config": summary,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "items": all_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2F OPTIMIZATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
