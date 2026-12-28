"""PHASE 2C — Stages 3 & 4: `B_deva_phonetic` + `min_1_1s` + `-1.0 dBTP` Soft-Knee Limiter.

Supports:
  --mode stage3   : 8-clip representative validation (short + medium × HOST/GUEST × HI/KN)
  --mode stage4   : Full 96-clip English-reference benchmark (ALL 48 sentences × 2 speakers)
                    Resumes safely from checkpoint JSON if interrupted or thermally paused!

Strict Thermal Safety:
  - Pre-call cooling pause when temp >= 72°C (waits until <= 65°C, max 60s)
  - Hard abort immediately if post-call temp >= 85°C (saves partial JSON cleanly!)

Zero modifications to main Flask app, PostgreSQL, original recordings, Parler-TTS,
`temp/IndicF5_repo/`, or Phase 2A/2B results. Punjabi NOT used or added anywhere.
"""

from __future__ import annotations

import argparse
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
from collections import defaultdict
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
from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.duration_fit import find_ffmpeg_executable, fit_duration_single_pass  # noqa: E402
from voice_engine.preprocessing.silence_trimmer import trim_edge_silence  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

MODEL_ID = "ai4bharat/IndicF5"
CKPT_REV = "fb652a96e508091045890dae5bb99fe511facbcf"
EVAL_SET_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
OUT_AUDIO_BASE = HOME / "work" / "audio" / "phase2c_indicf5"
RES_DIR = ROOT / "voice_engine" / "phase2a" / "results"

SEED = 20260412
SR = 24000
MIN_GEN_DURATION_S = 1.1  # Selected from Phase 2C Stage 2

REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}

SPEAKERS = ["SPEAKER_00_HOST", "SPEAKER_01_GUEST"]
STAGE3_TARGETS = [("hi", 0), ("hi", 8), ("kn", 0), ("kn", 8)]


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


def cool_gpu(hi_c: int = 62, lo_c: int = 58, max_wait_s: float = 60.0, min_rest_s: float = 15.0) -> tuple[int, float]:
    t0 = time.perf_counter()
    smi = gpu_smi()
    # Allow substantial thermal soak rest so laptop heatsink recovers before next call
    if smi["temp_c"] >= 70:
        time.sleep(min_rest_s)
        smi = gpu_smi()
    elif smi["temp_c"] >= 62:
        time.sleep(6.0)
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
    pre_clip_samples = int(np.sum(np.abs(g) >= 0.999))
    tp_pre = true_peak_dbtp(g)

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
    tp_post = true_peak_dbtp(y)
    if tp_post > ceiling_dbtp:
        y = y * (10.0 ** ((ceiling_dbtp - tp_post - 0.05) / 20.0))
        tp_post = true_peak_dbtp(y)
    return y.astype(np.float32), {
        "gain_db": round(gain_db, 2),
        "pre_limit_clipped_samples": pre_clip_samples,
        "pre_limit_tp_dbtp": tp_pre,
        "max_gain_reduction_db": max_gr,
        "final_tp_dbtp": tp_post,
    }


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


def prosody_stats(wav_path: Path) -> dict:
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < int(0.1 * sr):
        return {}
    rms = librosa.feature.rms(y=x, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
    rms_db = 20.0 * np.log10(rms + 1e-7)
    thr_db = float(np.max(rms_db)) - 30.0
    pauses, cur = 0, 0
    for b in (rms_db < thr_db):
        if b:
            cur += 1
        else:
            if cur >= 15:
                pauses += 1
            cur = 0
    cent = float(np.median(librosa.feature.spectral_centroid(y=x, sr=sr)[0]))
    mfcc = np.mean(librosa.feature.mfcc(y=x, sr=sr, n_mfcc=13), axis=1)
    return {
        "energy_std_db": round(float(np.std(rms_db)), 2),
        "internal_pauses_gt150ms": pauses,
        "centroid_med_hz": round(cent, 1),
        "mfcc_13_mean": [round(float(v), 2) for v in mfcc],
        "loudness_rms_dbfs": round(20.0 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-9), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage3", "stage4"], required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))
    ff_exe = find_ffmpeg_executable()

    if args.mode == "stage3":
        jobs = [(spk, lg, si) for spk in SPEAKERS for lg, si in STAGE3_TARGETS]
        out_dir = OUT_AUDIO_BASE / "stage3_subset"
        out_json = RES_DIR / "phase2c_stage3_subset_results.json"
        partial_json = RES_DIR / "phase2c_stage3_partial.json"
    else:
        jobs = [(spk, lg, si) for spk in SPEAKERS for lg in ("hi", "kn") for si in range(len(eval_set["languages"][lg]["selected"]))]
        out_dir = OUT_AUDIO_BASE / "stage4_full96"
        out_json = RES_DIR / "phase2c_full_validation_results.json"
        partial_json = RES_DIR / "phase2c_stage4_partial.json"

    out_dir.mkdir(parents=True, exist_ok=True)

    done_map = {}
    items = []
    if args.resume and partial_json.exists():
        saved = json.loads(partial_json.read_text(encoding="utf-8"))
        items = saved.get("items", [])
        done_map = {(x["speaker_id"], x["lang"], x["seg_idx"]): True for x in items}
        print(f"Resuming from checkpoint: {len(items)}/{len(jobs)} already complete.", flush=True)

    # Load model + strict=True 447/447 verification
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt = HOME / "hf_cache" / "hub" / "models--ai4bharat--IndicF5" / "snapshots" / CKPT_REV / "model.safetensors"
    raw_sd = load_file(str(ckpt), device="cpu")
    load_res = model.load_state_dict(raw_sd, strict=True)
    msd = model.state_dict()
    max_diff = max(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in raw_sd)
    aff_16 = {
        k: round(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()), 12)
        for k in sorted(raw_sd)
        if ".grn." in k or (".backbone.convnext." in k and k.endswith(".gamma"))
    }
    n_tensors = len(raw_sd)
    del raw_sd, msd
    if n_tensors != 447 or load_res.missing_keys or load_res.unexpected_keys or max_diff != 0.0 or len(aff_16) != 16:
        raise RuntimeError("strict=True checkpoint verification failed!")
    model = model.to("cuda").eval()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t0, 3)
    print(f"STRICT 447/447 OK (max_abs_diff=0.0, 16/16) | load={cold_load_s}s | mode={args.mode} | jobs={len(jobs)}", flush=True)

    ref_cache = {}
    for spk in SPEAKERS:
        rp_w, rp_t = preprocess_ref_audio_text(profiles[spk]["derived_clean_wav"], REF_DEVA[spk])
        aud, sr_a = torchaudio.load(rp_w)
        ref_cache[spk] = (rp_w, rp_t, aud.shape[-1] / float(sr_a))

    thermal_abort = False
    failures = []
    for idx, (spk, lg, si) in enumerate(jobs):
        if (spk, lg, si) in done_map:
            continue
        entry = eval_set["languages"][lg]["selected"][si]
        raw_txt = entry["text"]
        norm_txt, norm_rules = normalize_text(raw_txt, lg)
        bucket = entry["bucket"]
        slot_s = float(entry["target_duration"])
        rp_w, rp_t, ref_dur_s = ref_cache[spk]

        # Selected Phase 2C Stage 2 duration rule: B_deva_phonetic + min_1_1s floor
        ref_bytes = max(1, len(rp_t.encode("utf-8")))
        gen_bytes = max(1, len(norm_txt.encode("utf-8")))
        est_gen_s = ref_dur_s * (gen_bytes / ref_bytes)
        floor_applied = est_gen_s < MIN_GEN_DURATION_S
        fix_dur = round(ref_dur_s + MIN_GEN_DURATION_S, 3) if floor_applied else None

        pre_t, cool_s = cool_gpu(hi_c=62, lo_c=58, max_wait_s=60.0, min_rest_s=15.0)
        if pre_t >= 85:
            failures.append({"speaker_id": spk, "lang": lg, "seg_idx": si, "error": f"THERMAL_PRE_ABORT_{pre_t}C"})
            thermal_abort = True
            print(f"THERMAL HARD STOP BEFORE CALL [{idx+1}/{len(jobs)}]: {pre_t}C >= 85C", flush=True)
            break

        try:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            np.random.seed(SEED)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            ti = time.perf_counter()
            warr, sr_out, _ = infer_process(
                rp_w, rp_t, norm_txt, model.ema_model, model.vocoder,
                mel_spec_type="vocos", nfe_step=32, cfg_strength=2.0, speed=1.0,
                fix_duration=fix_dur, device="cuda",
            )
            torch.cuda.synchronize()
            ws = time.perf_counter() - ti
            smi = gpu_smi()

            raw_f = np.asarray(warr, dtype=np.float32)
            has_nan = bool(np.isnan(raw_f).any())
            has_inf = bool(np.isinf(raw_f).any())
            lim_f, lim_meta = normalize_and_limit(raw_f, target_dbfs=-20.0, ceiling_dbtp=-1.0)

            p_lim = out_dir / "limited" / spk / lg / f"seg{si:02d}_{bucket}.wav"
            p_trim = out_dir / "trimmed" / spk / lg / f"seg{si:02d}_{bucket}.wav"
            p_fit = out_dir / "atempo" / spk / lg / f"seg{si:02d}_{bucket}.wav"
            p_lim.parent.mkdir(parents=True, exist_ok=True)
            p_trim.parent.mkdir(parents=True, exist_ok=True)
            p_fit.parent.mkdir(parents=True, exist_ok=True)

            sf.write(str(p_lim), lim_f, sr_out, subtype="PCM_16")
            with wave.open(str(p_lim), "rb") as wf:
                wav_ok = (wf.getframerate() == SR and wf.getnchannels() == 1 and wf.getnframes() > 0)

            tx, trim_rep = trim_edge_silence(lim_f, sr_out)
            sf.write(str(p_trim), tx, sr_out, subtype="PCM_16")
            fit_rep = fit_duration_single_pass(str(p_trim), str(p_fit), slot_s, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)

            qa_lim = analyze_wav(p_lim)
            qa_fit = analyze_wav(p_fit, compute_f0=False)
            pros = prosody_stats(p_lim)
            dur_s = qa_lim["duration_s"]
            rtf = round(ws / max(0.05, dur_s), 4)

            ref_f0 = profiles[spk]["f0_median_hz"]
            gen_f0 = qa_lim.get("f0_median_hz")
            f0_delta_st = round(12.0 * math.log2(gen_f0 / ref_f0), 3) if (ref_f0 and gen_f0 and gen_f0 > 0) else None
            pk_alloc = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            pk_res = round(torch.cuda.max_memory_reserved() / 1024**2, 1)

            items.append({
                "global_idx": idx,
                "speaker_id": spk,
                "lang": lg,
                "seg_idx": si,
                "bucket": bucket,
                "slot_s": slot_s,
                "english_ref_text": entry.get("english", ""),
                "text_raw": raw_txt,
                "text_norm": norm_txt,
                "norm_rules": norm_rules,
                "est_gen_s": round(est_gen_s, 3),
                "floor_1_1s_applied": floor_applied,
                "wav_limited": str(p_lim),
                "wav_trimmed": str(p_trim),
                "wav_fitted": str(p_fit),
                "wav_decodable": wav_ok,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "wall_s": round(ws, 3),
                "dur_s": dur_s,
                "dur_ratio_raw_over_slot": round(dur_s / max(0.05, slot_s), 3),
                "rtf": rtf,
                "chars_per_s_trim": round(len(norm_txt) / max(0.1, trim_rep.trimmed_duration_s), 2),
                "peak_vram_alloc_mb": pk_alloc,
                "peak_vram_res_mb": pk_res,
                "pre_temp_c": pre_t,
                "cool_wait_s": cool_s,
                "gpu_smi": smi,
                "limiter": lim_meta,
                "metrics_limited": qa_lim,
                "metrics_fitted": qa_fit,
                "prosody": pros,
                "f0_delta_vs_ref_st": f0_delta_st,
                "trim": trim_rep.to_dict(),
                "fit": fit_rep.to_dict(),
            })
            print(
                f"[{len(items):02d}/{len(jobs)}] {spk[-5:]} {lg}/{bucket:6s} s{si:02d} "
                f"flr={int(floor_applied)} dur={dur_s:.2f}s(sl={slot_s:.2f}s) wall={ws:.2f}s "
                f"RTF={rtf:.2f}x tp={lim_meta['final_tp_dbtp']}dBTP T={smi['temp_c']}C(c={cool_s}s)",
                flush=True,
            )
            if (len(items) % 4 == 0) or (smi["temp_c"] >= 85):
                partial_json.write_text(json.dumps({"thermal_abort": smi["temp_c"] >= 85, "items": items, "failures": failures}, indent=2, ensure_ascii=False), encoding="utf-8")
            if smi["temp_c"] >= 85:
                failures.append({"speaker_id": spk, "lang": lg, "seg_idx": si, "error": f"THERMAL_POST_ABORT_{smi['temp_c']}C"})
                thermal_abort = True
                print(f"THERMAL HARD STOP AFTER CALL [{len(items)}/{len(jobs)}]: {smi['temp_c']}C >= 85C", flush=True)
                break
        except Exception as e:
            failures.append({"speaker_id": spk, "lang": lg, "seg_idx": si, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            print(f"ERROR on {spk} {lg} seg{si:02d}: {e}", flush=True)

    partial_json.write_text(json.dumps({"thermal_abort": thermal_abort, "items": items, "failures": failures}, indent=2, ensure_ascii=False), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    if not items:
        return 2

    # Objective Quality Evaluation (Stage 5): Resemblyzer + Hindi Whisper small CER
    print("Running Resemblyzer identity scoring...", flush=True)
    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder("cpu")
    ref_embs = {sp: enc.embed_utterance(preprocess_wav(profiles[sp]["derived_clean_wav"])) for sp in SPEAKERS}
    ref_mfccs = {sp: np.array(profiles[sp]["mfcc_13_mean"], dtype=np.float32) for sp in SPEAKERS}
    gen_embs = defaultdict(list)

    for it in items:
        e = enc.embed_utterance(preprocess_wav(it["wav_trimmed"]))
        own = it["speaker_id"]
        oth = [s for s in SPEAKERS if s != own][0]
        so = float(np.dot(e, ref_embs[own]))
        st = float(np.dot(e, ref_embs[oth]))
        it["sim_to_own_ref"] = round(so, 4)
        it["sim_to_other_ref"] = round(st, 4)
        it["margin_own_minus_other"] = round(so - st, 4)
        it["matched_own_speaker"] = so > st
        if it["prosody"].get("mfcc_13_mean"):
            gm = np.array(it["prosody"]["mfcc_13_mean"], dtype=np.float32)
            it["mfcc_l2_own"] = round(float(np.linalg.norm(gm[1:] - ref_mfccs[own][1:])), 2)
        gen_embs[(own, it["lang"])].append(e)

    print("Running Hindi Whisper small CER (KN omitted — no native KN ASR cached)...", flush=True)
    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
    hi_done = 0
    for it in items:
        if it["lang"] != "hi":
            continue
        x, sr = sf.read(it["wav_limited"], dtype="float32")
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        segs, _ = wm.transcribe(x, language="hi", beam_size=1, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        it["hi_asr"] = hyp
        it["hi_cer"] = cer(it["text_norm"], hyp)
        it["hi_len_ratio_asr_over_ref"] = round(len(hyp.replace(" ", "")) / max(1, len(it["text_norm"].replace(" ", ""))), 2)
        it["prefix_leak_suspected"] = it["hi_len_ratio_asr_over_ref"] > 1.3
        hi_done += 1
        if hi_done % 12 == 0:
            print(f"  HI CER {hi_done} done", flush=True)

    def agg(sub):
        if not sub:
            return {}
        walls = [x["wall_s"] for x in sub]
        rtfs = [x["rtf"] for x in sub]
        durs = [x["dur_s"] for x in sub]
        hi_s = [x for x in sub if x["lang"] == "hi" and "hi_cer" in x]
        f0d = [x["f0_delta_vs_ref_st"] for x in sub if x["f0_delta_vs_ref_st"] is not None]
        return {
            "n": len(sub),
            "all_decodable": all(x["wav_decodable"] for x in sub),
            "any_nan_inf": any(x["has_nan"] or x["has_inf"] for x in sub),
            "pre_limit_clipped_clips": sum(1 for x in sub if x["limiter"]["pre_limit_clipped_samples"] > 0),
            "post_limit_clipped_clips": sum(1 for x in sub if x["metrics_limited"]["clipped"]),
            "floor_1_1s_applied_count": sum(1 for x in sub if x["floor_1_1s_applied"]),
            "wall_mean_s": round(statistics.mean(walls), 3),
            "wall_med_s": round(statistics.median(walls), 3),
            "wall_p95_s": percentile(walls, 95),
            "rtf_mean": round(statistics.mean(rtfs), 3),
            "rtf_med": round(statistics.median(rtfs), 3),
            "rtf_p95": percentile(rtfs, 95),
            "dur_mean_s": round(statistics.mean(durs), 3),
            "dur_max_s": round(max(durs), 3),
            "lead_sil_mean_s": round(statistics.mean(x["metrics_limited"]["lead_sil_s"] for x in sub), 3),
            "trail_sil_mean_s": round(statistics.mean(x["metrics_limited"]["trail_sil_s"] for x in sub), 3),
            "dr_mean_db": round(statistics.mean(x["metrics_limited"]["dynamic_range_db_p95_p10"] for x in sub), 2),
            "tp_max_dbtp": max(x["limiter"]["final_tp_dbtp"] for x in sub),
            "max_gr_db_max": max(x["limiter"]["max_gain_reduction_db"] for x in sub),
            "sim_own_mean": round(statistics.mean(x["sim_to_own_ref"] for x in sub), 4),
            "margin_mean": round(statistics.mean(x["margin_own_minus_other"] for x in sub), 4),
            "own_beats_other_pct": round(100.0 * sum(1 for x in sub if x["matched_own_speaker"]) / len(sub), 1),
            "f0_delta_med_st": round(statistics.median(f0d), 3) if f0d else None,
            "pct_raw_in_0.88_1.18": round(100.0 * sum(1 for x in sub if 0.88 <= x["dur_ratio_raw_over_slot"] <= 1.18) / len(sub), 1),
            "pct_overflow_gt_0.05s": round(100.0 * sum(1 for x in sub if x["fit"]["overflow_s"] > 0.05) / len(sub), 1),
            "mean_overflow_s": round(statistics.mean(x["fit"]["overflow_s"] for x in sub), 3),
            "severe_runaway_gt_2x_slot": sum(1 for x in sub if x["trim"]["trimmed_duration_s"] > 2.0 * x["slot_s"]),
            "peak_vram_alloc_max_mb": max(x["peak_vram_alloc_mb"] for x in sub),
            "peak_vram_res_max_mb": max(x["peak_vram_res_mb"] for x in sub),
            "gpu_temp_max_c": max(x["gpu_smi"]["temp_c"] for x in sub),
            "hi_cer_med": round(statistics.median(x["hi_cer"] for x in hi_s), 4) if hi_s else None,
            "hi_cer_mean": round(statistics.mean(x["hi_cer"] for x in hi_s), 4) if hi_s else None,
            "hi_prefix_leak_count": sum(1 for x in hi_s if x["prefix_leak_suspected"]) if hi_s else None,
            "hi_prefix_leak_pct": round(100.0 * sum(1 for x in hi_s if x["prefix_leak_suspected"]) / len(hi_s), 1) if hi_s else None,
        }

    # Between-speaker separation on generated clips
    btw = {}
    for lg in ("hi", "kn"):
        if gen_embs[("SPEAKER_00_HOST", lg)] and gen_embs[("SPEAKER_01_GUEST", lg)]:
            bs = [float(np.dot(a, b)) for a in gen_embs[("SPEAKER_00_HOST", lg)] for b in gen_embs[("SPEAKER_01_GUEST", lg)]]
            btw[lg] = {"mean_sim": round(statistics.mean(bs), 4), "mean_dist": round(1.0 - statistics.mean(bs), 4)}

    payload = {
        "phase": "2C",
        "mode": args.mode,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cold_load_s": cold_load_s,
        "seed": SEED,
        "conditioning": "B_deva_phonetic",
        "short_utt_rule": f"min_{MIN_GEN_DURATION_S}s_floor",
        "limiter": "soft_knee_-1.0_dBTP",
        "thermal_abort": thermal_abort,
        "completed_clips": len(items),
        "target_clips": len(jobs),
        "failures": failures,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "disk_free_after_gib": round(shutil.disk_usage("C:\\").free / 1024**3, 2),
        "strict_load_report": {"total_tensors": n_tensors, "missing": 0, "unexpected": 0, "max_abs_diff": max_diff, "affected_16_all_zero": True},
        "male_voice_validation": "BLOCKED (no authorized real human male-presenting English reference with verified transcript)",
        "kannada_asr_cer": "BLOCKED (no native Kannada ASR model cached locally; faster-whisper small emits Devanagari for Kannada)",
        "summary": {
            "overall": agg(items),
            "by_lang": {lg: agg([x for x in items if x["lang"] == lg]) for lg in ("hi", "kn")},
            "by_speaker_lang": {
                f"{sp}_{lg}": agg([x for x in items if x["speaker_id"] == sp and x["lang"] == lg])
                for sp in SPEAKERS for lg in ("hi", "kn")
            },
            "host_vs_guest_generated": btw,
            "rtf_le_1_achieved": any(x["rtf"] <= 1.0 for x in items),
        },
        "items": items,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PHASE 2C {args.mode.upper()} COMPLETE ({len(items)}/{len(jobs)}, thermal_abort={thermal_abort}) ===", flush=True)
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Saved -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
