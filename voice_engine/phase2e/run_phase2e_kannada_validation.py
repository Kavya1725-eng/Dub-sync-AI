"""PHASE 2E — Kannada Translation-Density Optimization & Full 48-Clip Regression.

Preserves validated Phase 2C IndicF5 configuration:
  - strict=True 447/447 tensors, max_abs_diff = 0.0
  - B_deva_phonetic reference conditioning (zero English leak)
  - min_1_1s short-utterance floor
  - -1.0 dBTP soft-knee true-peak limiter
  - Single-pass FFmpeg atempo [0.88, 1.18] preserving native 24 kHz

Strict Thermal Safety:
  - 15 s soak rest when temp >= 70°C, cools toward <= 58°C (max 60 s wait)
  - HARD STOP immediately if post-call temp >= 85°C (auto-saves checkpoint)

Does NOT modify main Flask app, PostgreSQL, Parler-TTS, original WAVs,
`temp/IndicF5_repo/`, or Phase 2A-2D results. Punjabi NEVER used or added.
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
P2C_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "phase2c_full_validation_results.json"
OUT_AUDIO = HOME / "work" / "audio" / "phase2e_kannada"
RES_DIR = ROOT / "voice_engine" / "phase2e" / "results"
OUT_JSON = RES_DIR / "phase2e_kannada_validation_results.json"
PARTIAL_JSON = RES_DIR / "phase2e_partial.json"

SEED = 20260412
SR = 24000
MIN_GEN_DURATION_S = 1.1
PAUSE_BORROW_MAX_S = 0.50  # Realistic max borrowed pause margin from adjacent segment gap

REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}
SPEAKERS = ["SPEAKER_00_HOST", "SPEAKER_01_GUEST"]

# Stage 3 — Meaning-preserving concise spoken Kannada revisions for ALL 11 unique overflow sentences
# (covering ALL 18 overflow clip instances; names, numbers, acronyms NYU/AQI preserved intact!)
REVISED_KN: dict[int, tuple[str, str]] = {
    4:  ("ನಿಮಗೆ ಗೊತ್ತಲ್ಲ, ನಿಮಗಿಂತ ಸ್ವಲ್ಪ ದೊಡ್ಡವರಿರ್ತಾರೆ.", "Dropped verbose ತಿಳಿದಿರುವಂತೆ/ವ್ಯಕ್ತಿಯೊಬ್ಬರು; preserved exact meaning"),
    8:  ("ನಿಮ್ಮ ಕೆಲಸದ ಮೇಲೆ ಒತ್ತಡ. ಅದು ಚೆನ್ನಾಗಿರುತ್ತೆ.", "Concise spoken Kannada; preserved performance pressure + 'beautiful'"),
    10: ("ಮುಂದಿನ ವರ್ಷಕ್ಕೆ ಹತ್ತು ವರ್ಷದ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.", "Dropped redundant ನಾನು/ವರ್ಷಗಳ ಕಾಲ; preserved 10-year alumni"),
    14: ("ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.", "Natural spoken ಬೇರೆ ಇತ್ತು/ಮುಗಿಸಿದೆ vs formal NLLB"),
    15: ("ಟ್ರಂಪ್ ಅಧ್ಯಕ್ಷರಾಗ್ತಿದ್ರು, ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೀತಿತ್ತು.", "Natural spoken verbs; preserved Trump + campaign"),
    16: ("ನೀವು ಅದನ್ನ ನೋಡೋದು ಬೇಡ ಅಂದುಕೊಂಡೆ, ಈಗ ಹೇಳಿದ್ರಿ — ಎನ್ ವೈ ಯು ನಲ್ಲಿ ಪಾಲ್ ಸೈನ್ಸ್ ಓದಿದ್ರಿ.", "Removed repeated ಅಧ್ಯಯನ ಮಾಡಿದ್ದೀರಿ; preserved NYU & Paul Science"),
    17: ("ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದಾಗ ಜಗತ್ತು ಬೇರೆ ಇತ್ತು. ಮುಂದಿನ ವರ್ಷಕ್ಕೆ ಹತ್ತು ವರ್ಷದ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.", "Concise natural spoken clauses; preserved both 10-year facts"),
    18: ("ಭಾರತಕ್ಕೆ ವಾಪಸ್ ಬರೋಕೆ ಯಾಕೆ ನಿರ್ಧರಿಸಿದ್ರಿ? ಒಳ್ಳೆ ಎ ಕ್ಯೂ ಐ ಇರೋ ಬೇರೆ ಜಗತ್ತಲ್ಲಿ ಇರಬಹುದಿತ್ತು.", "Natural spoken question; preserved India, Why?, AQI, different world"),
    20: ("ತರಗತಿಯಲ್ಲಿ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಆತ್ಮವಿಶ್ವಾಸ ಇಲ್ಲ.", "Removed 4x redundant ನಾನು; preserved class, shy, not confident"),
    22: ("ತರಗತಿಯಲ್ಲಿ ಅವಳನ್ನ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಸಂಕೋಚ. ಹೇಗೆ ಕೇಳಲಿ?", "Replaced 35-char ಅನಾನುಕೂಲತೆಯನ್ನು ಅನುಭವಿಸುತ್ತಿದ್ದೇನೆ with ಸಂಕೋಚ; preserved question"),
    23: ("ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದಾಗ ಜಗತ್ತು ಬೇರೆ ಇತ್ತು. ಇನ್ನು ಹತ್ತು ವರ್ಷ ಹಳೆ ವಿದ್ಯಾರ್ಥಿ.", "Natural spoken phrasing; preserved both 10-year clauses"),
}

# Pilot first (Stage 5) -> remaining 15 overflow instances -> 30 unchanged regression clips
PILOT_KEYS = [("SPEAKER_01_GUEST", 4), ("SPEAKER_01_GUEST", 14), ("SPEAKER_01_GUEST", 22)]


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


def cool_gpu() -> tuple[int, float]:
    t0 = time.perf_counter()
    smi = gpu_smi()
    if smi["temp_c"] >= 70:
        time.sleep(15.0)
        smi = gpu_smi()
    elif smi["temp_c"] >= 62:
        time.sleep(6.0)
        smi = gpu_smi()
    if smi["temp_c"] >= 62:
        while smi["temp_c"] > 58 and (time.perf_counter() - t0) < 60.0:
            time.sleep(3.0)
            smi = gpu_smi()
    return smi["temp_c"], round(time.perf_counter() - t0, 1)


def true_peak_dbtp(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    up = sig.resample_poly(x.astype(np.float64), up=4, down=1)
    return round(20.0 * math.log10(max(float(np.max(np.abs(up))), 1e-9)), 2)


def normalize_and_limit(raw_f: np.ndarray, target_dbfs: float = -20.0, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, dict]:
    rms = float(np.sqrt(np.mean(np.square(raw_f)))) + 1e-9
    gain_db = target_dbfs - 20.0 * math.log10(rms)
    g = raw_f * (10.0 ** (gain_db / 20.0))
    pre_clip = int(np.sum(np.abs(g) >= 0.999))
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
    return y.astype(np.float32), {"pre_limit_clipped": pre_clip, "max_gr_db": max_gr, "final_tp_dbtp": tp}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)

    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))
    p2c = json.loads(P2C_JSON.read_text(encoding="utf-8"))
    p2c_kn = {(x["speaker_id"], x["seg_idx"]): x for x in p2c["items"] if x["lang"] == "kn"}
    overflow_keys = {(x["speaker_id"], x["seg_idx"]) for x in p2c_kn.values() if x["fit"]["overflow_s"] > 0.05}
    ff_exe = find_ffmpeg_executable()

    # Build ordered job queue: 3 pilot -> remaining 15 overflows -> 30 unchanged regression = 48
    rem_ovf = sorted(k for k in overflow_keys if k not in PILOT_KEYS)
    unchanged = sorted(k for k in p2c_kn.keys() if k not in overflow_keys)
    jobs = [(k[0], k[1], "pilot_revised") for k in PILOT_KEYS] + \
           [(k[0], k[1], "overflow_revised") for k in rem_ovf] + \
           [(k[0], k[1], "regression_unchanged") for k in unchanged]
    assert len(jobs) == 48, f"Expected 48 jobs, got {len(jobs)}"

    done_map = {}
    items = []
    if args.resume and PARTIAL_JSON.exists():
        saved = json.loads(PARTIAL_JSON.read_text(encoding="utf-8"))
        items = saved.get("items", [])
        done_map = {(x["speaker_id"], x["seg_idx"]): True for x in items}
        print(f"Resuming Phase 2E: {len(items)}/48 already complete.", flush=True)

    # Load model + strict=True 447/447
    t0 = time.perf_counter()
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
    cold_load_s = round(time.perf_counter() - t0, 3)
    print(f"STRICT 447/447 OK (max_abs_diff=0.0) | load={cold_load_s}s | total_jobs=48", flush=True)

    ref_cache = {}
    for spk in SPEAKERS:
        rp_w, rp_t = preprocess_ref_audio_text(profiles[spk]["derived_clean_wav"], REF_DEVA[spk])
        aud, sr_a = torchaudio.load(rp_w)
        ref_cache[spk] = (rp_w, rp_t, aud.shape[-1] / float(sr_a))

    thermal_abort = False
    for spk, si, group in jobs:
        if (spk, si) in done_map:
            continue
        entry = eval_set["languages"]["kn"]["selected"][si]
        orig_txt = entry["text"]
        orig_norm, _ = normalize_text(orig_txt, "kn")
        old_it = p2c_kn[(spk, si)]
        bucket = entry["bucket"]
        slot_s = float(entry["target_duration"])

        if si in REVISED_KN and group != "regression_unchanged":
            rev_txt, rev_note = REVISED_KN[si]
            use_revised = True
        else:
            rev_txt, rev_note = orig_norm, "unchanged_regression_control"
            use_revised = False

        rp_w, rp_t, ref_dur_s = ref_cache[spk]
        ref_bytes = max(1, len(rp_t.encode("utf-8")))
        gen_bytes = max(1, len(rev_txt.encode("utf-8")))
        est_gen_s = ref_dur_s * (gen_bytes / ref_bytes)
        floor_applied = est_gen_s < MIN_GEN_DURATION_S
        fix_dur = round(ref_dur_s + MIN_GEN_DURATION_S, 3) if floor_applied else None

        pre_t, cool_s = cool_gpu()
        if pre_t >= 85:
            thermal_abort = True
            print(f"THERMAL HARD STOP BEFORE CALL: {pre_t}C >= 85C", flush=True)
            break

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        np.random.seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        ti = time.perf_counter()
        warr, sr_out, _ = infer_process(
            rp_w, rp_t, rev_txt, model.ema_model, model.vocoder,
            mel_spec_type="vocos", nfe_step=32, cfg_strength=2.0, speed=1.0,
            fix_duration=fix_dur, device="cuda",
        )
        torch.cuda.synchronize()
        ws = time.perf_counter() - ti
        smi = gpu_smi()

        lim_f, lim_meta = normalize_and_limit(np.asarray(warr, dtype=np.float32))
        p_lim = OUT_AUDIO / "limited" / spk / f"seg{si:02d}_{bucket}.wav"
        p_trim = OUT_AUDIO / "trimmed" / spk / f"seg{si:02d}_{bucket}.wav"
        p_fit_strict = OUT_AUDIO / "atempo_strict" / spk / f"seg{si:02d}_{bucket}.wav"
        p_fit_borrow = OUT_AUDIO / "atempo_pause_borrow" / spk / f"seg{si:02d}_{bucket}.wav"
        for p in (p_lim, p_trim, p_fit_strict, p_fit_borrow):
            p.parent.mkdir(parents=True, exist_ok=True)

        sf.write(str(p_lim), lim_f, sr_out, subtype="PCM_16")
        tx, trim_rep = trim_edge_silence(lim_f, sr_out)
        sf.write(str(p_trim), tx, sr_out, subtype="PCM_16")

        fit_strict = fit_duration_single_pass(str(p_trim), str(p_fit_strict), slot_s, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)
        # Stage 4: Also evaluate pause-borrowing slot redistribution (+ up to 0.50s from adjacent gap)
        fit_borrow = fit_duration_single_pass(str(p_trim), str(p_fit_borrow), slot_s + PAUSE_BORROW_MAX_S, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)

        qa = analyze_wav(p_lim)
        dur_s = qa["duration_s"]
        rtf = round(ws / max(0.05, dur_s), 3)
        pk_alloc = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        pk_res = round(torch.cuda.max_memory_reserved() / 1024**2, 1)

        items.append({
            "speaker_id": spk,
            "seg_idx": si,
            "bucket": bucket,
            "group": group,
            "used_revised_text": use_revised,
            "revision_note": rev_note,
            "english_source": entry.get("english", ""),
            "kn_original_norm": orig_norm,
            "kn_revised": rev_txt,
            "orig_chars": len(orig_norm),
            "rev_chars": len(rev_txt),
            "char_reduction_pct": round(100.0 * (1.0 - len(rev_txt) / max(1, len(orig_norm))), 1),
            "slot_s": slot_s,
            "p2c_dur_s": old_it["dur_s"],
            "p2c_trim_s": old_it["trim"]["trimmed_duration_s"],
            "p2c_overflow_s": old_it["fit"]["overflow_s"],
            "p2e_dur_s": dur_s,
            "p2e_trim_s": trim_rep.trimmed_duration_s,
            "p2e_strict_fit": fit_strict.to_dict(),
            "p2e_pause_borrow_fit": fit_borrow.to_dict(),
            "req_cps_orig": round(len(orig_norm) / max(0.2, slot_s), 1),
            "req_cps_rev": round(len(rev_txt) / max(0.2, slot_s), 1),
            "actual_gen_cps": round(len(rev_txt) / max(0.2, trim_rep.trimmed_duration_s), 1),
            "wall_s": round(ws, 3),
            "rtf": rtf,
            "peak_vram_alloc_mb": pk_alloc,
            "peak_vram_res_mb": pk_res,
            "gpu_smi": smi,
            "cool_wait_s": cool_s,
            "limiter": lim_meta,
            "metrics": qa,
            "wav_limited": str(p_lim),
            "wav_fit_strict": str(p_fit_strict),
            "wav_fit_pause_borrow": str(p_fit_borrow),
        })
        print(
            f"[{len(items):02d}/48] {group[:5]} {spk[-5:]} s{si:02d} ({bucket:6s}) "
            f"ch:{len(orig_norm)}->{len(rev_txt)} dur:{old_it['dur_s']:.2f}->{dur_s:.2f}s "
            f"ovf:{old_it['fit']['overflow_s']:.2f}->{fit_strict.overflow_s:.2f}s(brw={fit_borrow.overflow_s:.2f}s) "
            f"tp={lim_meta['final_tp_dbtp']}dBTP T={smi['temp_c']}C",
            flush=True,
        )
        if len(items) % 4 == 0 or smi["temp_c"] >= 85:
            PARTIAL_JSON.write_text(json.dumps({"thermal_abort": smi["temp_c"] >= 85, "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
        if smi["temp_c"] >= 85:
            thermal_abort = True
            print(f"THERMAL HARD STOP AFTER CALL [{len(items)}/48]: {smi['temp_c']}C >= 85C", flush=True)
            break

    PARTIAL_JSON.write_text(json.dumps({"thermal_abort": thermal_abort, "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Speaker identity proxy (Resemblyzer)
    print("Running Resemblyzer identity scoring (48 KN clips)...", flush=True)
    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder("cpu")
    ref_embs = {sp: enc.embed_utterance(preprocess_wav(profiles[sp]["derived_clean_wav"])) for sp in SPEAKERS}
    for it in items:
        e = enc.embed_utterance(preprocess_wav(it["wav_limited"]))
        own = it["speaker_id"]
        oth = [s for s in SPEAKERS if s != own][0]
        so = float(np.dot(e, ref_embs[own]))
        st = float(np.dot(e, ref_embs[oth]))
        it["sim_to_own_ref"] = round(so, 4)
        it["sim_to_other_ref"] = round(st, 4)
        it["margin"] = round(so - st, 4)
        it["own_beats_other"] = so > st

    ovf_sub = [x for x in items if x["used_revised_text"]]
    reg_sub = [x for x in items if not x["used_revised_text"]]

    def agg(sub):
        if not sub:
            return {}
        return {
            "n": len(sub),
            "clipped_post_limit": sum(1 for x in sub if x["metrics"]["clipped"]),
            "tp_max_dbtp": max(x["limiter"]["final_tp_dbtp"] for x in sub),
            "p2c_overflow_gt_0.05s_count": sum(1 for x in sub if x["p2c_overflow_s"] > 0.05),
            "p2e_strict_overflow_gt_0.05s_count": sum(1 for x in sub if x["p2e_strict_fit"]["overflow_s"] > 0.05),
            "p2e_borrow_overflow_gt_0.05s_count": sum(1 for x in sub if x["p2e_pause_borrow_fit"]["overflow_s"] > 0.05),
            "p2c_mean_overflow_s": round(statistics.mean(x["p2c_overflow_s"] for x in sub), 3),
            "p2e_strict_mean_overflow_s": round(statistics.mean(x["p2e_strict_fit"]["overflow_s"] for x in sub), 3),
            "p2e_borrow_mean_overflow_s": round(statistics.mean(x["p2e_pause_borrow_fit"]["overflow_s"] for x in sub), 3),
            "p2c_severe_gt_2x_slot": sum(1 for x in sub if x["p2c_trim_s"] > 2.0 * x["slot_s"]),
            "p2e_severe_gt_2x_slot": sum(1 for x in sub if x["p2e_trim_s"] > 2.0 * x["slot_s"]),
            "sim_own_mean": round(statistics.mean(x["sim_to_own_ref"] for x in sub), 4),
            "margin_mean": round(statistics.mean(x["margin"] for x in sub), 4),
            "own_beats_other_pct": round(100.0 * sum(1 for x in sub if x["own_beats_other"]) / len(sub), 1),
            "rtf_med": round(statistics.median(x["rtf"] for x in sub), 3),
            "rtf_mean": round(statistics.mean(x["rtf"] for x in sub), 3),
            "wall_mean_s": round(statistics.mean(x["wall_s"] for x in sub), 3),
            "peak_vram_alloc_max_mb": max(x["peak_vram_alloc_mb"] for x in sub),
            "peak_vram_res_max_mb": max(x["peak_vram_res_mb"] for x in sub),
            "gpu_temp_max_c": max(x["gpu_smi"]["temp_c"] for x in sub),
        }

    payload = {
        "phase": "2E",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cold_load_s": cold_load_s,
        "thermal_abort": thermal_abort,
        "completed_clips": len(items),
        "target_clips": 48,
        "kannada_asr_cer": "BLOCKED (no verified native Kannada ASR cached locally; faster-whisper small outputs Devanagari for Kannada)",
        "hindi_regression_reference": "Phase 2C 48/48 HI retained untouched (0% leak, 0% clip, CER med 0.2225 / beam=5 validated)",
        "revised_translations_map": {str(k): {"text": v[0], "note": v[1]} for k, v in REVISED_KN.items()},
        "summary": {
            "all_48_kn": agg(items),
            "revised_18_overflow_cases": agg(ovf_sub),
            "unchanged_30_regression_cases": agg(reg_sub),
            "pilot_3_cases": agg([x for x in items if (x["speaker_id"], x["seg_idx"]) in PILOT_KEYS]),
        },
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2E KANNADA VALIDATION & REGRESSION SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
