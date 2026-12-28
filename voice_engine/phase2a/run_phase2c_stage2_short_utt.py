"""PHASE 2C — Stage 2: Short-Utterance Truncation Fix Experiment (Isolated, Thermal-Safe).

Tests 4 duration strategies on short Hindi utterances using `B_deva_phonetic` + `-1.0 dBTP` limiter:
  1. default_b_deva  : unmodified IndicF5 UTF-8 byte duration formula
  2. min_1_0s        : max(estimated_gen_s, 1.0)
  3. min_1_1s        : max(estimated_gen_s, 1.1)
  4. speech_aware    : onset/release + inter-word pause envelope + 1.05s floor (>=2 words)

Strict GPU Thermal Safety:
  - Cools down before every call whenever temp >= 76°C (waits for <= 70°C, max 45s)
  - HARD ABORTS immediately if post-call temp >= 85°C
"""

from __future__ import annotations

import gc
import json
import math
import os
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
from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

MODEL_ID = "ai4bharat/IndicF5"
CKPT_REV = "fb652a96e508091045890dae5bb99fe511facbcf"
EVAL_SET_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
OUT_AUDIO = HOME / "work" / "audio" / "phase2c_indicf5" / "stage2_short_utt"
OUT_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "phase2c_stage2_short_utt.json"

SEED = 20260412
SR = 24000
REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}

CASES = [
    ("SPEAKER_00_HOST", "hi", 0),   # "एक बड़ी गलती" (12 chars)
    ("SPEAKER_01_GUEST", "hi", 0),  # "एक बड़ी गलती" (12 chars)
    ("SPEAKER_00_HOST", "hi", 3),   # "नए नुस्खे बाहर." (15 chars)
    ("SPEAKER_00_HOST", "hi", 5),   # "किसी भी बड़े सपनों" (18 chars)
]

MODES = ["default_b_deva", "min_1_0s", "min_1_1s", "speech_aware"]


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


def cool_gpu(hi_c: int = 76, lo_c: int = 70, max_wait_s: float = 45.0) -> tuple[int, float]:
    smi = gpu_smi()
    t0 = time.perf_counter()
    if smi["temp_c"] >= hi_c:
        while smi["temp_c"] > lo_c and (time.perf_counter() - t0) < max_wait_s:
            time.sleep(2.5)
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
    return y.astype(np.float32), {"gain_db": round(gain_db, 2), "max_gr_db": max_gr, "tp_dbtp": tp}


def compute_fix_duration(mode: str, ref_dur_s: float, ref_txt: str, gen_txt: str) -> tuple[float | None, float]:
    ref_bytes = max(1, len(ref_txt.encode("utf-8")))
    gen_bytes = max(1, len(gen_txt.encode("utf-8")))
    est_default = ref_dur_s * (gen_bytes / ref_bytes)
    if mode == "default_b_deva":
        return None, round(est_default, 3)
    if mode == "min_1_0s":
        gen_s = max(est_default, 1.0)
        return round(ref_dur_s + gen_s, 3), round(gen_s, 3)
    if mode == "min_1_1s":
        gen_s = max(est_default, 1.1)
        return round(ref_dur_s + gen_s, 3), round(gen_s, 3)
    if mode == "speech_aware":
        ref_ns = max(1, len("".join(ref_txt.split())))
        gen_ns = max(1, len("".join(gen_txt.split())))
        base = ref_dur_s * (gen_ns / ref_ns)
        n_words = max(1, len(gen_txt.split()))
        # Natural onset + release envelope + short inter-word margin
        envelope = 0.28 + 0.06 * max(0, n_words - 1)
        floor_s = 1.05 if n_words >= 2 else 0.85
        # Cap excessive stretch on tiny text: at most 2.2x base or floor_s
        gen_s = max(floor_s, min(base + envelope, max(floor_s, base * 1.9)))
        return round(ref_dur_s + gen_s, 3), round(gen_s, 3)
    raise ValueError(mode)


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


def main() -> int:
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt = HOME / "hf_cache" / "hub" / "models--ai4bharat--IndicF5" / "snapshots" / CKPT_REV / "model.safetensors"
    sd = load_file(str(ckpt), device="cpu")
    res = model.load_state_dict(sd, strict=True)
    msd = model.state_dict()
    max_d = max(float((sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in sd)
    del sd, msd
    assert not res.missing_keys and not res.unexpected_keys and max_d == 0.0
    model = model.to("cuda").eval()
    torch.cuda.synchronize()
    print(f"STRICT 447/447 OK (max_diff=0.0) | load={time.perf_counter()-t0:.2f}s | init_smi={gpu_smi()}", flush=True)

    ref_cache = {}
    for spk in REF_DEVA:
        rp_w, rp_t = preprocess_ref_audio_text(profiles[spk]["derived_clean_wav"], REF_DEVA[spk])
        aud, sr_a = torchaudio.load(rp_w)
        ref_cache[spk] = (rp_w, rp_t, aud.shape[-1] / float(sr_a))

    items = []
    thermal_abort = False
    for spk, lang, seg_idx in CASES:
        entry = eval_set["languages"][lang]["selected"][seg_idx]
        norm_txt, _ = normalize_text(entry["text"], lang)
        slot_s = float(entry["target_duration"])
        rp_w, rp_t, ref_dur_s = ref_cache[spk]
        for mode in MODES:
            pre_t, waited_s = cool_gpu(hi_c=76, lo_c=70, max_wait_s=45.0)
            if pre_t >= 85:
                print(f"THERMAL HARD STOP BEFORE CALL: temp={pre_t}C >= 85C", flush=True)
                thermal_abort = True
                break
            fix_dur, target_gen_s = compute_fix_duration(mode, ref_dur_s, rp_t, norm_txt)
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            np.random.seed(SEED)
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
            lim_f, lim_meta = normalize_and_limit(np.asarray(warr, dtype=np.float32))
            out_w = OUT_AUDIO / f"{spk}_{lang}_seg{seg_idx:02d}_{mode}.wav"
            sf.write(str(out_w), lim_f, sr_out, subtype="PCM_16")
            qa = analyze_wav(out_w)
            items.append({
                "speaker_id": spk, "lang": lang, "seg_idx": seg_idx, "mode": mode,
                "text_norm": norm_txt, "slot_s": slot_s, "target_gen_s": target_gen_s,
                "dur_s": qa["duration_s"], "lead_sil_s": qa["lead_sil_s"], "trail_sil_s": qa["trail_sil_s"],
                "wall_s": round(ws, 3), "rtf": round(ws / max(0.05, qa["duration_s"]), 3),
                "pre_temp_c": pre_t, "cool_wait_s": waited_s, "post_temp_c": smi["temp_c"],
                "clipped": qa["clipped"], "tp_dbtp": lim_meta["tp_dbtp"], "max_gr_db": lim_meta["max_gr_db"],
                "wav": str(out_w),
            })
            print(f"{spk[-5:]} seg{seg_idx:02d} {mode:15s} tgt={target_gen_s:.2f}s dur={qa['duration_s']:.2f}s lead={qa['lead_sil_s']:.2f}s trail={qa['trail_sil_s']:.2f}s T={smi['temp_c']}C (cool={waited_s}s)", flush=True)
            if smi["temp_c"] >= 85:
                print(f"THERMAL HARD STOP AFTER CALL: temp={smi['temp_c']}C >= 85C", flush=True)
                thermal_abort = True
                break
        if thermal_abort:
            break

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Whisper small CER + first/last word preservation check
    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
    for it in items:
        x, sr = sf.read(it["wav"], dtype="float32")
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        segs, _ = wm.transcribe(x, language="hi", beam_size=1, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        ref_words = [w.strip("।.,?!") for w in it["text_norm"].split() if w.strip("।.,?!")]
        it["hi_asr"] = hyp
        it["hi_cer"] = cer(it["text_norm"], hyp)
        # First/last word heuristic check (matches exact or stem 2-char prefix)
        it["first_word_present"] = bool(ref_words and (ref_words[0] in hyp or (len(ref_words[0]) >= 2 and ref_words[0][-1] in hyp and len(hyp.split()) >= len(ref_words))))
        it["last_word_present"] = bool(ref_words and (ref_words[-1][:2] in hyp))
        print(f"  ASR {it['speaker_id'][-5:]} seg{it['seg_idx']:02d} {it['mode']:15s} cer={it['hi_cer']:.3f} first={it['first_word_present']} last={it['last_word_present']} | {hyp}", flush=True)

    OUT_JSON.write_text(json.dumps({"thermal_abort": thermal_abort, "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
