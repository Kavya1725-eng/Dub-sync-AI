"""PHASE 2A — Full 48-Sentence `ai4bharat/IndicF5` Benchmark (Isolated Voice Venv ONLY).

Preserves verified `strict=True` checkpoint loading (447/447 tensors, 0 missing, 0 unexpected,
max_abs_diff = 0.0, all 16 GRN + Vocos LayerScale tensors verified bit-identical).

Measures:
  - Cold-start load time, first-call (un-warmed) latency vs warm-inference latency (mean/med/p95)
  - Per-sentence RTF, GPU utilization %, peak allocated/reserved VRAM, CPU RAM, GPU temp/power
  - VRAM leak stability check across all 48 sequential inferences
  - Native 24 kHz audio quality (peak, RMS, clipping, silence, DR, rolloff95, e>4k, e>8k, F0, voiced)
  - Speaker consistency (Resemblyzer cosine distance vs reference & within/across languages)
  - Pre-fit silence trimming + single-pass FFmpeg atempo alignment & DR preservation
  - Hindi intelligibility (cached Whisper small CER before/after atempo; KN CER intentionally omitted)
  - Quick warm `nfe_step=32 vs 16` RTF probe (separate 2-clip section; does NOT alter main 48-clip run)

Cross-lingual reference disclosure:
  Uses verified `PAN_F_HAPPY_00001.wav` (Punjabi `pa`, Whisper prob=0.973) with official pure Gurmukhi
  transcript from `README.md:38`. Explicitly recorded as CROSS-LINGUAL conditioning for HI and KN.

Does NOT modify main DubSync AI app, Parler-TTS, PostgreSQL, checkpoint file, or `temp/IndicF5_repo`.
"""

from __future__ import annotations

import gc
import json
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
os.environ["HF_HOME"] = str(HOME / "hf_cache")
os.environ["HF_TOKEN_PATH"] = str(Path.home() / ".cache" / "huggingface" / "token")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Fail-fast guard ONLY for unused training-only module `f5_tts.model.trainer`.
# Zero inference classes (`CFM`, `DiT`, `MelSpec`, `Vocos`, `utils_infer`) are mocked.
_trainer_guard = types.ModuleType("f5_tts.model.trainer")


class _DisabledTrainer:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("f5_tts.model.trainer.Trainer is disabled in inference-only Phase 2A mode.")


_trainer_guard.Trainer = _DisabledTrainer
sys.modules.setdefault("f5_tts.model.trainer", _trainer_guard)

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.duration_fit import find_ffmpeg_executable, fit_duration_single_pass  # noqa: E402
from voice_engine.preprocessing.silence_trimmer import trim_edge_silence  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

MODEL_ID = "ai4bharat/IndicF5"
REF_WAV = ROOT / "temp" / "IndicF5_repo" / "prompts" / "PAN_F_HAPPY_00001.wav"
REF_TEXT = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"
REF_LANG = "pa (Punjabi, Gurmukhi — Whisper small detected pa prob=0.973; README.md:38 verified)"

OUT_RAW = HOME / "work" / "audio" / "indicf5_full"
OUT_PRE = HOME / "work" / "audio" / "indicf5_full_preproc"
RES_DIR = ROOT / "voice_engine" / "phase2a" / "results"
OUT_JSON = RES_DIR / "indicf5_full_results.json"


def gpu_smi() -> dict:
    try:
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
    except Exception as e:
        return {"error": str(e)[:80]}


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 ** 2), 1)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def char_error_rate(ref: str, hyp: str) -> float:
    r = "".join(ref.split())
    h = "".join(hyp.split())
    if not r:
        return 0.0
    m, n = len(r), len(h)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[n] / m, 4)


def main() -> int:
    t_all = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    OUT_PRE.mkdir(parents=True, exist_ok=True)

    disk_before = round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2)
    idle_smi = gpu_smi()
    print(f"PRE-FLIGHT | C: free={disk_before} GiB | idle_gpu={idle_smi} | rss={rss_mb()} MiB", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available; aborting GPU benchmark.")

    # 1. Load model + verified strict=True safetensors reload (fixes legacy BERT gamma/beta rename bug)
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt_candidates = sorted(
        (Path(os.environ["HF_HOME"]) / "hub" / "models--ai4bharat--IndicF5" / "snapshots").rglob("model.safetensors")
    )
    if not ckpt_candidates:
        raise FileNotFoundError("Cached IndicF5 model.safetensors not found.")
    ckpt_path = ckpt_candidates[-1]
    raw_sd = load_file(str(ckpt_path), device="cpu")
    load_res = model.load_state_dict(raw_sd, strict=True)
    msd = model.state_dict()
    max_abs_diff = max(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in raw_sd)
    affected_16 = {
        k: round(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()), 9)
        for k in sorted(raw_sd)
        if ".grn." in k or (".backbone.convnext." in k and k.endswith(".gamma"))
    }
    del raw_sd, msd
    if load_res.missing_keys or load_res.unexpected_keys or max_abs_diff > 0.0 or len(affected_16) != 16:
        raise RuntimeError(
            f"strict=True verification failed: missing={load_res.missing_keys}, "
            f"unexpected={load_res.unexpected_keys}, max_diff={max_abs_diff}, affected={len(affected_16)}"
        )

    model = model.to("cuda")
    model.eval()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t_load0, 3)

    def _dev(mod) -> str:
        inner = getattr(mod, "_orig_mod", mod)
        return str(next(inner.parameters()).device)

    devices = {"wrapper": _dev(model), "ema_model": _dev(model.ema_model), "vocoder": _dev(model.vocoder)}
    post_load_alloc = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    post_load_res = round(torch.cuda.memory_reserved() / (1024 ** 2), 1)
    print(f"STRICT RELOAD OK: 447/447 tensors, max_abs_diff=0.0, 16/16 verified | load={cold_load_s}s | dev={devices} | vram={post_load_alloc}/{post_load_res} MiB", flush=True)

    # 2. Run ALL 48 Phase 0 sentences (24 HI + 24 KN) using NORMALIZED text & consistent cross-lingual ref
    eval_set = json.loads((ROOT / "voice_engine" / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
    ff_exe = find_ffmpeg_executable()
    items = []
    global_idx = 0

    for lang in ("hi", "kn"):
        for idx, entry in enumerate(eval_set["languages"][lang]["selected"]):
            raw_txt = entry["text"]
            norm_txt, norm_rules = normalize_text(raw_txt, lang)
            bucket = entry["bucket"]
            slot_s = float(entry["target_duration"])
            out_wav = OUT_RAW / lang / f"seg{idx:02d}_{bucket}.wav"
            out_wav.parent.mkdir(parents=True, exist_ok=True)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            audio = model(norm_txt, ref_audio_path=str(REF_WAV), ref_text=REF_TEXT)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            smi_after = gpu_smi()

            arr = np.asarray(audio)
            arr_f = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
            sf.write(str(out_wav), arr_f, 24000, subtype="PCM_16")

            # Verify WAV decodability
            with wave.open(str(out_wav), "rb") as wf:
                wav_ok = (wf.getframerate() == 24000 and wf.getnchannels() == 1 and wf.getnframes() > 0)

            qa_raw = analyze_wav(out_wav)
            dur_raw = qa_raw["duration_s"]

            # Apply isolated silence_trimmer + single-pass FFmpeg atempo (24 kHz native preserved!)
            tx, trim_rep = trim_edge_silence(arr_f, 24000)
            trim_wav = OUT_PRE / "trimmed" / lang / f"seg{idx:02d}_{bucket}.wav"
            trim_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(trim_wav), tx, 24000, subtype="PCM_16")

            fit_wav = OUT_PRE / "atempo" / lang / f"seg{idx:02d}_{bucket}.wav"
            fit_rep = fit_duration_single_pass(str(trim_wav), str(fit_wav), slot_s, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe)
            qa_fit = analyze_wav(fit_wav, compute_f0=False)

            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
            cur_alloc = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            rtf = round(wall_s / max(0.05, dur_raw), 4)

            items.append({
                "global_idx": global_idx,
                "is_cold_first_call": global_idx == 0,
                "lang": lang,
                "seg_idx": idx,
                "bucket": bucket,
                "slot_s": slot_s,
                "text_raw": raw_txt,
                "text_norm": norm_txt,
                "norm_rules": norm_rules,
                "wav_raw": str(out_wav),
                "wav_trimmed": str(trim_wav),
                "wav_fitted": str(fit_wav),
                "wav_decodable": wav_ok,
                "wall_s": round(wall_s, 3),
                "rtf": rtf,
                "peak_vram_alloc_mb": peak_alloc,
                "peak_vram_reserved_mb": peak_res,
                "post_call_vram_alloc_mb": cur_alloc,
                "rss_mb": rss_mb(),
                "gpu_smi": smi_after,
                "metrics_raw": qa_raw,
                "trim": trim_rep.to_dict(),
                "fit": fit_rep.to_dict(),
                "metrics_fitted": qa_fit,
            })
            print(
                f"[{global_idx+1:02d}/48] {lang}/{bucket:6s} dur={dur_raw:.2f}s(trim={trim_rep.trimmed_duration_s:.2f}s) "
                f"wall={wall_s:.2f}s RTF={rtf:.2f}x vram={peak_alloc}/{peak_res}MiB gpu={smi_after.get('gpu_util_pct')}% "
                f"temp={smi_after.get('temp_c')}C ovf={fit_rep.overflow_s:.2f}s",
                flush=True,
            )
            global_idx += 1

    # 3. Separate quick warm `nfe_step=32 vs 16` probe (2 clips: 1 HI med + 1 KN med)
    nfe_probe = []
    try:
        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
        ref_proc_audio, ref_proc_text = preprocess_ref_audio_text(str(REF_WAV), REF_TEXT)
        for lang, seg_idx in (("hi", 8), ("kn", 8)):
            entry = eval_set["languages"][lang]["selected"][seg_idx]
            nt, _ = normalize_text(entry["text"], lang)
            for steps in (32, 16):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wav_arr, sr_out, _ = infer_process(
                    ref_proc_audio, ref_proc_text, nt,
                    model.ema_model, model.vocoder,
                    mel_spec_type="vocos", nfe_step=steps, speed=1.0, device="cuda",
                )
                torch.cuda.synchronize()
                ws = time.perf_counter() - t0
                dur_p = len(wav_arr) / float(sr_out)
                nfe_probe.append({
                    "lang": lang, "seg_idx": seg_idx, "nfe_step": steps,
                    "wall_s": round(ws, 3), "dur_s": round(dur_p, 3),
                    "rtf": round(ws / max(0.05, dur_p), 3),
                    "gpu_smi": gpu_smi(),
                })
                print(f"[NFE probe] {lang} seg{seg_idx} steps={steps} wall={ws:.2f}s dur={dur_p:.2f}s RTF={ws/max(0.05,dur_p):.2f}x", flush=True)
    except Exception as e:
        nfe_probe.append({"error": str(e)[:200]})

    # Free GPU before running CPU Resemblyzer + Whisper small scoring!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Speaker consistency audit (Resemblyzer cosine distance vs reference & within/across languages)
    print("Running Resemblyzer speaker consistency audit...", flush=True)
    speaker_stats = {}
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        enc = VoiceEncoder("cpu")
        ref_emb = enc.embed_utterance(preprocess_wav(str(REF_WAV)))
        embs_by_lang = defaultdict(list)
        for it in items:
            e = enc.embed_utterance(preprocess_wav(it["wav_trimmed"]))
            embs_by_lang[it["lang"]].append(e)
            it["ref_cosine_dist"] = round(1.0 - float(np.dot(ref_emb, e)), 4)

        def mean_pairwise_dist(vec_list):
            ds = [1.0 - float(np.dot(vec_list[i], vec_list[j])) for i in range(len(vec_list)) for j in range(i + 1, len(vec_list))]
            return {"mean": round(statistics.mean(ds), 4), "max": round(max(ds), 4), "min": round(min(ds), 4)} if ds else {}

        for lang in ("hi", "kn"):
            ref_ds = [it["ref_cosine_dist"] for it in items if it["lang"] == lang]
            speaker_stats[lang] = {
                "dist_to_ref_pa_mean": round(statistics.mean(ref_ds), 4),
                "dist_to_ref_pa_std": round(statistics.stdev(ref_ds), 4),
                "dist_to_ref_pa_max": round(max(ref_ds), 4),
                "within_lang_pairwise": mean_pairwise_dist(embs_by_lang[lang]),
            }
        # Cross-language same-reference consistency (HI vs KN generated from same Punjabi ref)
        cross = [1.0 - float(np.dot(a, b)) for a in embs_by_lang["hi"] for b in embs_by_lang["kn"]]
        speaker_stats["hi_vs_kn_same_ref"] = {"mean": round(statistics.mean(cross), 4), "max": round(max(cross), 4)}
    except Exception as e:
        speaker_stats["error"] = str(e)[:150]

    # 5. Hindi intelligibility check via already-cached Whisper small (CPU int8).
    # Kannada CER is INTENTIONALLY OMITTED because Whisper small outputs Devanagari for Kannada.
    print("Running Hindi CER check (Whisper small CPU int8; KN omitted honestly)...", flush=True)
    hi_cer_summary = {}
    try:
        import librosa
        from faster_whisper import WhisperModel
        wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
        cer_raw_list, cer_trim_list, cer_fit_list = [], [], []
        for it in items:
            if it["lang"] != "hi":
                continue
            for key, path_k in (("raw", "wav_raw"), ("trimmed", "wav_trimmed"), ("fitted", "wav_fitted")):
                x, sr = sf.read(it[path_k], dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)
                if sr != 16000:
                    x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                segs, _ = wm.transcribe(x, language="hi", beam_size=1, vad_filter=False)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                c_norm = char_error_rate(it["text_norm"], hyp)
                c_raw = char_error_rate(it["text_raw"], hyp)
                it[f"hi_asr_{key}"] = hyp
                it[f"hi_cer_norm_{key}"] = c_norm
                it[f"hi_cer_raw_{key}"] = c_raw
                if key == "raw":
                    cer_raw_list.append(c_norm)
                elif key == "trimmed":
                    cer_trim_list.append(c_norm)
                else:
                    cer_fit_list.append(c_norm)
        hi_cer_summary = {
            "scorer": "faster-whisper small (cpu/int8, beam=1, vad=False)",
            "note": "Proxy metric ONLY — not a substitute for native Hindi listening. KN CER omitted (Whisper small emits Devanagari for KN).",
            "raw_norm_med": round(statistics.median(cer_raw_list), 4),
            "raw_norm_mean": round(statistics.mean(cer_raw_list), 4),
            "trimmed_norm_med": round(statistics.median(cer_trim_list), 4),
            "fitted_norm_med": round(statistics.median(cer_fit_list), 4),
            "fitted_norm_mean": round(statistics.mean(cer_fit_list), 4),
        }
    except Exception as e:
        hi_cer_summary["error"] = str(e)[:150]

    # 6. Aggregate statistics (cold vs warm, per lang, per bucket)
    warm_items = [it for it in items if not it["is_cold_first_call"]]

    def agg(sub):
        walls = [x["wall_s"] for x in sub]
        rtfs = [x["rtf"] for x in sub]
        durs = [x["metrics_raw"]["duration_s"] for x in sub]
        trims = [x["trim"]["trimmed_duration_s"] for x in sub]
        leads = [x["metrics_raw"]["lead_sil_s"] for x in sub]
        trails = [x["metrics_raw"]["trail_sil_s"] for x in sub]
        drs_raw = [x["metrics_raw"]["dynamic_range_db_p95_p10"] for x in sub]
        drs_fit = [x["metrics_fitted"]["dynamic_range_db_p95_p10"] for x in sub]
        e4k = [x["metrics_raw"]["energy_above_4k_pct"] for x in sub]
        e8k = [x["metrics_raw"]["energy_above_8k_pct"] for x in sub]
        rolls = [x["metrics_raw"]["rolloff95_hz"] for x in sub]
        flats = [x["metrics_raw"]["spectral_flatness_med"] for x in sub]
        f0_st = [x["metrics_raw"]["f0_std_semitones"] for x in sub if x["metrics_raw"].get("f0_std_semitones") is not None]
        f0_rng = [x["metrics_raw"]["f0_range_semitones_p5_p95"] for x in sub if x["metrics_raw"].get("f0_range_semitones_p5_p95") is not None]
        f0_m = [x["metrics_raw"]["f0_mean_hz"] for x in sub if x["metrics_raw"].get("f0_mean_hz") is not None]
        vr = [x["metrics_raw"]["voiced_ratio"] for x in sub if x["metrics_raw"].get("voiced_ratio") is not None]
        ovf = [x["fit"]["overflow_s"] for x in sub]
        return {
            "n": len(sub),
            "all_decodable": all(x["wav_decodable"] for x in sub),
            "clipped_count": sum(1 for x in sub if x["metrics_raw"]["clipped"]),
            "wall_mean_s": round(statistics.mean(walls), 3),
            "wall_med_s": round(statistics.median(walls), 3),
            "wall_p95_s": percentile(walls, 95),
            "rtf_mean": round(statistics.mean(rtfs), 3),
            "rtf_med": round(statistics.median(rtfs), 3),
            "rtf_p95": percentile(rtfs, 95),
            "dur_raw_mean_s": round(statistics.mean(durs), 3),
            "dur_trim_mean_s": round(statistics.mean(trims), 3),
            "lead_sil_mean_s": round(statistics.mean(leads), 3),
            "trail_sil_mean_s": round(statistics.mean(trails), 3),
            "dr_raw_mean_db": round(statistics.mean(drs_raw), 2),
            "dr_fit_mean_db": round(statistics.mean(drs_fit), 2),
            "rolloff95_mean_hz": round(statistics.mean(rolls), 1),
            "e_gt_4k_mean_pct": round(statistics.mean(e4k), 3),
            "e_gt_8k_mean_pct": round(statistics.mean(e8k), 3),
            "flatness_med": round(statistics.median(flats), 6),
            "f0_mean_hz": round(statistics.mean(f0_m), 1) if f0_m else None,
            "f0_std_st_mean": round(statistics.mean(f0_st), 3) if f0_st else None,
            "f0_range_st_mean": round(statistics.mean(f0_rng), 3) if f0_rng else None,
            "voiced_ratio_mean": round(statistics.mean(vr), 3) if vr else None,
            "pct_raw_in_0.88_1.18": round(100.0 * sum(1 for x in sub if 0.88 <= x["fit"]["required_ratio"] <= 1.18) / len(sub), 1),
            "pct_overflow_gt_0.05s": round(100.0 * sum(1 for v in ovf if v > 0.05) / len(sub), 1),
            "mean_overflow_s": round(statistics.mean(ovf), 3),
            "peak_vram_alloc_max_mb": max(x["peak_vram_alloc_mb"] for x in sub),
            "peak_vram_reserved_max_mb": max(x["peak_vram_reserved_mb"] for x in sub),
            "gpu_util_mean_pct": round(statistics.mean(x["gpu_smi"].get("gpu_util_pct", 0) for x in sub), 1),
            "gpu_temp_max_c": max(x["gpu_smi"].get("temp_c", 0) for x in sub),
            "gpu_power_mean_w": round(statistics.mean(x["gpu_smi"].get("power_w", 0.0) for x in sub), 2),
        }

    # Memory stability check (first 4 warm vs last 4 warm)
    vram_start = [x["post_call_vram_alloc_mb"] for x in warm_items[:4]]
    vram_mid = [x["post_call_vram_alloc_mb"] for x in warm_items[len(warm_items)//2-2:len(warm_items)//2+2]]
    vram_end = [x["post_call_vram_alloc_mb"] for x in warm_items[-4:]]
    mem_stability = {
        "post_load_alloc_mb": post_load_alloc,
        "post_load_reserved_mb": post_load_res,
        "warm_start_mean_mb": round(statistics.mean(vram_start), 2),
        "warm_mid_mean_mb": round(statistics.mean(vram_mid), 2),
        "warm_end_mean_mb": round(statistics.mean(vram_end), 2),
        "drift_end_minus_start_mb": round(statistics.mean(vram_end) - statistics.mean(vram_start), 2),
        "rss_start_mb": items[0]["rss_mb"],
        "rss_end_mb": items[-1]["rss_mb"],
    }

    summary = {
        "cold_load_s": cold_load_s,
        "cold_first_call": {
            "lang": items[0]["lang"],
            "wall_s": items[0]["wall_s"],
            "rtf": items[0]["rtf"],
            "dur_s": items[0]["metrics_raw"]["duration_s"],
        },
        "overall_all_48": agg(items),
        "overall_warm_47": agg(warm_items),
        "by_lang": {lg: agg([x for x in items if x["lang"] == lg]) for lg in ("hi", "kn")},
        "by_lang_warm": {lg: agg([x for x in warm_items if x["lang"] == lg]) for lg in ("hi", "kn")},
        "by_lang_bucket": {
            f"{lg}_{b}": agg([x for x in items if x["lang"] == lg and x["bucket"] == b])
            for lg in ("hi", "kn")
            for b in ("short", "medium", "long")
        },
        "memory_stability": mem_stability,
        "speaker_consistency": speaker_stats,
        "hi_cer_summary": hi_cer_summary,
        "nfe_probe": nfe_probe,
        "rtf_below_1_achieved": any(x["rtf"] < 1.0 for x in items),
    }

    payload = {
        "model_id": MODEL_ID,
        "checkpoint_path": str(ckpt_path),
        "strict_load_report": {
            "total_tensors_verified": 447,
            "missing_keys": [],
            "unexpected_keys": [],
            "max_abs_diff_all_tensors": max_abs_diff,
            "affected_16_tensors_max_diff": affected_16,
        },
        "devices": devices,
        "idle_gpu": idle_smi,
        "disk_free_before_gib": disk_before,
        "disk_free_after_gib": round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2),
        "reference": {
            "wav": str(REF_WAV),
            "language": REF_LANG,
            "text": REF_TEXT,
            "cross_lingual_for_hi": True,
            "cross_lingual_for_kn": True,
            "native_hi_or_kn_ref_available": False,
        },
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "summary": summary,
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FULL BENCHMARK COMPLETE ({payload['elapsed_total_s']}s) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_lang_bucket"}, indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
