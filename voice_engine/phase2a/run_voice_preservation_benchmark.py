"""PHASE 2A — Full Human Voice-Preservation Benchmark (IndicF5 English-Ref Cross-Lingual).

Evaluates ALL 48 sentences (24 Hindi + 24 Kannada from `voice_engine/phase0/eval_set.json`)
for EVERY valid clean derived English source speaker:
  - SPEAKER_00_HOST  (7.65 s derived slice [1.40..9.05 s] of speaker_00_reference.wav)
  - SPEAKER_01_GUEST (4.03 s derived slice [4.25..8.28 s] of speaker_01_reference.wav)
Total main matrix: 2 speakers × 48 sentences = 96 English-conditioned inferences.

Preserves verified `strict=True` safetensors reload:
  - 447/447 tensors, 0 missing, 0 unexpected, 0 shape/dtype mismatches, max_abs_diff = 0.0
  - All 16 GRN + Vocos ConvNeXt gamma tensors verified before inference.

Does NOT modify main DubSync AI app, PostgreSQL, Parler-TTS, original speaker recordings,
checkpoint files, or `temp/IndicF5_repo`.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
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

# Fail-fast guard ONLY for unused training module `f5_tts.model.trainer`.
_trainer_guard = types.ModuleType("f5_tts.model.trainer")


class _DisabledTrainer:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("f5_tts.model.trainer.Trainer is disabled in inference-only mode.")


_trainer_guard.Trainer = _DisabledTrainer
sys.modules.setdefault("f5_tts.model.trainer", _trainer_guard)

import librosa  # noqa: E402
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
CKPT_REV = "fb652a96e508091045890dae5bb99fe511facbcf"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
EVAL_SET_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
OUT_AUDIO_ROOT = HOME / "work" / "audio" / "indicf5_voice_pres"
OUT_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "indicf5_voice_preservation_results.json"
OUT_CKPT_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "indicf5_voice_preservation_partial.json"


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
    return round(psutil.Process().memory_info().rss / (1024**2), 1)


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


def classify_sentence_tags(en_text: str, raw_text: str, lang: str, slot_s: float) -> dict:
    """Rule-based tagging of sentence type & lexical emotion cues (NOT acoustic emotion ground truth)."""
    t = en_text.lower()
    tags = []
    if "?" in raw_text or "?" in en_text:
        tags.append("question")
    if re.search(r"\d", raw_text) or re.search(r"\d", en_text):
        tags.append("numbers_dates")
    if re.search(r"\b(NYU|AQI)\b", raw_text):
        tags.append("acronym")
    if "..." in raw_text or "..." in en_text:
        tags.append("ellipsis_pause")
    if re.search(r"\b(so,|yeah,|well,|like|excuse me|right\?|you know)\b", t):
        tags.append("conversational")
    if re.search(r"\b(wonderful|great feeling|beautiful|excited|good call|happy)\b", t):
        emotion = "happy_positive"
    elif re.search(r"\b(mistake|shy|uncomfortable|not confident|sorry|excuse me)\b", t):
        emotion = "concerned_hesitant"
    elif "?" in raw_text or "?" in en_text:
        emotion = "questioning"
    elif re.search(r"\b(totally|have to|big mistake|never|must)\b", t):
        emotion = "emphatic"
    else:
        emotion = "neutral_conversational"
    chars_per_s = round(len(raw_text) / max(0.2, slot_s), 2)
    if chars_per_s >= 18.0:
        tags.append("fast_slot_density")
    elif chars_per_s <= 8.0:
        tags.append("slow_slot_density")
    return {"emotion_cue": emotion, "tags": tags, "slot_chars_per_s": chars_per_s}


def prosody_features(wav_path: Path) -> dict:
    """Extract utterance-level prosody proxies: energy std, sentence-final F0 slope, internal pauses, timbre."""
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < int(0.1 * sr):
        return {}
    rms = librosa.feature.rms(y=x, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
    rms_db = 20.0 * np.log10(rms + 1e-7)
    energy_std_db = float(np.std(rms_db))
    thr_db = float(np.max(rms_db)) - 30.0
    is_sil = rms_db < thr_db
    pauses, cur = 0, 0
    for b in is_sil:
        if b:
            cur += 1
        else:
            if cur >= 15:
                pauses += 1
            cur = 0
    # Spectral centroid / bandwidth / MFCC timbre summary
    cent = float(np.median(librosa.feature.spectral_centroid(y=x, sr=sr)[0]))
    bw = float(np.median(librosa.feature.spectral_bandwidth(y=x, sr=sr)[0]))
    mfcc = np.mean(librosa.feature.mfcc(y=x, sr=sr, n_mfcc=13), axis=1)
    # Sentence-final F0 delta (last 25% active voiced vs middle 50%)
    f0, voiced, _ = librosa.pyin(x, fmin=65.0, fmax=450.0, sr=sr, frame_length=1024, hop_length=256)
    final_f0_delta_st = None
    if f0 is not None and np.sum(voiced) >= 12:
        vf0 = f0[voiced]
        vf0 = vf0[np.isfinite(vf0) & (vf0 > 0)]
        if len(vf0) >= 12:
            q1 = max(1, len(vf0) // 4)
            q3 = max(q1 + 1, 3 * len(vf0) // 4)
            mid_m = float(np.median(vf0[q1:q3]))
            end_m = float(np.median(vf0[q3:]))
            if mid_m > 0 and end_m > 0:
                final_f0_delta_st = round(12.0 * math.log2(end_m / mid_m), 3)
    return {
        "energy_std_db": round(energy_std_db, 2),
        "internal_pauses_gt150ms": pauses,
        "centroid_med_hz": round(cent, 1),
        "bandwidth_med_hz": round(bw, 1),
        "mfcc_13_mean": [round(float(v), 2) for v in mfcc],
        "final_f0_delta_st": final_f0_delta_st,
    }


def main() -> int:
    t_all = time.perf_counter()
    profiles_data = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))
    eval_set = json.loads(EVAL_SET_JSON.read_text(encoding="utf-8"))
    ff_exe = find_ffmpeg_executable()
    speakers = ["SPEAKER_00_HOST", "SPEAKER_01_GUEST"]
    total_jobs = len(speakers) * 48

    disk_before = round(shutil.disk_usage("C:\\").free / (1024**3), 2)
    idle_smi = gpu_smi()
    print(f"START VOICE-PRESERVATION BENCH | jobs={total_jobs} | C: free={disk_before} GiB | idle={idle_smi}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")

    # 1. Load model + strict=True safetensors reload (447/447 bit-identical)
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    ckpt_path = (
        HOME
        / "hf_cache"
        / "hub"
        / "models--ai4bharat--IndicF5"
        / "snapshots"
        / CKPT_REV
        / "model.safetensors"
    )
    raw_sd = load_file(str(ckpt_path), device="cpu")
    load_res = model.load_state_dict(raw_sd, strict=True)
    msd = model.state_dict()
    max_abs_diff = max(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in raw_sd)
    aff_16 = {
        k: round(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()), 12)
        for k in sorted(raw_sd)
        if ".grn." in k or (".backbone.convnext." in k and k.endswith(".gamma"))
    }
    n_tensors = len(raw_sd)
    del raw_sd, msd
    if n_tensors != 447 or load_res.missing_keys or load_res.unexpected_keys or max_abs_diff != 0.0 or len(aff_16) != 16:
        raise RuntimeError(f"strict=True failed: n={n_tensors}, max_diff={max_abs_diff}, aff={len(aff_16)}")
    model = model.to("cuda")
    model.eval()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t_load0, 3)
    post_load_alloc = round(torch.cuda.memory_allocated() / (1024**2), 1)
    post_load_res = round(torch.cuda.memory_reserved() / (1024**2), 1)
    print(f"STRICT RELOAD OK: 447/447, max_abs_diff=0.0, 16/16 | load={cold_load_s}s | vram={post_load_alloc}/{post_load_res} MiB", flush=True)

    # 2. Main 2-speaker × 48-sentence matrix (96 real English-conditioned clips)
    items = []
    global_idx = 0

    for spk_id in speakers:
        prof = profiles_data["profiles"][spk_id]
        ref_wav = prof["derived_clean_wav"]
        ref_txt = prof["asr_verified_transcript"]
        for lang in ("hi", "kn"):
            for seg_idx, entry in enumerate(eval_set["languages"][lang]["selected"]):
                raw_txt = entry["text"]
                en_txt = entry.get("english", "")
                norm_txt, norm_rules = normalize_text(raw_txt, lang)
                bucket = entry["bucket"]
                slot_s = float(entry["target_duration"])
                meta_tags = classify_sentence_tags(en_txt, raw_txt, lang, slot_s)

                raw_wav = OUT_AUDIO_ROOT / "raw" / spk_id / lang / f"seg{seg_idx:02d}_{bucket}.wav"
                trim_wav = OUT_AUDIO_ROOT / "trimmed" / spk_id / lang / f"seg{seg_idx:02d}_{bucket}.wav"
                fit_wav = OUT_AUDIO_ROOT / "atempo" / spk_id / lang / f"seg{seg_idx:02d}_{bucket}.wav"
                raw_wav.parent.mkdir(parents=True, exist_ok=True)
                trim_wav.parent.mkdir(parents=True, exist_ok=True)
                fit_wav.parent.mkdir(parents=True, exist_ok=True)

                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                audio = model(norm_txt, ref_audio_path=ref_wav, ref_text=ref_txt)
                torch.cuda.synchronize()
                wall_s = time.perf_counter() - t0
                smi = gpu_smi()

                arr = np.asarray(audio)
                arr_f = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
                has_nan = bool(np.isnan(arr_f).any())
                has_inf = bool(np.isinf(arr_f).any())
                sf.write(str(raw_wav), arr_f, 24000, subtype="PCM_16")
                with wave.open(str(raw_wav), "rb") as wf:
                    wav_ok = (wf.getframerate() == 24000 and wf.getnchannels() == 1 and wf.getnframes() > 0)

                qa_raw = analyze_wav(raw_wav)
                pros_raw = prosody_features(raw_wav)
                dur_raw = qa_raw["duration_s"]

                tx, trim_rep = trim_edge_silence(arr_f, 24000)
                sf.write(str(trim_wav), tx, 24000, subtype="PCM_16")

                fit_rep = fit_duration_single_pass(
                    str(trim_wav), str(fit_wav), slot_s, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff_exe
                )
                qa_fit = analyze_wav(fit_wav, compute_f0=False)

                peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 1)
                cur_alloc = round(torch.cuda.memory_allocated() / (1024**2), 1)
                rtf = round(wall_s / max(0.05, dur_raw), 4)

                # Semitone pitch delta relative to source English speaker median F0
                ref_f0 = prof["f0_median_hz"]
                gen_f0 = qa_raw.get("f0_median_hz")
                f0_delta_st = round(12.0 * math.log2(gen_f0 / ref_f0), 3) if (ref_f0 and gen_f0 and gen_f0 > 0) else None
                # Relative speaking rate (generated chars/s vs slot chars/s)
                trim_dur = max(0.1, trim_rep.trimmed_duration_s)
                gen_chars_per_s = round(len(norm_txt) / trim_dur, 2)

                items.append({
                    "global_idx": global_idx,
                    "is_cold_first_call": global_idx == 0,
                    "speaker_id": spk_id,
                    "lang": lang,
                    "seg_idx": seg_idx,
                    "bucket": bucket,
                    "slot_s": slot_s,
                    "english_ref_text": en_txt,
                    "text_raw": raw_txt,
                    "text_norm": norm_txt,
                    "norm_rules": norm_rules,
                    "emotion_cue": meta_tags["emotion_cue"],
                    "tags": meta_tags["tags"],
                    "slot_chars_per_s": meta_tags["slot_chars_per_s"],
                    "gen_chars_per_s": gen_chars_per_s,
                    "wav_raw": str(raw_wav),
                    "wav_trimmed": str(trim_wav),
                    "wav_fitted": str(fit_wav),
                    "wav_decodable": wav_ok,
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "wall_s": round(wall_s, 3),
                    "rtf": rtf,
                    "peak_vram_alloc_mb": peak_alloc,
                    "peak_vram_reserved_mb": peak_res,
                    "post_call_vram_alloc_mb": cur_alloc,
                    "rss_mb": rss_mb(),
                    "gpu_smi": smi,
                    "metrics_raw": qa_raw,
                    "prosody_raw": pros_raw,
                    "f0_delta_vs_ref_st": f0_delta_st,
                    "trim": trim_rep.to_dict(),
                    "fit": fit_rep.to_dict(),
                    "metrics_fitted": qa_fit,
                })
                print(
                    f"[{global_idx+1:02d}/{total_jobs}] {spk_id[-5:]} {lang}/{bucket:6s} "
                    f"dur={dur_raw:.2f}s(tr={trim_dur:.2f}s) wall={wall_s:.2f}s RTF={rtf:.2f}x "
                    f"F0={gen_f0}Hz(d={f0_delta_st}st) vram={peak_alloc}/{peak_res}MiB "
                    f"temp={smi.get('temp_c')}C ovf={fit_rep.overflow_s:.2f}s",
                    flush=True,
                )
                global_idx += 1

        # Save incremental checkpoint after each speaker finishes
        OUT_CKPT_JSON.write_text(
            json.dumps({"completed_speakers": speakers[: speakers.index(spk_id) + 1], "items": items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Checkpoint saved after {spk_id} ({len(items)} items).", flush=True)

    # 3. Quick warm `nfe_step=32 vs 16` RTF probe on SPEAKER_00_HOST (2 clips: HI seg08 + KN seg08)
    nfe_probe = []
    try:
        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
        p0 = profiles_data["profiles"]["SPEAKER_00_HOST"]
        ref_pa, ref_pt = preprocess_ref_audio_text(p0["derived_clean_wav"], p0["asr_verified_transcript"])
        for lang, seg_idx in (("hi", 8), ("kn", 8)):
            nt, _ = normalize_text(eval_set["languages"][lang]["selected"][seg_idx]["text"], lang)
            for steps in (32, 16):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                warr, sr_out, _ = infer_process(
                    ref_pa, ref_pt, nt, model.ema_model, model.vocoder,
                    mel_spec_type="vocos", nfe_step=steps, speed=1.0, device="cuda",
                )
                torch.cuda.synchronize()
                ws = time.perf_counter() - t0
                dur_p = len(warr) / float(sr_out)
                nfe_probe.append({
                    "speaker_id": "SPEAKER_00_HOST", "lang": lang, "seg_idx": seg_idx, "nfe_step": steps,
                    "wall_s": round(ws, 3), "dur_s": round(dur_p, 3), "rtf": round(ws / max(0.05, dur_p), 3),
                    "gpu_smi": gpu_smi(),
                })
                print(f"[NFE probe] {lang} seg{seg_idx} steps={steps} wall={ws:.2f}s dur={dur_p:.2f}s RTF={ws/max(0.05,dur_p):.2f}x", flush=True)
    except Exception as e:
        nfe_probe.append({"error": str(e)[:200]})

    # 4. Separate small control clip with Punjabi ref (explicitly SEPARATED from English-ref matrix!)
    pa_control = []
    try:
        pa_wav = ROOT / "temp" / "IndicF5_repo" / "prompts" / "PAN_F_HAPPY_00001.wav"
        pa_txt = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"
        for lang, seg_idx in (("hi", 8), ("kn", 8)):
            nt, _ = normalize_text(eval_set["languages"][lang]["selected"][seg_idx]["text"], lang)
            out_w = OUT_AUDIO_ROOT / "pa_control" / lang / f"seg{seg_idx:02d}_medium.wav"
            out_w.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            audio = model(nt, ref_audio_path=str(pa_wav), ref_text=pa_txt)
            torch.cuda.synchronize()
            ws = time.perf_counter() - t0
            arr = np.asarray(audio)
            arr_f = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
            sf.write(str(out_w), arr_f, 24000, subtype="PCM_16")
            qa_c = analyze_wav(out_w)
            pa_control.append({"lang": lang, "seg_idx": seg_idx, "ref_lang": "pa (Punjabi cross-lingual control)", "wav": str(out_w), "wall_s": round(ws, 3), "rtf": round(ws / max(0.05, qa_c["duration_s"]), 3), "metrics": qa_c})
    except Exception as e:
        pa_control.append({"error": str(e)[:150]})

    # Free GPU before Resemblyzer + Whisper scoring
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Phase 6: Speaker Identity Evaluation (Resemblyzer — imperfect cross-lingual proxy disclosed!)
    print("Running Resemblyzer speaker identity evaluation...", flush=True)
    identity_summary = {}
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        enc = VoiceEncoder("cpu")
        ref_embs = {
            spk_id: enc.embed_utterance(preprocess_wav(profiles_data["profiles"][spk_id]["derived_clean_wav"]))
            for spk_id in speakers
        }
        ref_mfccs = {spk_id: np.array(profiles_data["profiles"][spk_id]["mfcc_13_mean"], dtype=np.float32) for spk_id in speakers}
        gen_embs = defaultdict(list)

        for it in items:
            e = enc.embed_utterance(preprocess_wav(it["wav_trimmed"]))
            own = it["speaker_id"]
            other = [s for s in speakers if s != own][0]
            s_own = float(np.dot(e, ref_embs[own]))
            s_other = float(np.dot(e, ref_embs[other]))
            it["sim_to_own_ref"] = round(s_own, 4)
            it["sim_to_other_ref"] = round(s_other, 4)
            it["sim_margin_own_minus_other"] = round(s_own - s_other, 4)
            it["matched_own_speaker"] = s_own > s_other
            gm = it["prosody_raw"].get("mfcc_13_mean")
            if gm:
                gvec = np.array(gm, dtype=np.float32)
                it["mfcc_l2_dist_to_own_ref"] = round(float(np.linalg.norm(gvec[1:] - ref_mfccs[own][1:])), 2)
                it["mfcc_l2_dist_to_other_ref"] = round(float(np.linalg.norm(gvec[1:] - ref_mfccs[other][1:])), 2)
            gen_embs[(own, it["lang"])].append(e)

        def pairwise_sim(vecs):
            ss = [float(np.dot(vecs[i], vecs[j])) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
            return {"mean": round(statistics.mean(ss), 4), "min": round(min(ss), 4), "max": round(max(ss), 4)} if ss else {}

        for spk_id in speakers:
            identity_summary[spk_id] = {}
            for lang in ("hi", "kn"):
                sub = [x for x in items if x["speaker_id"] == spk_id and x["lang"] == lang]
                own_s = [x["sim_to_own_ref"] for x in sub]
                oth_s = [x["sim_to_other_ref"] for x in sub]
                mar = [x["sim_margin_own_minus_other"] for x in sub]
                f0d = [x["f0_delta_vs_ref_st"] for x in sub if x["f0_delta_vs_ref_st"] is not None]
                mfcc_own = [x["mfcc_l2_dist_to_own_ref"] for x in sub if "mfcc_l2_dist_to_own_ref" in x]
                mfcc_oth = [x["mfcc_l2_dist_to_other_ref"] for x in sub if "mfcc_l2_dist_to_other_ref" in x]
                identity_summary[spk_id][lang] = {
                    "sim_to_own_ref_mean": round(statistics.mean(own_s), 4),
                    "sim_to_own_ref_std": round(statistics.stdev(own_s), 4),
                    "sim_to_other_ref_mean": round(statistics.mean(oth_s), 4),
                    "margin_own_minus_other_mean": round(statistics.mean(mar), 4),
                    "own_beats_other_count": sum(1 for x in sub if x["matched_own_speaker"]),
                    "own_beats_other_pct": round(100.0 * sum(1 for x in sub if x["matched_own_speaker"]) / len(sub), 1),
                    "within_lang_pairwise_sim": pairwise_sim(gen_embs[(spk_id, lang)]),
                    "f0_delta_vs_ref_st_med": round(statistics.median(f0d), 3) if f0d else None,
                    "mfcc_l2_own_mean": round(statistics.mean(mfcc_own), 2) if mfcc_own else None,
                    "mfcc_l2_other_mean": round(statistics.mean(mfcc_oth), 2) if mfcc_oth else None,
                }
            # HI vs KN same-speaker cross-lingual consistency
            cross = [float(np.dot(a, b)) for a in gen_embs[(spk_id, "hi")] for b in gen_embs[(spk_id, "kn")]]
            identity_summary[spk_id]["hi_vs_kn_consistency_sim"] = {"mean": round(statistics.mean(cross), 4), "min": round(min(cross), 4)}
        # Between generated HOST vs GUEST (should be lower than within-speaker!)
        for lang in ("hi", "kn"):
            btw = [float(np.dot(a, b)) for a in gen_embs[("SPEAKER_00_HOST", lang)] for b in gen_embs[("SPEAKER_01_GUEST", lang)]]
            identity_summary[f"host_vs_guest_generated_{lang}"] = {"mean_sim": round(statistics.mean(btw), 4), "mean_dist": round(1.0 - statistics.mean(btw), 4)}
        identity_summary["proxy_disclosure"] = "Resemblyzer embeddings trained primarily on English are IMPERFECT cross-lingual proxies for EN->HI/KN identity; human ABX/MOS listening is mandatory."
    except Exception as e:
        identity_summary["error"] = str(e)[:200]

    # 6. Hindi Whisper small CER proxy (KN intentionally omitted — Whisper small emits Devanagari for KN!)
    print("Running Hindi Whisper small CER check (raw, trimmed, fitted; KN omitted honestly)...", flush=True)
    hi_cer = {}
    try:
        from faster_whisper import WhisperModel
        wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(HOME / "hf_cache" / "whisper"), local_files_only=True)
        for spk_id in speakers:
            raw_cs, trim_cs, fit_cs = [], [], []
            for it in items:
                if it["speaker_id"] != spk_id or it["lang"] != "hi":
                    continue
                for k, pk in (("raw", "wav_raw"), ("trimmed", "wav_trimmed"), ("fitted", "wav_fitted")):
                    x, sr = sf.read(it[pk], dtype="float32")
                    if x.ndim > 1:
                        x = x.mean(axis=1)
                    if sr != 16000:
                        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                    segs, _ = wm.transcribe(x, language="hi", beam_size=1, vad_filter=False)
                    hyp = " ".join(s.text.strip() for s in segs).strip()
                    c_norm = char_error_rate(it["text_norm"], hyp)
                    it[f"hi_asr_{k}"] = hyp
                    it[f"hi_cer_norm_{k}"] = c_norm
                    if k == "raw":
                        raw_cs.append(c_norm)
                    elif k == "trimmed":
                        trim_cs.append(c_norm)
                    else:
                        fit_cs.append(c_norm)
            hi_cer[spk_id] = {
                "raw_norm_med": round(statistics.median(raw_cs), 4),
                "raw_norm_mean": round(statistics.mean(raw_cs), 4),
                "trimmed_norm_med": round(statistics.median(trim_cs), 4),
                "fitted_norm_med": round(statistics.median(fit_cs), 4),
                "fitted_norm_mean": round(statistics.mean(fit_cs), 4),
            }
        hi_cer["scorer_note"] = "faster-whisper small (cpu/int8, beam=1, vad=False). Proxy metric ONLY. KN CER omitted honestly because Whisper small transliterates KN into Devanagari."
    except Exception as e:
        hi_cer["error"] = str(e)[:200]

    # 7. Aggregate stats (cold vs warm, per speaker, per lang, per bucket, per emotion cue)
    def agg(sub):
        if not sub:
            return {}
        walls = [x["wall_s"] for x in sub]
        rtfs = [x["rtf"] for x in sub]
        durs = [x["metrics_raw"]["duration_s"] for x in sub]
        trims = [x["trim"]["trimmed_duration_s"] for x in sub]
        leads = [x["metrics_raw"]["lead_sil_s"] for x in sub]
        trails = [x["metrics_raw"]["trail_sil_s"] for x in sub]
        drs_r = [x["metrics_raw"]["dynamic_range_db_p95_p10"] for x in sub]
        drs_f = [x["metrics_fitted"]["dynamic_range_db_p95_p10"] for x in sub]
        e4k = [x["metrics_raw"]["energy_above_4k_pct"] for x in sub]
        e8k = [x["metrics_raw"]["energy_above_8k_pct"] for x in sub]
        rolls = [x["metrics_raw"]["rolloff95_hz"] for x in sub]
        f0s = [x["metrics_raw"]["f0_median_hz"] for x in sub if x["metrics_raw"].get("f0_median_hz") is not None]
        f0st = [x["metrics_raw"]["f0_std_semitones"] for x in sub if x["metrics_raw"].get("f0_std_semitones") is not None]
        f0rng = [x["metrics_raw"]["f0_range_semitones_p5_p95"] for x in sub if x["metrics_raw"].get("f0_range_semitones_p5_p95") is not None]
        estd = [x["prosody_raw"]["energy_std_db"] for x in sub if "energy_std_db" in x["prosody_raw"]]
        ovf = [x["fit"]["overflow_s"] for x in sub]
        return {
            "n": len(sub),
            "all_decodable": all(x["wav_decodable"] for x in sub),
            "any_nan_inf": any(x["has_nan"] or x["has_inf"] for x in sub),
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
            "dr_raw_mean_db": round(statistics.mean(drs_r), 2),
            "dr_fit_mean_db": round(statistics.mean(drs_f), 2),
            "rolloff95_mean_hz": round(statistics.mean(rolls), 1),
            "e_gt_4k_mean_pct": round(statistics.mean(e4k), 3),
            "e_gt_8k_mean_pct": round(statistics.mean(e8k), 3),
            "f0_med_mean_hz": round(statistics.mean(f0s), 1) if f0s else None,
            "f0_std_st_mean": round(statistics.mean(f0st), 3) if f0st else None,
            "f0_range_st_mean": round(statistics.mean(f0rng), 3) if f0rng else None,
            "energy_std_db_mean": round(statistics.mean(estd), 2) if estd else None,
            "pct_raw_in_0.88_1.18": round(100.0 * sum(1 for x in sub if 0.88 <= x["fit"]["required_ratio"] <= 1.18) / len(sub), 1),
            "pct_overflow_gt_0.05s": round(100.0 * sum(1 for v in ovf if v > 0.05) / len(sub), 1),
            "mean_overflow_s": round(statistics.mean(ovf), 3),
            "peak_vram_alloc_max_mb": max(x["peak_vram_alloc_mb"] for x in sub),
            "peak_vram_reserved_max_mb": max(x["peak_vram_reserved_mb"] for x in sub),
            "gpu_util_mean_pct": round(statistics.mean(x["gpu_smi"].get("gpu_util_pct", 0) for x in sub), 1),
            "gpu_temp_max_c": max(x["gpu_smi"].get("temp_c", 0) for x in sub),
            "gpu_power_mean_w": round(statistics.mean(x["gpu_smi"].get("power_w", 0.0) for x in sub), 2),
        }

    # Emotion & question-intonation check
    emo_summary = {}
    for emo in sorted(set(x["emotion_cue"] for x in items)):
        sub = [x for x in items if x["emotion_cue"] == emo]
        f0s = [x["metrics_raw"]["f0_std_semitones"] for x in sub if x["metrics_raw"].get("f0_std_semitones") is not None]
        fin = [x["prosody_raw"]["final_f0_delta_st"] for x in sub if x["prosody_raw"].get("final_f0_delta_st") is not None]
        es = [x["prosody_raw"]["energy_std_db"] for x in sub if "energy_std_db" in x["prosody_raw"]]
        emo_summary[emo] = {
            "n": len(sub),
            "f0_std_st_mean": round(statistics.mean(f0s), 3) if f0s else None,
            "energy_std_db_mean": round(statistics.mean(es), 2) if es else None,
            "final_f0_delta_st_mean": round(statistics.mean(fin), 3) if fin else None,
        }

    warm_items = [x for x in items if not x["is_cold_first_call"]]
    v_start = [x["post_call_vram_alloc_mb"] for x in warm_items[:6]]
    v_mid = [x["post_call_vram_alloc_mb"] for x in warm_items[len(warm_items) // 2 - 3 : len(warm_items) // 2 + 3]]
    v_end = [x["post_call_vram_alloc_mb"] for x in warm_items[-6:]]

    summary = {
        "cold_load_s": cold_load_s,
        "cold_first_call": {
            "speaker_id": items[0]["speaker_id"],
            "lang": items[0]["lang"],
            "wall_s": items[0]["wall_s"],
            "rtf": items[0]["rtf"],
            "dur_s": items[0]["metrics_raw"]["duration_s"],
        },
        "overall_all_96": agg(items),
        "overall_warm_95": agg(warm_items),
        "by_speaker_lang": {
            f"{sp}_{lg}": agg([x for x in items if x["speaker_id"] == sp and x["lang"] == lg])
            for sp in speakers
            for lg in ("hi", "kn")
        },
        "by_lang_bucket": {
            f"{lg}_{b}": agg([x for x in items if x["lang"] == lg and x["bucket"] == b])
            for lg in ("hi", "kn")
            for b in ("short", "medium", "long")
        },
        "memory_stability": {
            "post_load_alloc_mb": post_load_alloc,
            "post_load_reserved_mb": post_load_res,
            "warm_start_mean_mb": round(statistics.mean(v_start), 2),
            "warm_mid_mean_mb": round(statistics.mean(v_mid), 2),
            "warm_end_mean_mb": round(statistics.mean(v_end), 2),
            "drift_end_minus_start_mb": round(statistics.mean(v_end) - statistics.mean(v_start), 2),
            "rss_start_mb": items[0]["rss_mb"],
            "rss_end_mb": items[-1]["rss_mb"],
        },
        "identity_evaluation": identity_summary,
        "emotion_prosody_by_cue": emo_summary,
        "hi_cer_summary": hi_cer,
        "nfe_probe": nfe_probe,
        "pa_cross_lingual_control": pa_control,
        "rtf_below_1_achieved": any(x["rtf"] < 1.0 for x in items),
        "min_rtf": min(x["rtf"] for x in items),
        "max_rtf": max(x["rtf"] for x in items),
    }

    payload = {
        "benchmark": "PHASE2A_HUMAN_VOICE_PRESERVATION_INDICF5",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_id": MODEL_ID,
        "revision_sha": CKPT_REV,
        "strict_load_report": {
            "total_tensors_verified": n_tensors,
            "missing_keys": [],
            "unexpected_keys": [],
            "max_abs_diff_all_tensors": max_abs_diff,
            "affected_16_tensors_max_diff": aff_16,
        },
        "reference_conditioning": {
            "mode": "ENGLISH_ORIGINAL_HUMAN_CROSS_LINGUAL",
            "speakers": speakers,
            "male_english_ref_available": False,
            "punjabi_ref_used_as_main": False,
        },
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "disk_free_before_gib": disk_before,
        "disk_free_after_gib": round(shutil.disk_usage("C:\\").free / (1024**3), 2),
        "summary": summary,
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FULL 96-CLIP VOICE-PRESERVATION BENCHMARK COMPLETE ({payload['elapsed_total_s']}s) ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_lang_bucket"}, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
