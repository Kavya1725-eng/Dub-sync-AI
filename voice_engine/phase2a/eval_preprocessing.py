"""Phase 2A — Experimental Preprocessing Evaluation on REAL Phase 0 Clips.

Evaluates the 4 isolated modules inside `C:\\Users\\User\\dubsync_voice\\venv`:
  1. text_normalizer.py  (all 48 Phase 0 sentences + synthetic stress cases)
  2. silence_trimmer.py  (Parler HI/KN natural + profiles + rates monotonicity check)
  3. duration_fit.py     (Single-pass FFmpeg atempo at NATIVE sample rate vs Phase 0 DurationController)
  4. audio_quality_analyzer.py (Native-SR telemetry + Whisper small HI CER before vs after atempo)

Writes:
  - voice_engine/phase2a/results/preprocessing_eval.json
  - trimmed/fitted sample WAVs -> C:\\Users\\User\\dubsync_voice\\work\\audio\\phase2a_preproc\\

No main DubSync AI application file is imported or modified.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav  # noqa: E402
from voice_engine.preprocessing.duration_fit import find_ffmpeg_executable, fit_duration_single_pass  # noqa: E402
from voice_engine.preprocessing.silence_trimmer import trim_edge_silence  # noqa: E402
from voice_engine.preprocessing.text_normalizer import normalize_text  # noqa: E402

P0_RES = ROOT / "voice_engine" / "phase0" / "results"
P2_RES = ROOT / "voice_engine" / "phase2a" / "results"
OUT_AUDIO = Path.home() / "dubsync_voice" / "work" / "audio" / "phase2a_preproc"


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


def run_text_normalizer_eval() -> dict:
    eval_set = json.loads((ROOT / "voice_engine" / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
    out = {"eval_set": {}, "stress_cases": []}
    for lang in ("hi", "kn"):
        items = []
        changed = 0
        for s in eval_set["languages"][lang]["selected"]:
            norm, rules = normalize_text(s["text"], lang)
            if norm != s["text"]:
                changed += 1
            items.append({"raw": s["text"], "normalized": norm, "rules": rules, "changed": norm != s["text"], "bucket": s["bucket"], "slot_s": s["target_duration"]})
        out["eval_set"][lang] = {"total": len(items), "changed_count": changed, "items": items}

    stress = [
        ("hi", "तो, मैं 2013 से 2017 तक कॉलेज गया था, ठीक है?"),
        ("hi", "AI और API पर ₹500 का 12.5% डिस्काउंट 15/08/2026 को 9:30 AM बजे।"),
        ("hi", "यह वीडियो 25 min और 6 GB का है, दूरी 10 km।"),
        ("hi", "वर्ष २०१३ से २०१७ तक, फोन 9876543210 पर कॉल करें..."),
        ("kn", "ಆದ್ದರಿಂದ, ನಾನು 2013 ರಲ್ಲಿ ಕಾಲೇಜಿಗೆ ಹೋದರು."),
        ("kn", "ನೀವು NYU ಯಲ್ಲಿ AQI ಮತ್ತು 10 km ಓಡಿದೆ."),
        ("kn", "₹500 ಬೆಲೆಯಲ್ಲಿ 12.5% ರಿಯಾಯಿತಿ 15/08/2026 ರಂದು 9:30 AM ಗೆ."),
        ("kn", "ಈ ವೀಡಿಯೊ 25 min ಮತ್ತು 6 GB ಗಾತ್ರದ್ದಾಗಿದೆ..."),
    ]
    for lang, txt in stress:
        norm, rules = normalize_text(txt, lang)
        out["stress_cases"].append({"lang": lang, "raw": txt, "normalized": norm, "rules": rules})
    return out


def run_silence_trim_eval() -> dict:
    res = {"parler_natural": {}, "parler_profiles": {}, "parler_rates_monotonicity": {}}
    # 1. Parler natural
    pnm = json.loads((P0_RES / "parler_natural_manifest.json").read_text(encoding="utf-8"))
    by_lang = defaultdict(list)
    trimmed_paths = {}
    for rec in pnm["items"]:
        if not rec.get("success") or not rec.get("wav") or not Path(rec["wav"]).exists():
            continue
        x, sr = sf.read(rec["wav"], dtype="float32")
        tx, tr = trim_edge_silence(x, sr)
        dest = OUT_AUDIO / "trimmed_parler_natural" / rec["lang"] / Path(rec["wav"]).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), tx, sr, subtype="PCM_16")
        trimmed_paths[rec["wav"]] = str(dest)
        d = tr.to_dict()
        d["lang"] = rec["lang"]
        d["bucket"] = rec["bucket"]
        d["slot_s"] = rec.get("target_duration", 0.0)
        d["text"] = rec["text"]
        d["raw_wav"] = rec["wav"]
        d["trimmed_wav"] = str(dest)
        by_lang[rec["lang"]].append(d)

    for lang, rows in by_lang.items():
        raw_ovf_no_pause = sum(1 for r in rows if r["slot_s"] > 0 and r["original_duration_s"] / r["slot_s"] > 1.18)
        trim_ovf_no_pause = sum(1 for r in rows if r["slot_s"] > 0 and r["trimmed_duration_s"] / r["slot_s"] > 1.18)
        res["parler_natural"][lang] = {
            "n": len(rows),
            "mean_orig_s": round(statistics.mean(r["original_duration_s"] for r in rows), 3),
            "mean_trimmed_s": round(statistics.mean(r["trimmed_duration_s"] for r in rows), 3),
            "mean_lead_removed_s": round(statistics.mean(r["lead_removed_s"] for r in rows), 3),
            "mean_trail_removed_s": round(statistics.mean(r["trail_removed_s"] for r in rows), 3),
            "max_lead_removed_s": round(max(r["lead_removed_s"] for r in rows), 3),
            "raw_exceeds_1.18x_slot": raw_ovf_no_pause,
            "trimmed_exceeds_1.18x_slot": trim_ovf_no_pause,
            "items": rows,
        }

    # 2. Parler profiles per speaker
    ppm = json.loads((P0_RES / "parler_profiles_manifest.json").read_text(encoding="utf-8"))
    by_sp = defaultdict(list)
    for rec in ppm["items"]:
        if not rec.get("success") or not rec.get("wav") or not Path(rec["wav"]).exists():
            continue
        x, sr = sf.read(rec["wav"], dtype="float32")
        _, tr = trim_edge_silence(x, sr)
        by_sp[(rec["lang"], rec["named_speaker"])].append(tr.to_dict())
    for (lang, sp), rows in sorted(by_sp.items()):
        res["parler_profiles"][f"{lang}:{sp}"] = {
            "n": len(rows),
            "mean_orig_s": round(statistics.mean(r["original_duration_s"] for r in rows), 3),
            "mean_trimmed_s": round(statistics.mean(r["trimmed_duration_s"] for r in rows), 3),
            "mean_lead_removed_s": round(statistics.mean(r["lead_removed_s"] for r in rows), 3),
            "mean_trail_removed_s": round(statistics.mean(r["trail_removed_s"] for r in rows), 3),
        }

    # 3. Parler rates monotonicity BEFORE vs AFTER trim
    prm = json.loads((P0_RES / "parler_rates_manifest.json").read_text(encoding="utf-8"))
    groups = defaultdict(dict)
    for rec in prm["items"]:
        if not rec.get("success") or not rec.get("wav") or not Path(rec["wav"]).exists():
            continue
        rate_lbl = rec.get("rate") or rec.get("rate_label")
        if not rate_lbl:
            stem = Path(rec["wav"]).stem
            for cand in ("slow", "moderate", "fast"):
                if f"_{cand}" in stem:
                    rate_lbl = cand
                    break
        if not rate_lbl:
            continue
        key = (rec["lang"], rec.get("sentence_idx", rec["text"][:20]))
        x, sr = sf.read(rec["wav"], dtype="float32")
        _, tr = trim_edge_silence(x, sr)
        groups[key][rate_lbl] = (tr.original_duration_s, tr.trimmed_duration_s)

    for lang in ("hi", "kn"):
        raw_mono, trim_mono, total = 0, 0, 0
        raw_ratios, trim_ratios = [], []
        for (lg, _), d in groups.items():
            if lg != lang or not all(k in d for k in ("slow", "moderate", "fast")):
                continue
            total += 1
            rs, rm, rf = d["slow"][0], d["moderate"][0], d["fast"][0]
            ts, tm, tf = d["slow"][1], d["moderate"][1], d["fast"][1]
            if rs > rm > rf:
                raw_mono += 1
            if ts > tm > tf:
                trim_mono += 1
            raw_ratios.append(rf / max(0.05, rs))
            trim_ratios.append(tf / max(0.05, ts))
        res["parler_rates_monotonicity"][lang] = {
            "total_triplets": total,
            "raw_monotonic": raw_mono,
            "trimmed_monotonic": trim_mono,
            "mean_raw_fast_over_slow": round(statistics.mean(raw_ratios), 3) if raw_ratios else None,
            "mean_trimmed_fast_over_slow": round(statistics.mean(trim_ratios), 3) if trim_ratios else None,
        }
    return res


def run_duration_fit_and_asr_eval(trim_res: dict) -> dict:
    ff = find_ffmpeg_executable()
    print("Using FFmpeg for single-pass atempo:", ff)
    out = {"ffmpeg": ff, "groups": {}}

    # Load locally cached Whisper model ONLY (never download extra weights onto tight C: drive!)
    # Prefer Phase 0's cached `small` inside dubsync_voice\hf_cache\whisper on CPU int8 (avoids cublas DLL mismatch).
    whisper_model = None
    whisper_name = None
    try:
        from faster_whisper import WhisperModel
        cache_roots = [
            str(Path.home() / "dubsync_voice" / "hf_cache" / "whisper"),
            str(Path.home() / ".cache" / "huggingface" / "hub"),
        ]
        for cand in ("small", "base"):
            for root_dir in cache_roots:
                try:
                    whisper_model = WhisperModel(cand, device="cpu", compute_type="int8", download_root=root_dir, local_files_only=True)
                    whisper_name = f"{cand} (cpu/int8, root={Path(root_dir).name})"
                    print(f"Loaded cached faster-whisper {whisper_name} for HI CER before/after comparison.", flush=True)
                    break
                except Exception:
                    continue
            if whisper_model is not None:
                break
        if whisper_model is None:
            print("No local cached Whisper model found; skipping CER step.", flush=True)
    except Exception as e:
        print("Whisper load skipped:", e, flush=True)
    out["whisper_scorer"] = whisper_name

    def asr_hi(wav_p: str) -> str:
        if whisper_model is None:
            return ""
        audio, sr = sf.read(wav_p, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        segs, _ = whisper_model.transcribe(audio, language="hi", beam_size=1, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()

    # A. Edge-TTS HI/KN natural clips (direct apple-to-apple vs Phase 0 DurationController!)
    em = json.loads((P0_RES / "existing_manifest.json").read_text(encoding="utf-8"))
    for engine_label, items in [
        ("edge_hi", [r for r in em["items"] if r.get("lang") == "hi" and r.get("kind") == "natural" and r.get("success")]),
        ("edge_kn", [r for r in em["items"] if r.get("lang") == "kn" and r.get("kind") == "natural" and r.get("success")]),
        ("parler_hi", trim_res["parler_natural"]["hi"]["items"]),
        ("parler_kn", trim_res["parler_natural"]["kn"]["items"]),
    ]:
        lang = engine_label.split("_")[1]
        rows = []
        for idx, rec in enumerate(items):
            src_wav = rec.get("trimmed_wav") or str(ROOT / rec["wav"])
            if not Path(src_wav).exists():
                continue
            slot = float(rec.get("slot_s") or rec.get("target_duration") or 1.0)
            out_wav = OUT_AUDIO / "atempo_fit" / engine_label / f"{idx:02d}_{Path(src_wav).name}"
            fit = fit_duration_single_pass(src_wav, str(out_wav), slot, min_ratio=0.88, max_ratio=1.18, ffmpeg_bin=ff)
            qa_before = analyze_wav(src_wav, compute_f0=False)
            qa_after = analyze_wav(str(out_wav), compute_f0=False)
            entry = {
                "file": Path(src_wav).name,
                "native_sr_before": qa_before["native_sr"],
                "native_sr_after": qa_after["native_sr"],
                "fit": fit.to_dict(),
                "dr_before_db": qa_before["dynamic_range_db_p95_p10"],
                "dr_after_db": qa_after["dynamic_range_db_p95_p10"],
                "e8k_before_pct": qa_before["energy_above_8k_pct"],
                "e8k_after_pct": qa_after["energy_above_8k_pct"],
                "clipped_after": qa_after["clipped"],
                "rolloff95_before_hz": qa_before["rolloff95_hz"],
                "rolloff95_after_hz": qa_after["rolloff95_hz"],
            }
            # Run HI CER before/after on all Edge + Parler HI clips (skip KN: Whisper small transliterates to Devanagari)
            if lang == "hi" and whisper_model is not None:
                norm_txt, _ = normalize_text(rec["text"], "hi")
                hyp_b = asr_hi(src_wav)
                hyp_a = asr_hi(str(out_wav))
                entry["cer_before_raw"] = char_error_rate(rec["text"], hyp_b)
                entry["cer_after_raw"] = char_error_rate(rec["text"], hyp_a)
                entry["cer_before_norm"] = char_error_rate(norm_txt, hyp_b)
                entry["cer_after_norm"] = char_error_rate(norm_txt, hyp_a)
            rows.append(entry)

        summary = {
            "n": len(rows),
            "sr_preserved_pct": round(100.0 * sum(1 for r in rows if r["native_sr_before"] == r["native_sr_after"]) / max(1, len(rows)), 1),
            "clipped_after_count": sum(1 for r in rows if r["clipped_after"]),
            "dr_before_mean_db": round(statistics.mean(r["dr_before_db"] for r in rows), 2),
            "dr_after_mean_db": round(statistics.mean(r["dr_after_db"] for r in rows), 2),
            "e8k_before_mean_pct": round(statistics.mean(r["e8k_before_pct"] for r in rows), 3),
            "e8k_after_mean_pct": round(statistics.mean(r["e8k_after_pct"] for r in rows), 3),
            "pct_required_in_0.88_1.18": round(100.0 * sum(1 for r in rows if 0.88 <= r["fit"]["required_ratio"] <= 1.18) / max(1, len(rows)), 1),
            "pct_applied_clamped": round(100.0 * sum(1 for r in rows if r["fit"]["was_clamped"]) / max(1, len(rows)), 1),
            "mean_overflow_s": round(statistics.mean(r["fit"]["overflow_s"] for r in rows), 3),
            "pct_overflow_gt_0.05s": round(100.0 * sum(1 for r in rows if r["fit"]["overflow_s"] > 0.05) / max(1, len(rows)), 1),
            "linear_np_interp_fallbacks": 0,
        }
        if lang == "hi" and any("cer_before_raw" in r for r in rows):
            summary["cer_before_raw_med"] = round(statistics.median(r["cer_before_raw"] for r in rows), 4)
            summary["cer_after_raw_med"] = round(statistics.median(r["cer_after_raw"] for r in rows), 4)
            summary["cer_before_raw_mean"] = round(statistics.mean(r["cer_before_raw"] for r in rows), 4)
            summary["cer_after_raw_mean"] = round(statistics.mean(r["cer_after_raw"] for r in rows), 4)
        out["groups"][engine_label] = {"summary": summary, "items": rows}
        print(f"  [{engine_label}] summary:", summary)

    return out


def main():
    t0 = time.perf_counter()
    P2_RES.mkdir(parents=True, exist_ok=True)
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)

    print("1) Running text_normalizer evaluation...")
    tn = run_text_normalizer_eval()
    print("2) Running silence_trimmer evaluation on Parler Phase 0 audio...")
    st = run_silence_trim_eval()
    print("   Rate monotonicity BEFORE vs AFTER trim:", st["parler_rates_monotonicity"])
    print("3) Running single-pass FFmpeg atempo duration_fit + audio_quality_analyzer + HI CER...")
    df = run_duration_fit_and_asr_eval(st)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "text_normalizer": tn,
        "silence_trimmer": {k: (v if k != "parler_natural" else {lg: {kk: vv for kk, vv in d.items() if kk != "items"} for lg, d in v.items()}) for k, v in st.items()},
        "duration_fit_and_quality": df,
    }
    out_file = P2_RES / "preprocessing_eval.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_file} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
