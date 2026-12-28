"""PHASE 2D — Task 1 (96-clip mapping audit) & Task 2 (forensic failure analysis).

Pure CPU analysis — zero GPU workload, zero modifications to existing files or audio.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
from pathlib import Path

os.environ["HF_HOME"] = r"C:\Users\User\dubsync_voice\hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(r"D:\projects\DubSync AI")
sys.stdout.reconfigure(encoding="utf-8")

P2A_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "indicf5_voice_preservation_results.json"
P2B_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "phase2b_reference_conditioning_results.json"
P2C_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "phase2c_full_validation_results.json"
PROFILES_JSON = ROOT / "voice_engine" / "phase2a" / "results" / "speaker_profiles_phase2a.json"
EVAL_JSON = ROOT / "voice_engine" / "phase0" / "eval_set.json"
OUT_DIR = ROOT / "voice_engine" / "phase2d"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> int:
    p2a = json.loads(P2A_JSON.read_text(encoding="utf-8"))
    p2b = json.loads(P2B_JSON.read_text(encoding="utf-8"))
    p2c = json.loads(P2C_JSON.read_text(encoding="utf-8"))
    profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))["profiles"]
    eval_set = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    # Index 2A and 2B (B_deva_phonetic only)
    idx_2a = {(x["speaker_id"], x["lang"], x["seg_idx"]): x for x in p2a["items"]}
    idx_2b = {
        (x["speaker_id"], x["lang"], x["seg_idx"]): x
        for x in p2b["items"]
        if x["cond_id"] == "B_deva_phonetic"
    }

    # Task 1: Verify ALL 96 mappings & file existence
    mapped = []
    missing_counts = {"en_ref_orig": 0, "en_ref_clean": 0, "p2c_lim": 0, "p2c_trim": 0, "p2c_fit": 0, "p2a_raw": 0, "p2b_lim": 0}
    for x in p2c["items"]:
        key = (x["speaker_id"], x["lang"], x["seg_idx"])
        prof = profiles[x["speaker_id"]]
        a_it = idx_2a.get(key)
        b_it = idx_2b.get(key)
        en_orig = prof["original_wav"]
        en_clean = prof["derived_clean_wav"]
        p2a_wav = a_it["wav_raw"] if a_it else None
        p2b_wav = b_it["wav_limited"] if b_it else None
        exists = {
            "en_ref_orig": Path(en_orig).exists(),
            "en_ref_clean": Path(en_clean).exists(),
            "p2c_lim": Path(x["wav_limited"]).exists(),
            "p2c_trim": Path(x["wav_trimmed"]).exists(),
            "p2c_fit": Path(x["wav_fitted"]).exists(),
            "p2a_raw": bool(p2a_wav and Path(p2a_wav).exists()),
            "p2b_lim": bool(p2b_wav and Path(p2b_wav).exists()),
        }
        for k, ok in exists.items():
            if not ok and (k != "p2b_lim" or b_it is not None):
                missing_counts[k] += 1
        mapped.append({
            "speaker_id": x["speaker_id"],
            "lang": x["lang"],
            "seg_idx": x["seg_idx"],
            "bucket": x["bucket"],
            "slot_s": x["slot_s"],
            "english_sentence": x["english_ref_text"],
            "target_text_raw": x["text_raw"],
            "target_text_norm": x["text_norm"],
            "en_ref_original_wav": en_orig,
            "en_ref_clean_wav": en_clean,
            "en_ref_verified_transcript": prof["asr_verified_transcript"],
            "p2a_wav": p2a_wav if exists["p2a_raw"] else None,
            "p2b_wav": p2b_wav if exists["p2b_lim"] else None,
            "p2c_wav_limited": x["wav_limited"],
            "p2c_wav_trimmed": x["wav_trimmed"],
            "p2c_wav_fitted": x["wav_fitted"],
            "p2c_dur_s": x["dur_s"],
            "p2c_overflow_s": x["fit"]["overflow_s"],
            "p2c_hi_cer": x.get("hi_cer"),
            "p2c_hi_asr": x.get("hi_asr"),
            "p2c_sim_own": x["sim_to_own_ref"],
            "p2c_margin": x["margin_own_minus_other"],
            "p2c_tp_dbtp": x["limiter"]["final_tp_dbtp"],
            "p2c_lead_sil_s": x["metrics_limited"]["lead_sil_s"],
            "p2c_trail_sil_s": x["metrics_limited"]["trail_sil_s"],
            "p2c_internal_pauses_gt150ms": x["prosody"]["internal_pauses_gt150ms"],
            "exists": exists,
        })

    # Task 2: Deep forensic investigation (CPU Whisper beam=5 on priority HI outliers + audio envelope)
    import librosa
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=r"C:\Users\User\dubsync_voice\hf_cache\whisper", local_files_only=True)

    def beam5_hi(wav_path: str) -> dict:
        x, sr = sf.read(wav_path, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        segs, _ = wm.transcribe(x16, language="hi", beam_size=5, temperature=0.0, word_timestamps=True, vad_filter=False)
        segs = list(segs)
        return {
            "text": " ".join(s.text.strip() for s in segs).strip(),
            "words": [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)} for s in segs for w in (s.words or [])],
            "dur_s": round(len(x) / sr, 3),
        }

    def internal_gaps(wav_path: str, thr_below_peak_db: float = 30.0) -> list[dict]:
        x, sr = sf.read(wav_path, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        rms = librosa.feature.rms(y=x, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
        rdb = 20.0 * np.log10(rms + 1e-7)
        sil = rdb < (float(np.max(rdb)) - thr_below_peak_db)
        gaps, start = [], None
        for i, b in enumerate(sil):
            if b and start is None:
                start = i
            elif not b and start is not None:
                dur_ms = (i - start) * 10
                if start > 5 and dur_ms >= 250:
                    gaps.append({"start_s": round(start * 0.01, 2), "dur_ms": dur_ms})
                start = None
        return gaps

    def cer(r: str, h: str) -> float:
        r, h = "".join(r.split()), "".join(h.split())
        dp = list(range(len(h) + 1))
        for i, rc in enumerate(r, 1):
            prev, dp[0] = dp[0], i
            for j, hc in enumerate(h, 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rc == hc else 1))
                prev = cur
        return round(dp[-1] / max(1, len(r)), 4)

    # Investigate top HI outliers (beam=5 re-check!)
    hi_outliers = sorted([x for x in p2c["items"] if x["lang"] == "hi" and x["hi_cer"] >= 0.35], key=lambda t: -t["hi_cer"])
    hi_forensics = []
    for x in hi_outliers:
        b5_lim = beam5_hi(x["wav_limited"])
        b5_fit = beam5_hi(x["wav_fitted"]) if x["speaker_id"] == "SPEAKER_00_HOST" and x["seg_idx"] == 22 else None
        a_it = idx_2a[(x["speaker_id"], "hi", x["seg_idx"])]
        hi_forensics.append({
            "speaker_id": x["speaker_id"],
            "seg_idx": x["seg_idx"],
            "bucket": x["bucket"],
            "slot_s": x["slot_s"],
            "dur_s": x["dur_s"],
            "est_gen_s": x["est_gen_s"],
            "floor_applied": x["floor_1_1s_applied"],
            "ref_chars": len(x["text_norm"]),
            "text_raw": x["text_raw"],
            "text_norm": x["text_norm"],
            "english": x["english_ref_text"],
            "cer_beam1": x["hi_cer"],
            "asr_beam1": x["hi_asr"],
            "cer_beam5_lim": cer(x["text_norm"], b5_lim["text"]),
            "asr_beam5_lim": b5_lim["text"],
            "internal_gaps_gt250ms": internal_gaps(x["wav_limited"]),
            "p2a_dur_s": a_it["metrics_raw"]["duration_s"],
            "p2a_cer_raw": a_it["hi_cer_norm_raw"],
            "b5_fitted_if_s22": b5_fit,
        })

    # Investigate ALL Kannada overflows (>0.05s) and classify root cause
    kn_overflows = []
    for x in p2c["items"]:
        if x["lang"] != "kn":
            continue
        en_len = len(x["english_ref_text"])
        kn_len = len(x["text_norm"])
        slot_cps = kn_len / max(0.2, x["slot_s"])
        gen_cps = kn_len / max(0.2, x["trim"]["trimmed_duration_s"])
        exp_ratio = round(kn_len / max(1, en_len), 2)
        if x["fit"]["overflow_s"] > 0.05:
            # Determine primary root cause
            if slot_cps >= 20.0:
                cause = "translation_density_slot_overload"
            elif x["dur_s"] / max(0.2, x["slot_s"]) > 2.0:
                cause = "tts_duration_estimate_slow_for_guest_ref"
            elif x["metrics_limited"]["lead_sil_s"] > 0.35:
                cause = "excess_leading_silence_plus_expansion"
            else:
                cause = "moderate_text_expansion_and_ref_cadence"
            kn_overflows.append({
                "speaker_id": x["speaker_id"],
                "seg_idx": x["seg_idx"],
                "bucket": x["bucket"],
                "slot_s": x["slot_s"],
                "dur_s": x["dur_s"],
                "trim_s": x["trim"]["trimmed_duration_s"],
                "overflow_s": x["fit"]["overflow_s"],
                "ratio_trim_over_slot": round(x["trim"]["trimmed_duration_s"] / max(0.2, x["slot_s"]), 2),
                "en_chars": en_len,
                "kn_chars": kn_len,
                "kn_over_en_ratio": exp_ratio,
                "required_slot_cps": round(slot_cps, 1),
                "actual_gen_cps": round(gen_cps, 1),
                "lead_sil_s": x["metrics_limited"]["lead_sil_s"],
                "internal_gaps_gt250ms": internal_gaps(x["wav_limited"]),
                "primary_root_cause": cause,
                "norm_rules": x["norm_rules"],
                "text_norm": x["text_norm"],
            })

    kn_overflows.sort(key=lambda r: -r["overflow_s"])

    # Scan internal unnatural pauses (>250ms) across ALL 96 Phase 2C clips
    pause_stats = {"hi": [], "kn": []}
    for x in p2c["items"]:
        gs = internal_gaps(x["wav_limited"])
        if gs:
            pause_stats[x["lang"]].append({
                "spk": x["speaker_id"], "seg_idx": x["seg_idx"], "bucket": x["bucket"],
                "dur_s": x["dur_s"], "gaps": gs, "max_gap_ms": max(g["dur_ms"] for g in gs)
            })

    # Summary counts of KN overflow root causes
    cause_counts = {}
    for r in kn_overflows:
        cause_counts[r["primary_root_cause"]] = cause_counts.get(r["primary_root_cause"], 0) + 1

    # Save complete 96-clip mapping & forensics JSON
    mapping_out = OUT_DIR / "phase2d_96clip_mapping.json"
    mapping_out.write_text(json.dumps({
        "total_mapped": len(mapped),
        "missing_counts": missing_counts,
        "p2b_available_count": sum(1 for m in mapped if m["p2b_wav"]),
        "p2a_available_count": sum(1 for m in mapped if m["p2a_wav"]),
        "items": mapped,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    forensics_out = OUT_DIR / "phase2d_failure_forensics.json"
    forensics_out.write_text(json.dumps({
        "hi_outliers_ge_0_35": hi_forensics,
        "kn_overflows_total": len(kn_overflows),
        "kn_overflow_root_causes": cause_counts,
        "kn_overflows": kn_overflows,
        "internal_gaps_gt250ms_summary": {
            "hi_clips_with_gap": len(pause_stats["hi"]),
            "kn_clips_with_gap": len(pause_stats["kn"]),
            "hi_top5": sorted(pause_stats["hi"], key=lambda g: -g["max_gap_ms"])[:5],
            "kn_top5": sorted(pause_stats["kn"], key=lambda g: -g["max_gap_ms"])[:5],
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also build sealed blind mapping for the HTML & Markdown listening interfaces (seed=20260427)
    rng = random.Random(20260427)
    # Priority balanced subset (14 HI + 14 KN covering best, median, outliers, short, medium, long, questions, numbers, acronyms, both speakers)
    hi_picks = [
        ("SPEAKER_00_HOST", 0), ("SPEAKER_01_GUEST", 0),   # short seg00 ("एक बड़ी गलती")
        ("SPEAKER_00_HOST", 2), ("SPEAKER_00_HOST", 3),    # short outliers
        ("SPEAKER_01_GUEST", 4), ("SPEAKER_00_HOST", 8),   # best short + seg08 2A/2B/2C
        ("SPEAKER_01_GUEST", 8), ("SPEAKER_00_HOST", 9),   # seg08/seg09 2A/2B/2C
        ("SPEAKER_01_GUEST", 9), ("SPEAKER_01_GUEST", 14), # seg09 + best 2C (0.037)
        ("SPEAKER_01_GUEST", 18), ("SPEAKER_01_GUEST", 20),# question + years 2013-2017
        ("SPEAKER_00_HOST", 22), ("SPEAKER_01_GUEST", 22), # HOST s22 failure + GUEST s22 contrast
    ]
    kn_picks = [
        ("SPEAKER_00_HOST", 0), ("SPEAKER_01_GUEST", 0),   # seg00 2A/2B/2C
        ("SPEAKER_01_GUEST", 4), ("SPEAKER_00_HOST", 7),   # runaway #1 (64 chars) + short question
        ("SPEAKER_00_HOST", 8), ("SPEAKER_01_GUEST", 8),   # seg08 2A/2B/2C
        ("SPEAKER_00_HOST", 9), ("SPEAKER_01_GUEST", 14),  # year 2013 + runaway #2
        ("SPEAKER_00_HOST", 16), ("SPEAKER_00_HOST", 18),  # NYU + AQI
        ("SPEAKER_00_HOST", 20), ("SPEAKER_01_GUEST", 20), # long contrast
        ("SPEAKER_00_HOST", 22), ("SPEAKER_01_GUEST", 22), # long question + runaway #3
    ]
    idx_m = {(m["speaker_id"], m["lang"], m["seg_idx"]): m for m in mapped}

    blind_key = {"seed": 20260427, "hi": [], "kn": []}
    blind_items = {"hi": [], "kn": []}
    for lg, picks in (("hi", hi_picks), ("kn", kn_picks)):
        for i, (spk, si) in enumerate(picks, 1):
            m = idx_m[(spk, lg, si)]
            candidates = [("Phase2A", m["p2a_wav"]), ("Phase2C", m["p2c_wav_limited"])]
            if m["p2b_wav"]:
                candidates.append(("Phase2B", m["p2b_wav"]))
            rng.shuffle(candidates)
            labels = ["Clip A", "Clip B", "Clip C"][: len(candidates)]
            key_row = {"item_id": f"{lg.upper()}-{i:02d}", "speaker_id": spk, "seg_idx": si, "mapping": {}}
            clips = []
            for lbl, (ph, wpath) in zip(labels, candidates):
                key_row["mapping"][lbl] = ph
                clips.append({"label": lbl, "wav_path": wpath})
            blind_key[lg].append(key_row)
            blind_items[lg].append({
                "item_id": f"{lg.upper()}-{i:02d}",
                "speaker_label": "Speaker 00 (Host)" if "HOST" in spk else "Speaker 01 (Guest)",
                "bucket": m["bucket"],
                "slot_s": m["slot_s"],
                "english_sentence": m["english_sentence"],
                "target_text": m["target_text_norm"],
                "en_ref_wav": m["en_ref_clean_wav"],
                "clips": clips,
            })

    (OUT_DIR / "SEALED_BLIND_KEY.json").write_text(json.dumps(blind_key, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "blind_items_public.json").write_text(json.dumps(blind_items, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "mapped_total": len(mapped),
        "missing_counts": missing_counts,
        "hi_outliers_count": len(hi_forensics),
        "hi_s22_host": [h for h in hi_forensics if h["speaker_id"] == "SPEAKER_00_HOST" and h["seg_idx"] == 22],
        "kn_overflows_total": len(kn_overflows),
        "kn_overflow_root_causes": cause_counts,
        "kn_top5_overflows": kn_overflows[:5],
        "pause_gaps_gt250ms": {"hi": len(pause_stats["hi"]), "kn": len(pause_stats["kn"])},
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
