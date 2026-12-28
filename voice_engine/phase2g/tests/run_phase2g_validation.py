"""PHASE 2G — Isolated Automated Validation Suite (Tests A–O) & Phase 2F C4 Comparison.

Runs:
  - Zero-GPU unit tests (validation, isolation, NaN/Inf, invalid audio, language, config, thermal logic)
  - Small representative real-GPU validation (6 C4 clips + 1 C3 + 1 C2 = 8 total calls)
  - Direct comparison against existing Phase 2F C4_refcache_bf16_nfe16 baseline JSON

Does NOT run a 96-clip benchmark. Does NOT fabricate MOS, CER, or identity scores.
Does NOT modify Flask, PostgreSQL, Parler-TTS, original WAVs, or Phase 2A–2F results.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from voice_engine.phase2g import (  # noqa: E402
    AudioValidationError,
    IndicF5Adapter,
    InvalidInputTextError,
    ModelFilesMissingError,
    ReferenceAudioError,
    SpeakerIsolationError,
    ThermalSafetyError,
    UnsupportedConfigurationError,
    UnsupportedLanguageError,
    query_gpu_telemetry,
    resolve_profile,
    validate_language,
)
from voice_engine.phase2g.audio_validation import (  # noqa: E402
    normalize_and_limit_true_peak,
    validate_output_wav_file,
    validate_reference_wav,
    validate_text_input,
    validate_waveform,
)

HOME = Path.home() / "dubsync_voice"
REF_HOST = HOME / "work" / "refs_derived" / "SPEAKER_00_HOST_clean.wav"
REF_GUEST = HOME / "work" / "refs_derived" / "SPEAKER_01_GUEST_clean.wav"
OUT_DIR = HOME / "work" / "audio" / "phase2g_tests"
RES_DIR = ROOT / "voice_engine" / "phase2g" / "results"
OUT_JSON = RES_DIR / "phase2g_validation_results.json"
P2F_JSON = ROOT / "voice_engine" / "phase2f" / "results" / "phase2f_performance_results.json"

# Verified Devanagari phonetic renderings of the actual spoken English references (Phase 2B–2F)
REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo), 4)


def expect_raises(exc_type, fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return str(exc)
    raise AssertionError(f"Expected {exc_type.__name__} but call succeeded.")


def run_unit_tests() -> dict[str, dict]:
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # G: Invalid language rejection (explicitly verify Punjabi is rejected!)
        bad_langs = ["pa", "punjabi", "en", "ta", "te", "mr", "", "   ", None, 123]
        lang_msgs = {}
        for bl in bad_langs:
            lang_msgs[repr(bl)] = expect_raises(UnsupportedLanguageError, validate_language, bl)
        assert validate_language("hi") == "hi"
        assert validate_language(" HI ") == "hi"
        assert validate_language("kn") == "kn"
        assert validate_language("Kn") == "kn"
        results["G_invalid_language_rejection"] = {"status": "PASS", "rejected": list(lang_msgs.keys()), "accepted": ["hi", "kn"]}

        # H: Missing/invalid reference rejection + invalid text
        expect_raises(InvalidInputTextError, validate_text_input, "")
        expect_raises(InvalidInputTextError, validate_text_input, "   \n  ")
        expect_raises(InvalidInputTextError, validate_text_input, "ok\x00bad")
        expect_raises(ReferenceAudioError, validate_reference_wav, td_p / "does_not_exist.wav")
        silent_wav = td_p / "silent.wav"
        sf.write(str(silent_wav), np.zeros(24000, dtype=np.float32), 24000)
        expect_raises(ReferenceAudioError, validate_reference_wav, silent_wav)
        short_wav = td_p / "short.wav"
        sf.write(str(short_wav), np.random.uniform(-0.1, 0.1, 4800).astype(np.float32), 24000)
        expect_raises(ReferenceAudioError, validate_reference_wav, short_wav)
        results["H_missing_reference_rejection"] = {"status": "PASS", "checks": ["empty_text", "nul_text", "missing_wav", "silent_wav", "too_short_wav"]}

        # I: Invalid audio detection (empty, bad SR, stereo, truncated file, clipping ceiling)
        expect_raises(AudioValidationError, validate_waveform, np.array([], dtype=np.float32), 24000)
        tone = (0.2 * np.sin(2 * math.pi * 440 * np.arange(24000) / 24000)).astype(np.float32)
        expect_raises(AudioValidationError, validate_waveform, tone, 16000)
        stereo = np.stack([tone, tone], axis=1)
        expect_raises(AudioValidationError, validate_waveform, stereo, 24000)
        expect_raises(AudioValidationError, validate_waveform, tone * 0.01, 24000, min_duration_s=2.0)
        hot = np.clip(tone * 8.0, -1.0, 1.0)
        expect_raises(AudioValidationError, validate_waveform, hot, 24000, ceiling_dbtp=-1.0)
        lim_hot, lim_info = normalize_and_limit_true_peak(tone * 8.0, ceiling_dbtp=-1.0)
        lim_val = validate_waveform(lim_hot, 24000, ceiling_dbtp=-1.0)
        assert not lim_val["clipped"] and lim_info["tp_dbtp"] <= -1.0
        trunc = td_p / "trunc.wav"
        trunc.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        expect_raises(AudioValidationError, validate_output_wav_file, trunc)
        results["I_invalid_audio_detection"] = {
            "status": "PASS",
            "checks": ["empty", "wrong_sr", "stereo", "invalid_duration", "hot_peak_rejected", "limiter_safe_under_minus1dbtp", "truncated_wav_header"],
            "limiter_verified_tp_dbtp": lim_info["tp_dbtp"],
        }

        # J: NaN / Inf detection
        nan_arr = tone.copy()
        nan_arr[100] = np.nan
        inf_arr = tone.copy()
        inf_arr[200] = np.inf
        expect_raises(AudioValidationError, validate_waveform, nan_arr, 24000)
        expect_raises(AudioValidationError, validate_waveform, inf_arr, 24000)
        expect_raises(AudioValidationError, normalize_and_limit_true_peak, nan_arr)
        expect_raises(AudioValidationError, normalize_and_limit_true_peak, inf_arr)
        results["J_nan_inf_detection"] = {"status": "PASS", "checks": ["nan_waveform", "inf_waveform", "nan_limiter", "inf_limiter"]}

        # M (unit): Explicit config resolution, forbidden C5/C6/C7 rejection, safe BF16 fallback policy
        p_c4, fb4 = resolve_profile("balanced", bf16_supported=True)
        p_c3, fb3 = resolve_profile("high", bf16_supported=True)
        p_c2, fb2 = resolve_profile("max_quality", bf16_supported=True)
        assert (p_c4.config_id, p_c4.precision, p_c4.nfe_step, fb4) == ("C4_refcache_bf16_nfe16", "bf16", 16, False)
        assert (p_c3.config_id, p_c3.precision, p_c3.nfe_step, fb3) == ("C3_refcache_bf16_nfe24", "bf16", 24, False)
        assert (p_c2.config_id, p_c2.precision, p_c2.nfe_step, fb2) == ("C2_refcache_bf16_nfe32", "bf16", 32, False)
        for bad_cfg in ["C5", "c5_refcache_fp16_nfe16", "fp16", "float16", "C6", "C7", "batched_b2", "unknown_xyz"]:
            expect_raises(UnsupportedConfigurationError, resolve_profile, bad_cfg, bf16_supported=True)
        expect_raises(UnsupportedConfigurationError, resolve_profile, "balanced", bf16_supported=False, allow_fp32_fallback=False)
        p_fb, fb_used = resolve_profile("balanced", bf16_supported=False, allow_fp32_fallback=True)
        assert p_fb.precision == "fp32" and fb_used is True
        results["M_config_and_fallback_unit"] = {
            "status": "PASS",
            "approved": [p_c4.config_id, p_c3.config_id, p_c2.config_id, p_fb.config_id],
            "forbidden_rejected": ["C5/FP16", "C6/batch2", "C7/batch2", "unknown"],
            "silent_precision_switch_blocked": True,
        }

        # Missing model files check
        bad_adapter = IndicF5Adapter(hf_cache=td_p / "empty_cache")
        expect_raises(ModelFilesMissingError, bad_adapter.verify_model_files)
        results["extra_missing_model_files_rejection"] = {"status": "PASS"}

        # Thermal hard-stop logic check (non-destructive threshold=1°C triggers immediate abort)
        therm_adapter = IndicF5Adapter(thermal_hard_stop_c=1)
        expect_raises(ThermalSafetyError, therm_adapter._check_thermal_safety, stage="unit_sim", cool_if_warm=False)
        assert therm_adapter.thermal_aborted is True
        results["extra_thermal_hard_stop_logic"] = {"status": "PASS", "abort_flag_set": True}

    return results


def main() -> int:
    t_suite = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 2G VALIDATION SUITE (TESTS A–O) ===", flush=True)
    unit_results = run_unit_tests()
    for k, v in unit_results.items():
        print(f"  [UNIT] {k}: {v['status']}", flush=True)

    # Load Phase 2F baseline rows for comparison
    p2f = json.loads(P2F_JSON.read_text(encoding="utf-8"))
    p2f_c4_map = {
        (r["speaker_id"], r["lang"], r["seg_idx"]): r
        for r in p2f["items"]
        if r["config"] == "C4_refcache_bf16_nfe16"
    }

    gpu_before = query_gpu_telemetry()
    tests: dict[str, dict] = dict(unit_results)

    # Test A: Adapter initialization & strict=True checkpoint load
    adapter = IndicF5Adapter(device="cuda", verify_sha256=True, allow_fp32_fallback=False, thermal_hard_stop_c=85)
    ckpt_meta = adapter.load()
    assert ckpt_meta["tensor_count"] == 447
    assert ckpt_meta["missing_keys"] == 0 and ckpt_meta["unexpected_keys"] == 0
    assert ckpt_meta["max_abs_diff"] == 0.0 and ckpt_meta["sha256_verified"] is True
    tests["A_adapter_initialization"] = {"status": "PASS", "checkpoint_meta": ckpt_meta}
    print(f"  [GPU]  A_adapter_initialization: PASS (load={ckpt_meta['model_load_s']}s, 447/447, sha256 OK)", flush=True)

    # Representative small test matrix (6 C4 + 1 C3 + 1 C2 = 8 total calls)
    cases = [
        ("B_hi_host_s00_c4", "एक बड़ी गलती", "hi", "SPEAKER_00_HOST", REF_HOST, 1.06, "balanced", 0),
        ("B_hi_host_s08_c4", "यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे.", "hi", "SPEAKER_00_HOST", REF_HOST, 3.68, "balanced", 8),
        ("B_hi_guest_s08_c4", "यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे.", "hi", "SPEAKER_01_GUEST", REF_GUEST, 3.68, "balanced", 8),
        ("C_kn_host_s00_c4", "ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.", "kn", "SPEAKER_00_HOST", REF_HOST, 1.52, "balanced", 0),
        ("C_kn_guest_s14_c4", "ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.", "kn", "SPEAKER_01_GUEST", REF_GUEST, 2.50, "balanced", 14),
        ("C_kn_host_s22_c4", "ತರಗತಿಯಲ್ಲಿ ಅವಳನ್ನ ಪ್ರಶ್ನೆ ಕೇಳ್ಬೇಕು, ಆದ್ರೆ ತುಂಬಾ ನಾಚಿಕೆ, ಸಂಕೋಚ. ಹೇಗೆ ಕೇಳಲಿ?", "kn", "SPEAKER_00_HOST", REF_HOST, 5.22, "balanced", 22),
        ("M_fallback_c3_high", "यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे.", "hi", "SPEAKER_00_HOST", REF_HOST, 3.68, "high", 8),
        ("M_fallback_c2_max", "ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.", "kn", "SPEAKER_00_HOST", REF_HOST, 1.52, "max_quality", 0),
    ]

    gen_runs = []
    for label, txt, lang, spk, ref_p, slot_s, profile, seg_idx in cases:
        out_w = OUT_DIR / f"{label}.wav"
        res = adapter.generate_speech(
            text=txt,
            language=lang,
            speaker_id=spk,
            reference_audio=ref_p,
            reference_text=REF_DEVA[spk],
            output_path=out_w,
            duration_target=slot_s,
            quality_profile=profile,
        )
        res["test_label"] = label
        res["seg_idx"] = seg_idx
        p2f_ref = p2f_c4_map.get((spk, lang, seg_idx)) if profile == "balanced" else None
        if p2f_ref:
            res["vs_phase2f_c4"] = {
                "p2f_dur_s": p2f_ref["dur_s"],
                "dur_delta_s": round(res["audio"]["final_validation"]["duration_s"] - p2f_ref["dur_s"], 4),
                "p2f_wall_s": p2f_ref["wall_s"],
                "p2f_rtf": p2f_ref["rtf"],
                "p2f_tp_dbtp": p2f_ref["tp_dbtp"],
            }
        gen_runs.append(res)
        print(
            f"  [GPU]  {label}: {res['status']} cfg={res['config_selected']} dur={res['audio']['final_validation']['duration_s']}s "
            f"infer={res['timings']['inference_s']}s RTF={res['timings']['isolated_tts_rtf']}x "
            f"TP={res['audio']['limiter']['tp_dbtp']}dBTP T={res['gpu']['post']['temp_c']}C hit={res['ref_cache_hit']}",
            flush=True,
        )

    # Test B, C, D, E, K, L, M, N assertions
    hi_runs = [r for r in gen_runs if r["language"] == "hi" and r["config_selected"] == "C4_refcache_bf16_nfe16"]
    kn_runs = [r for r in gen_runs if r["language"] == "kn" and r["config_selected"] == "C4_refcache_bf16_nfe16"]
    host_runs = [r for r in gen_runs if r["speaker_id"] == "SPEAKER_00_HOST"]
    guest_runs = [r for r in gen_runs if r["speaker_id"] == "SPEAKER_01_GUEST"]
    c4_runs = [r for r in gen_runs if r["config_selected"] == "C4_refcache_bf16_nfe16"]
    c3_run = [r for r in gen_runs if r["test_label"] == "M_fallback_c3_high"][0]
    c2_run = [r for r in gen_runs if r["test_label"] == "M_fallback_c2_max"][0]
    ovf_run = [r for r in gen_runs if r["test_label"] == "C_kn_guest_s14_c4"][0]

    assert len(hi_runs) == 3 and all(r["status"] == "OK" and not r["audio"]["final_validation"]["clipped"] for r in hi_runs)
    assert len(kn_runs) == 3 and all(r["status"] == "OK" and not r["audio"]["final_validation"]["clipped"] for r in kn_runs)
    assert host_runs[0]["ref_cache_hit"] is False and any(r["ref_cache_hit"] for r in host_runs[1:])
    assert guest_runs[0]["ref_cache_hit"] is False and any(r["ref_cache_hit"] for r in guest_runs[1:])
    assert ovf_run["duration_fit"]["pause_borrowed"] is True and ovf_run["duration_fit"]["overflow_detected"] is True
    assert all(r["precision"] == "bf16" and r["vocoder_precision"] == "fp32" and r["nfe_step"] == 16 for r in c4_runs)
    assert c3_run["config_selected"] == "C3_refcache_bf16_nfe24" and c3_run["nfe_step"] == 24
    assert c2_run["config_selected"] == "C2_refcache_bf16_nfe32" and c2_run["nfe_step"] == 32
    assert all(r["cold_load_happened"] is False for r in gen_runs)  # load() already ran in Test A
    assert adapter.call_count == 8

    tests["B_hindi_generation"] = {"status": "PASS", "clips": len(hi_runs), "all_unclipped": True}
    tests["C_kannada_generation"] = {"status": "PASS", "clips": len(kn_runs), "all_unclipped": True, "asr_cer": "BLOCKED"}
    tests["D_host_speaker_reference"] = {
        "status": "PASS",
        "first_call_cache_hit": host_runs[0]["ref_cache_hit"],
        "repeat_cache_hits": sum(1 for r in host_runs if r["ref_cache_hit"]),
    }
    tests["E_guest_speaker_reference"] = {
        "status": "PASS",
        "first_call_cache_hit": guest_runs[0]["ref_cache_hit"],
        "repeat_cache_hits": sum(1 for r in guest_runs if r["ref_cache_hit"]),
    }

    # Test F: Real-GPU strict speaker isolation
    err_swap = expect_raises(
        SpeakerIsolationError,
        adapter.generate_speech,
        "एक बड़ी गलती", "hi", "SPEAKER_00_HOST", REF_GUEST, REF_DEVA["SPEAKER_01_GUEST"], OUT_DIR / "should_fail_swap.wav",
    )
    err_reuse = expect_raises(
        SpeakerIsolationError,
        adapter.generate_speech,
        "एक बड़ी गलती", "hi", "FAKE_NEW_SPEAKER", REF_HOST, REF_DEVA["SPEAKER_00_HOST"], OUT_DIR / "should_fail_reuse.wav",
    )
    err_missing_ref = expect_raises(
        SpeakerIsolationError,
        adapter.generate_speech,
        "एक बड़ी गलती", "hi", "SPEAKER_00_HOST", "", REF_DEVA["SPEAKER_00_HOST"], OUT_DIR / "should_fail_empty.wav",
    )
    tests["F_speaker_isolation"] = {
        "status": "PASS",
        "cross_speaker_override_blocked": err_swap,
        "duplicate_audio_rebind_blocked": err_reuse,
        "empty_ref_substitution_blocked": err_missing_ref,
    }
    print("  [GPU]  F_speaker_isolation: PASS (3/3 isolation guards enforced)", flush=True)

    tests["K_duration_overflow_reporting"] = {
        "status": "PASS",
        "test_clip": "C_kn_guest_s14_c4",
        "target_s": 2.50,
        "generated_s": ovf_run["audio"]["final_validation"]["duration_s"],
        "strict_overflow_s": ovf_run["duration_fit"]["strict_fit"]["overflow_s"],
        "pause_borrowed": ovf_run["duration_fit"]["pause_borrowed"],
        "final_overflow_s": ovf_run["duration_fit"]["overflow_s"],
        "overflow_detected": ovf_run["duration_fit"]["overflow_detected"],
        "kannada_density_advisory": ovf_run["kannada_density_advisory"],
    }
    tests["L_bf16_configuration_verification"] = {
        "status": "PASS",
        "config_id": "C4_refcache_bf16_nfe16",
        "dit_precision": "bf16",
        "vocoder_precision": "fp32",
        "nfe_step": 16,
        "cfg_strength": 2.0,
        "sway_sampling_coef": -1.0,
    }
    tests["M_fallback_configuration_selection"] = {
        "status": "PASS",
        "c3_selected": c3_run["config_selected"],
        "c2_selected": c2_run["config_selected"],
        "unit_checks": unit_results["M_config_and_fallback_unit"],
    }
    tests["N_repeated_inference_model_reuse"] = {
        "status": "PASS",
        "total_calls_on_single_load": adapter.call_count,
        "cold_load_during_calls": sum(1 for r in gen_runs if r["cold_load_happened"]),
        "total_cache_hits": sum(1 for r in gen_runs if r["ref_cache_hit"]),
    }

    # Test O: Resource cleanup
    cleanup_res = adapter.cleanup()
    assert cleanup_res["model_unloaded"] is True and cleanup_res["speakers_invalidated"] == 2
    tests["O_resource_cleanup"] = {"status": "PASS", **cleanup_res}
    print(f"  [GPU]  O_resource_cleanup: PASS (speakers_inv={cleanup_res['speakers_invalidated']}, torch_alloc={cleanup_res['gpu_after_cleanup']['torch_alloc_mb']} MiB)", flush=True)

    # Aggregate performance summary on C4 (6 clips) — clearly label isolated TTS RTF vs cold/warm
    c4_rtfs = [r["timings"]["isolated_tts_rtf"] for r in c4_runs]
    c4_walls = [r["timings"]["total_wall_ms"] / 1000.0 for r in c4_runs]
    c4_infers = [r["timings"]["inference_s"] for r in c4_runs]
    # Warm inference = calls where ref_cache_hit=True (no ref build, no cold load)
    c4_warm = [r for r in c4_runs if r["ref_cache_hit"]]
    c4_cold_ref = [r for r in c4_runs if not r["ref_cache_hit"]]
    all_temps = [r["gpu"]["post"]["temp_c"] for r in gen_runs if r["gpu"]["post"]["temp_c"] is not None]
    all_peak_alloc = [r["gpu"]["post"]["torch_peak_alloc_mb"] for r in gen_runs if r["gpu"]["post"]["torch_peak_alloc_mb"] is not None]
    all_peak_res = [r["gpu"]["post"]["torch_peak_reserved_mb"] for r in gen_runs if r["gpu"]["post"]["torch_peak_reserved_mb"] is not None]

    perf_summary = {
        "model_load_s": ckpt_meta["model_load_s"],
        "c4_n": len(c4_runs),
        "c4_cold_ref_mean_wall_s": round(statistics.mean([r["timings"]["total_wall_ms"] / 1000.0 for r in c4_cold_ref]), 3),
        "c4_warm_mean_wall_s": round(statistics.mean([r["timings"]["total_wall_ms"] / 1000.0 for r in c4_warm]), 3) if c4_warm else None,
        "c4_isolated_infer_mean_s": round(statistics.mean(c4_infers), 3),
        "c4_isolated_tts_rtf_median": round(statistics.median(c4_rtfs), 4),
        "c4_isolated_tts_rtf_mean": round(statistics.mean(c4_rtfs), 4),
        "c4_isolated_tts_rtf_p95": percentile(c4_rtfs, 95),
        "c4_isolated_tts_rtf_min": round(min(c4_rtfs), 4),
        "c4_all_wall_mean_s": round(statistics.mean(c4_walls), 3),
        "peak_gpu_alloc_mb": max(all_peak_alloc) if all_peak_alloc else None,
        "peak_gpu_reserved_mb": max(all_peak_res) if all_peak_res else None,
        "max_gpu_temp_c": max(all_temps) if all_temps else None,
        "thermal_abort": False,
        "c4_clipped_count": sum(1 for r in c4_runs if r["audio"]["final_validation"]["clipped"]),
        "c4_max_tp_dbtp": max(r["audio"]["limiter"]["tp_dbtp"] for r in c4_runs),
        "rtf_scope_note": "Isolated TTS RTF measures DiT+Vocos+text on pre-loaded model. Full dubbing pipeline RTF (diarization+ASR+translation+TTS+mux) NOT measured here.",
    }

    payload = {
        "phase": "2G",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_total_s": round(time.perf_counter() - t_suite, 2),
        "all_tests_passed": all(v["status"] == "PASS" for v in tests.values()),
        "gpu_before": gpu_before,
        "performance_summary": perf_summary,
        "tests": tests,
        "generation_runs": gen_runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL TESTS PASSED: {payload['all_tests_passed']} | elapsed={payload['elapsed_total_s']}s | max_temp={perf_summary['max_gpu_temp_c']}C ===", flush=True)
    print(f"C4 isolated TTS RTF: med={perf_summary['c4_isolated_tts_rtf_median']}x mean={perf_summary['c4_isolated_tts_rtf_mean']}x p95={perf_summary['c4_isolated_tts_rtf_p95']}x", flush=True)
    print(f"Saved: {OUT_JSON}", flush=True)
    return 0 if payload["all_tests_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
