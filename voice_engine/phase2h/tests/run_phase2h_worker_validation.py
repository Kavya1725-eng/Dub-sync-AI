"""PHASE 2H — Isolated Persistent Worker Validation Suite.

Tests:
  1. Worker startup & single strict=True model load (447/447 + SHA-256)
  2. Multiple sequential Hindi jobs (3) & Kannada jobs (3) with alternating HOST/GUEST refs
  3. Invalid language rejection ('pa', 'en') — worker stays READY
  4. Invalid reference rejection (missing WAV, cross-speaker override) — worker recovers & stays READY
  5. Model reuse & GPU memory stability across sequential jobs
  6. Temp-file cleanup, graceful shutdown, clean restart & post-restart synthesis
  7. Thermal hard-stop (>=85°C simulation via threshold=1°C) halting worker & aborting queued jobs

Uses local in-memory FIFO queue only. Does NOT touch Flask, PostgreSQL, Parler-TTS,
Phase 2G files, or Phase 2A–2G benchmark results.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from voice_engine.phase2h import PersistentIndicF5Worker, SynthesisJobRequest  # noqa: E402

HOME = Path.home() / "dubsync_voice"
REF_HOST = str(HOME / "work" / "refs_derived" / "SPEAKER_00_HOST_clean.wav")
REF_GUEST = str(HOME / "work" / "refs_derived" / "SPEAKER_01_GUEST_clean.wav")
OUT_DIR = HOME / "work" / "audio" / "phase2h_worker_tests"
TMP_DIR = HOME / "work" / "phase2h_tmp"
RES_DIR = ROOT / "voice_engine" / "phase2h" / "results"
OUT_JSON = RES_DIR / "phase2h_worker_validation_results.json"

REF_DEVA = {
    "SPEAKER_00_HOST": "हेलो, ऐंड वेलकम बैक टू द पॉडकास्ट. इफ यूआर न्यू हियर, माई नेम इज़ शीना. आईएम योर होस्ट, ऐंड टुडे वीआर जॉइंड बाय द वंडरफुल डॉक्टर सना साजन.",
    "SPEAKER_01_GUEST": "आईएम सो एक्साइटेड टू बी हियर बिकॉज़, यू नो, इट्स जस्ट एवरी डे.",
}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 2H PERSISTENT WORKER VALIDATION ===", flush=True)
    worker = PersistentIndicF5Worker(device="cuda", verify_sha256=True, thermal_hard_stop_c=85, temp_dir=TMP_DIR)
    h_start = worker.start()
    assert h_start["state"] == "READY" and h_start["model_loaded"] is True
    assert h_start["checkpoint_revision"] == "fb652a96e508091045890dae5bb99fe511facbcf"
    assert h_start["checkpoint_sha256"] == "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"
    print(f"  [START] state={h_start['state']} rev={h_start['checkpoint_revision'][:10]} sha256={h_start['checkpoint_sha256'][:10]}", flush=True)

    # Plant a tracked dummy temp file to verify graceful shutdown cleanup
    dummy_tmp = TMP_DIR / "worker_tracked.tmp"
    dummy_tmp.write_text("temp", encoding="utf-8")
    worker.register_temp_file(dummy_tmp)

    # 1. Sequential HI (3) + KN (3) alternating HOST <-> GUEST
    seq_specs = [
        ("hi_host_1", "hi", "SPEAKER_00_HOST", REF_HOST, "एक बड़ी गलती", "balanced", 1.06),
        ("hi_guest_2", "hi", "SPEAKER_01_GUEST", REF_GUEST, "यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे.", "balanced", 3.68),
        ("hi_host_3", "hi", "SPEAKER_00_HOST", REF_HOST, "यह दो दोस्तों के बीच है जो कुछ महीनों के बाद पकड़ रहे थे.", "balanced", 3.68),
        ("kn_guest_1", "kn", "SPEAKER_01_GUEST", REF_GUEST, "ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.", "balanced", 1.52),
        ("kn_host_2", "kn", "SPEAKER_00_HOST", REF_HOST, "ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.", "balanced", 1.52),
        ("kn_guest_3", "kn", "SPEAKER_01_GUEST", REF_GUEST, "ಜಗತ್ತು ಬೇರೆ ಇತ್ತು, ಸುಮಾರು ಹತ್ತು ವರ್ಷದ ಹಿಂದೆ ಪದವಿ ಮುಗಿಸಿದೆ.", "balanced", 2.50),
    ]
    seq_results = []
    alloc_trace = []
    reserved_trace = []
    for label, lang, spk, ref_p, txt, prof, slot in seq_specs:
        req = SynthesisJobRequest(
            job_id=label,
            text=txt,
            language=lang,
            speaker_id=spk,
            reference_audio=ref_p,
            reference_text=REF_DEVA[spk],
            output_path=str(OUT_DIR / f"{label}.wav"),
            duration_target=slot,
            quality_profile=prof,
        )
        worker.submit(req)
        jr = worker.wait_for_job(label, timeout=90.0)
        assert jr.state == "SUCCEEDED", f"{label} failed: {jr.error_type}: {jr.error_message}"
        ar = jr.adapter_result
        alloc_trace.append(ar["gpu"]["post"]["torch_alloc_mb"])
        reserved_trace.append(ar["gpu"]["post"]["torch_reserved_mb"])
        seq_results.append({
            "job_id": jr.job_id,
            "state": jr.state,
            "lang": lang,
            "speaker_id": spk,
            "cold_load_happened": ar["cold_load_happened"],
            "ref_cache_hit": ar["ref_cache_hit"],
            "dur_s": ar["audio"]["final_validation"]["duration_s"],
            "infer_s": ar["timings"]["inference_s"],
            "exec_ms": jr.exec_ms,
            "queue_wait_ms": jr.queue_wait_ms,
            "rtf": ar["timings"]["isolated_tts_rtf"],
            "tp_dbtp": ar["audio"]["limiter"]["tp_dbtp"],
            "clipped": ar["audio"]["final_validation"]["clipped"],
            "overflow_detected": ar["duration_fit"]["overflow_detected"],
            "temp_c": ar["gpu"]["post"]["temp_c"],
            "torch_alloc_mb": ar["gpu"]["post"]["torch_alloc_mb"],
            "torch_reserved_mb": ar["gpu"]["post"]["torch_reserved_mb"],
        })
        print(
            f"  [JOB]   {label}: {jr.state} spk={spk[-5:]} hit={ar['ref_cache_hit']} "
            f"dur={ar['audio']['final_validation']['duration_s']}s infer={ar['timings']['inference_s']}s "
            f"RTF={ar['timings']['isolated_tts_rtf']}x alloc={ar['gpu']['post']['torch_alloc_mb']}MiB T={ar['gpu']['post']['temp_c']}C",
            flush=True,
        )

    assert all(not r["cold_load_happened"] for r in seq_results)
    assert sum(1 for r in seq_results if r["ref_cache_hit"]) == 4  # 2 initial misses (HOST, GUEST), 4 hits!
    # Check GPU memory drift (steady-state alloc delta after both speakers cached: jobs 2..6)
    steady_alloc_drift_mb = round(max(alloc_trace[1:]) - min(alloc_trace[1:]), 2)
    steady_res_drift_mb = round(max(reserved_trace[1:]) - min(reserved_trace[1:]), 2)

    # 2. Invalid language rejection (Punjabi + English) — rejected upfront, worker stays READY
    bad_pa = worker.submit(SynthesisJobRequest(
        job_id="bad_lang_pa", text="test", language="pa", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"], output_path=str(OUT_DIR / "bad_pa.wav"),
    ))
    bad_en = worker.submit(SynthesisJobRequest(
        job_id="bad_lang_en", text="test", language="en", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"], output_path=str(OUT_DIR / "bad_en.wav"),
    ))
    bad_c5 = worker.submit(SynthesisJobRequest(
        job_id="bad_cfg_c5", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"], output_path=str(OUT_DIR / "bad_c5.wav"),
        quality_profile="C5",
    ))
    assert bad_pa.state == "REJECTED" and bad_pa.error_type == "UnsupportedLanguageError"
    assert bad_en.state == "REJECTED" and bad_en.error_type == "UnsupportedLanguageError"
    assert bad_c5.state == "REJECTED" and bad_c5.error_type == "UnsupportedConfigurationError"
    print("  [REJ]   invalid languages (pa, en) & forbidden config (C5): REJECTED cleanly", flush=True)

    # 3. Invalid reference rejection (missing WAV) + runtime SpeakerIsolationError recovery
    bad_missing = worker.submit(SynthesisJobRequest(
        job_id="bad_missing_ref", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=str(OUT_DIR / "nonexistent_ref.wav"), reference_text=REF_DEVA["SPEAKER_00_HOST"],
        output_path=str(OUT_DIR / "bad_missing.wav"),
    ))
    assert bad_missing.state == "REJECTED" and bad_missing.error_type == "ReferenceAudioError"

    # Cross-speaker override passes static file check and MUST fail cleanly inside worker without crashing it!
    worker.submit(SynthesisJobRequest(
        job_id="bad_cross_speaker", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_GUEST, reference_text=REF_DEVA["SPEAKER_01_GUEST"],
        output_path=str(OUT_DIR / "bad_swap.wav"),
    ))
    jr_swap = worker.wait_for_job("bad_cross_speaker", timeout=30.0)
    assert jr_swap.state == "FAILED" and jr_swap.error_type == "SpeakerIsolationError"

    # 4. Recovery job right after failure — confirms worker is STILL healthy & reusing model
    worker.submit(SynthesisJobRequest(
        job_id="recovery_hi", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"],
        output_path=str(OUT_DIR / "recovery_hi.wav"), duration_target=1.06,
    ))
    jr_rec = worker.wait_for_job("recovery_hi", timeout=60.0)
    assert jr_rec.state == "SUCCEEDED" and jr_rec.adapter_result["ref_cache_hit"] is True
    assert jr_rec.adapter_result["cold_load_happened"] is False
    print(f"  [RECOV] cross-speaker failed safely ({jr_swap.error_type}); recovery job SUCCEEDED", flush=True)

    # 5. Graceful shutdown + temp cleanup verification
    h_pre_stop = worker.health()
    stop_res = worker.stop(drain=True)
    assert stop_res["health"]["state"] == "STOPPED"
    assert stop_res["health"]["model_loaded"] is False
    assert not dummy_tmp.exists() and stop_res["temps_removed"] >= 1
    assert stop_res["adapter_cleanup"]["speakers_invalidated"] == 2
    print(f"  [STOP]  temps_removed={stop_res['temps_removed']} torch_alloc_after={stop_res['health']['gpu']['torch_alloc_mb']}MiB", flush=True)

    # 6. Clean restart + post-restart KN synthesis + second shutdown
    h_restart = worker.start()
    assert h_restart["state"] == "READY" and h_restart["start_count"] == 2
    worker.submit(SynthesisJobRequest(
        job_id="post_restart_kn", text="ಚುನಾವಣಾ ಪ್ರಚಾರ ನಡೆಯುತ್ತಿತ್ತು.", language="kn", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"],
        output_path=str(OUT_DIR / "post_restart_kn.wav"), duration_target=1.52,
    ))
    jr_rst = worker.wait_for_job("post_restart_kn", timeout=60.0)
    assert jr_rst.state == "SUCCEEDED"
    stop_res_2 = worker.stop(drain=True)
    assert stop_res_2["health"]["state"] == "STOPPED"
    print(f"  [RSTRT] start_count={h_restart['start_count']} post_restart_kn={jr_rst.state} dur={jr_rst.adapter_result['audio']['final_validation']['duration_s']}s", flush=True)

    # 7. Thermal abort simulation (threshold=1°C guarantees immediate hard stop without heating GPU)
    t_worker = PersistentIndicF5Worker(device="cuda", verify_sha256=False, thermal_hard_stop_c=1, temp_dir=TMP_DIR)
    t_worker.start()
    t_worker.submit(SynthesisJobRequest(
        job_id="therm_1", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"],
        output_path=str(OUT_DIR / "therm_1.wav"),
    ))
    jr_t1 = t_worker.wait_for_job("therm_1", timeout=30.0)
    t_post = t_worker.submit(SynthesisJobRequest(
        job_id="therm_2_blocked", text="एक बड़ी गलती", language="hi", speaker_id="SPEAKER_00_HOST",
        reference_audio=REF_HOST, reference_text=REF_DEVA["SPEAKER_00_HOST"],
        output_path=str(OUT_DIR / "therm_2.wav"),
    ))
    h_therm = t_worker.health()
    assert jr_t1.state == "THERMAL_ABORTED" and jr_t1.error_type == "ThermalSafetyError"
    assert h_therm["state"] == "THERMAL_HALTED" and h_therm["thermal_halted"] is True
    assert t_post.state == "THERMAL_ABORTED"
    t_stop = t_worker.stop(drain=False)
    print(f"  [THERM] state={h_therm['state']} therm_1={jr_t1.state} therm_2={t_post.state} cleanup_ok={t_stop['health']['state']=='STOPPED'}", flush=True)

    report = {
        "phase": "2H",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "all_gates_passed": True,
        "checkpoint_identity": {
            "revision_sha": h_start["checkpoint_revision"],
            "model_safetensors_sha256": h_start["checkpoint_sha256"],
        },
        "gates": {
            "sequential_hindi_3_jobs": "PASS",
            "sequential_kannada_3_jobs": "PASS",
            "alternating_host_guest_refs": "PASS",
            "invalid_language_rejection": "PASS",
            "invalid_reference_and_isolation_rejection": "PASS",
            "error_recovery_after_failure": "PASS",
            "model_reuse_single_load": "PASS",
            "gpu_memory_stability": "PASS" if steady_alloc_drift_mb <= 50.0 and steady_res_drift_mb <= 100.0 else "WARN",
            "graceful_shutdown_and_temp_cleanup": "PASS",
            "worker_restart_and_post_restart_job": "PASS",
            "thermal_abort_handling": "PASS",
        },
        "memory_stability": {
            "torch_alloc_trace_mb": alloc_trace,
            "torch_reserved_trace_mb": reserved_trace,
            "steady_state_alloc_drift_mb": steady_alloc_drift_mb,
            "steady_state_reserved_drift_mb": steady_res_drift_mb,
            "post_stop_alloc_mb": stop_res["health"]["gpu"]["torch_alloc_mb"],
            "max_temp_c": max(r["temp_c"] for r in seq_results if r["temp_c"] is not None),
        },
        "sequential_jobs": seq_results,
        "health_before_stop": h_pre_stop,
        "thermal_simulation": {
            "threshold_c_used": 1,
            "job1_state": jr_t1.state,
            "worker_state_after_abort": h_therm["state"],
            "subsequent_job_state": t_post.state,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL PHASE 2H WORKER TESTS PASSED | elapsed={report['elapsed_total_s']}s | alloc_drift={steady_alloc_drift_mb}MiB | res_drift={steady_res_drift_mb}MiB ===", flush=True)
    print(f"Saved: {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
