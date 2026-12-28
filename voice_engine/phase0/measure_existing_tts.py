"""Phase 0 – measure the EXISTING TTS (IndicTTSService: Edge neural -> gTTS fallback).

Read-only use of the application code: it imports and calls the current provider exactly as the
pipeline does, writes audio ONLY under voice_engine/phase0/audio/existing/, and never edits a
source file. Run with the project's own venv (needs network for Edge-TTS / gTTS):

    .venv\\Scripts\\python.exe voice_engine\\phase0\\measure_existing_tts.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import soundfile as sf  # noqa: E402

P0 = ROOT / "voice_engine" / "phase0"
AUDIO = P0 / "audio" / "existing"
RES = P0 / "results"
RES.mkdir(parents=True, exist_ok=True)

SLOTS = {
    "hi": ["hi_male_01", "hi_male_02", "hi_male_03", "hi_female_01", "hi_female_02", "hi_female_03"],
    "kn": ["kn_male_01", "kn_male_02", "kn_male_03", "kn_female_01", "kn_female_02", "kn_female_03"],
}
DEFAULT_VOICE = {"hi": "hi_female_01", "kn": "kn_female_01"}


def gpu_snapshot():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip()
        m, t, u = [x.strip() for x in out.split(",")]
        return {"vram_used_mb": int(m), "temp_c": int(t), "util_pct": int(u)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    from services.indic_tts_service import IndicTTSService
    from services.tts.voice_registry import voice_registry

    eval_set = json.load(open(P0 / "eval_set.json", encoding="utf-8"))
    tts = IndicTTSService(target_sample_rate=16000)

    items = []
    g0 = gpu_snapshot()
    r0 = rss_mb()
    t_all = time.perf_counter()

    for lang in ("hi", "kn"):
        d = AUDIO / lang
        d.mkdir(parents=True, exist_ok=True)
        segs = eval_set["languages"][lang]["selected"]

        # A) pipeline-like: default voice, WITH the real slot duration (what the app does today)
        # B) natural: same text, NO target duration (shows how long speech naturally is)
        for i, seg in enumerate(segs):
            for mode in ("natural", "slot_fit"):
                out = d / f"seg{i:02d}_{seg['bucket']}_{mode}.wav"
                kw = dict(target_duration=seg["target_duration"]) if mode == "slot_fit" else {}
                t0 = time.perf_counter()
                tel = tts.synthesize_speech(
                    text=seg["text"], target_language=lang, output_path=str(out),
                    voice_id=DEFAULT_VOICE[lang], speaker_id="SPEAKER_00", gender="female", **kw)
                wall = time.perf_counter() - t0
                cached = "cached" in str(tel.get("tts_model", ""))
                items.append({
                    "engine": "existing_indic_tts", "lang": lang, "kind": mode,
                    "voice_id": DEFAULT_VOICE[lang], "bucket": seg["bucket"], "text": seg["text"],
                    "target_duration": seg["target_duration"], "wav": str(out.relative_to(ROOT)) if tel.get("success") else None,
                    "success": bool(tel.get("success")), "real_provider": tel.get("real_provider"),
                    "provider_voice": tel.get("provider_requested_voice"), "is_fallback": tel.get("is_fallback"),
                    "cache_hit": cached, "wall_s": round(wall, 3),
                    "duration_before_s": tel.get("duration_before"), "duration_after_s": tel.get("duration"),
                    "stretch_factor": tel.get("stretch_factor"), "cannot_fit_naturally": tel.get("cannot_fit_naturally"),
                    "overflow_s": tel.get("overflow_seconds"), "error": tel.get("error"),
                })
                print(lang, i, mode, tel.get("real_provider"), f"{wall:.2f}s", tel.get("stretch_factor"), flush=True)

        # C) speaker distinction: the SAME 4 sentences through every voice slot
        for si, seg in enumerate(segs[8:12]):
            for slot in SLOTS[lang]:
                prof = voice_registry.get_voice(slot)
                out = d / f"spk_{slot}_s{si}.wav"
                t0 = time.perf_counter()
                tel = tts.synthesize_speech(
                    text=seg["text"], target_language=lang, output_path=str(out),
                    voice_profile=prof, voice_id=slot, speaker_id=slot, gender=prof.gender)
                wall = time.perf_counter() - t0
                items.append({
                    "engine": "existing_indic_tts", "lang": lang, "kind": "speaker_slot",
                    "voice_id": slot, "gender": prof.gender, "sentence_idx": si, "text": seg["text"],
                    "wav": str(out.relative_to(ROOT)) if tel.get("success") else None,
                    "success": bool(tel.get("success")), "real_provider": tel.get("real_provider"),
                    "provider_voice": tel.get("provider_requested_voice"), "is_fallback": tel.get("is_fallback"),
                    "cache_hit": "cached" in str(tel.get("tts_model", "")), "wall_s": round(wall, 3),
                    "duration_after_s": tel.get("duration"), "error": tel.get("error"),
                })

    # D) gTTS fallback measured on its own for the same hi/kn sample (it is the fallback path)
    try:
        from services.tts.providers.gtts_provider import GTTSProvider
        gp = GTTSProvider(target_sample_rate=16000)
        for lang in ("hi", "kn"):
            d = AUDIO / lang
            for i, seg in enumerate(eval_set["languages"][lang]["selected"][:8]):
                out = d / f"gtts_seg{i:02d}.wav"
                t0 = time.perf_counter()
                try:
                    res = gp.synthesize(text=seg["text"], target_lang=lang, output_path=str(out))
                    ok, err = True, None
                except Exception as e:  # noqa: BLE001
                    res, ok, err = {}, False, str(e)[:200]
                items.append({
                    "engine": "gtts_fallback", "lang": lang, "kind": "natural", "voice_id": "gtts_default",
                    "text": seg["text"], "bucket": seg["bucket"], "target_duration": seg["target_duration"],
                    "wav": str(out.relative_to(ROOT)) if ok else None, "success": ok,
                    "wall_s": round(time.perf_counter() - t0, 3), "duration_after_s": res.get("duration"), "error": err,
                })
    except Exception as e:  # noqa: BLE001
        items.append({"engine": "gtts_fallback", "success": False, "error": f"gtts setup: {e}"})

    summary = {
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "gpu_before": g0, "gpu_after": gpu_snapshot(), "rss_mb_before": r0, "rss_mb_after": rss_mb(),
        "n_items": len(items), "n_success": sum(1 for x in items if x.get("success")),
    }
    json.dump({"summary": summary, "items": items}, open(RES / "existing_manifest.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
