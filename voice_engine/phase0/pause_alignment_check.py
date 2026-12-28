"""Phase 0 – pause-alignment compatibility check (run with the project's own .venv, read-only).

For every NATURAL-length clip that has a real slot duration (from past job output), run the
application's own DurationController (0.85x-1.15x bounded fit) and VADService (WebRTC VAD) on it,
exactly as Stage 7/8 would, and report:
  * required stretch ratio (natural duration / slot) and the speed factor actually applied
  * how many clips could NOT fit the slot naturally and by how much they overflow
  * whether VADService finds speech in the fitted audio (format/loudness compatibility)

Usage:  .venv\\Scripts\\python.exe voice_engine\\phase0\\pause_alignment_check.py <manifest.json> <tag>
Writes: voice_engine/phase0/results/<tag>_alignment.json   (temp audio under the user's voice work dir)
"""
import json
import os
import statistics as st
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import soundfile as sf  # noqa: E402


def main(manifest_path: str, tag: str) -> int:
    from services.tts.duration_controller import DurationController
    from services.vad_service import VADService

    man = json.load(open(manifest_path, encoding="utf-8"))
    items = [x for x in man["items"] if x.get("wav") and x.get("success")
             and x.get("kind") == "natural" and x.get("target_duration")]
    vad = VADService()
    tmp = Path(tempfile.mkdtemp(prefix="p0_align_"))
    rows = []
    for i, it in enumerate(items):
        src = ROOT / it["wav"]
        info = sf.info(str(src))
        nat = info.duration
        tgt = float(it["target_duration"])
        out = tmp / f"fit_{i}.wav"
        row = {"engine": it["engine"], "lang": it["lang"], "voice_id": it.get("voice_id"), "bucket": it.get("bucket"),
               "native_sr": info.samplerate, "natural_s": round(nat, 3), "slot_s": tgt,
               "required_ratio": round(nat / tgt, 3)}
        try:
            r = DurationController.fit_audio_to_duration(
                input_audio_path=str(src), output_audio_path=str(out), target_duration=tgt,
                target_start=0.0, target_end=tgt, speaker_id="SPEAKER_00")
            row.update({"speed_factor": r.get("speed_factor"), "cannot_fit_naturally": bool(r.get("cannot_fit_naturally")),
                        "overflow_s": r.get("overflow_seconds"), "timing_error_ms": r.get("timing_error_ms"),
                        "fitted_s": round(sf.info(str(out)).duration, 3)})
            try:
                speech, silence, total = vad.detect_speech_and_silence(str(out))
                row["vad_speech_regions"] = len(speech)
                row["vad_speech_ratio"] = round(sum(r.duration for r in speech) / total, 3) if total else 0.0
                row["vad_ok"] = len(speech) > 0
            except Exception as ex:  # noqa: BLE001
                row["vad_error"] = str(ex)[:120]
        except Exception as ex:  # noqa: BLE001
            row["fit_error"] = str(ex)[:160]
        rows.append(row)

    def agg(sel):
        rr = [r for r in sel if "speed_factor" in r]
        if not rr:
            return {}
        req = [r["required_ratio"] for r in rr]
        n = len(rr)
        return {
            "n": n,
            "required_ratio_median": round(st.median(req), 3),
            "required_ratio_p90": round(sorted(req)[int(0.9 * (n - 1))], 3),
            "pct_required_within_0.85_1.15": round(100 * sum(0.85 <= x <= 1.15 for x in req) / n, 1),
            "pct_cannot_fit_naturally": round(100 * sum(r["cannot_fit_naturally"] for r in rr) / n, 1),
            "mean_overflow_s_when_overflow": round(st.mean([r["overflow_s"] or 0 for r in rr if r["cannot_fit_naturally"]] or [0]), 3),
            "pct_speed_at_ceiling_1.15": round(100 * sum((r["speed_factor"] or 0) >= 1.149 for r in rr) / n, 1),
            "pct_speed_at_floor_0.85": round(100 * sum((r["speed_factor"] or 9) <= 0.851 for r in rr) / n, 1),
            "pct_vad_found_speech": round(100 * sum(bool(r.get("vad_ok")) for r in rr) / n, 1),
            "fit_errors": sum(1 for r in sel if "fit_error" in r),
        }

    groups = {}
    for key in sorted({(r["engine"], r["lang"]) for r in rows}):
        groups[f"{key[0]}|{key[1]}"] = agg([r for r in rows if (r["engine"], r["lang"]) == key])
    json.dump({"groups": groups, "rows": rows}, open(ROOT / "voice_engine" / "phase0" / "results" / f"{tag}_alignment.json", "w",
              encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(groups, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
