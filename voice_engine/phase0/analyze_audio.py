"""Phase 0 – objective audio metrics for ANY engine's output (run in the isolated voice venv).

Input : a manifest JSON produced by measure_existing_tts.py / bench_parler.py (list under "items").
Output: results/<tag>_metrics.json with per-clip metrics, per-voice speaker-embedding distances
        and per-language/engine aggregates.

Metrics are objective PROXIES. They do not replace listening: there is no validated automatic
naturalness (MOS) predictor for Hindi/Kannada, so naturalness is reported through proxies
(pitch movement, dynamics, bandwidth) plus a listening sheet for the human decision.
"""
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "voice_engine" / "phase0" / "results"
os.environ.setdefault("HF_HOME", str(Path.home() / "dubsync_voice" / "hf_cache"))


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)
    return s.lower()


def edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = norm_text(ref), norm_text(hyp)
    return round(edit_distance(r, h) / max(1, len(r)), 4)


def signal_metrics(path: Path) -> dict:
    info = sf.info(str(path))
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    out = {"native_sr": info.samplerate, "duration_s": round(dur, 3), "peak": round(peak, 4),
           "rms": round(rms, 4), "clipped": bool(peak >= 0.999)}
    if dur < 0.15:
        return out
    # silence at edges
    try:
        _, idx = librosa.effects.trim(y, top_db=30)
        out["lead_sil_s"] = round(idx[0] / sr, 3)
        out["trail_sil_s"] = round((len(y) - idx[1]) / sr, 3)
    except Exception:  # noqa: BLE001
        pass
    # pitch movement (expressiveness proxy)
    try:
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        f0 = librosa.yin(y16, fmin=65, fmax=450, sr=16000, frame_length=1024)
        e = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
        n = min(len(f0), len(e) * 1)
        f0 = f0[:n]
        e = np.interp(np.linspace(0, len(e) - 1, n), np.arange(len(e)), e)
        voiced = (e > 0.35 * np.median(e[e > 0]) if np.any(e > 0) else e > 0) & (f0 > 70) & (f0 < 420)
        fv = f0[voiced]
        if len(fv) > 10:
            semis = 12 * np.log2(fv / np.median(fv))
            out["f0_mean_hz"] = round(float(np.mean(fv)), 1)
            out["f0_std_semitones"] = round(float(np.std(semis)), 2)
            out["f0_range_semitones_p5_p95"] = round(float(np.percentile(semis, 95) - np.percentile(semis, 5)), 2)
            out["voiced_ratio"] = round(float(np.mean(voiced)), 3)
    except Exception as ex:  # noqa: BLE001
        out["f0_error"] = str(ex)[:80]
    # bandwidth / spectrum
    try:
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        tot = S.sum() + 1e-12
        out["energy_above_4k_pct"] = round(float(S[freqs >= 4000].sum() / tot * 100), 3)
        out["energy_above_8k_pct"] = round(float(S[freqs >= 8000].sum() / tot * 100), 4)
        out["rolloff95_hz"] = round(float(np.median(librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=sr, roll_percent=0.95))), 0)
        out["spectral_flatness_med"] = round(float(np.median(librosa.feature.spectral_flatness(S=np.sqrt(S)))), 5)
    except Exception as ex:  # noqa: BLE001
        out["spec_error"] = str(ex)[:80]
    # dynamics
    try:
        fr = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        fr = fr[fr > 1e-5]
        out["dynamic_range_db_p95_p10"] = round(float(20 * np.log10(np.percentile(fr, 95) / max(1e-6, np.percentile(fr, 10)))), 1)
    except Exception:  # noqa: BLE001
        pass
    return out


def load_asr(device_pref: str):
    from faster_whisper import WhisperModel
    name = os.environ.get("P0_WHISPER", "small")
    for dev, ct in ((device_pref, "float16" if device_pref == "cuda" else "int8"), ("cpu", "int8")):
        try:
            m = WhisperModel(name, device=dev, compute_type=ct, download_root=str(Path(os.environ["HF_HOME"]) / "whisper"))
            return m, f"{name}/{dev}/{ct}"
        except Exception as ex:  # noqa: BLE001
            print("ASR load failed on", dev, str(ex)[:120], flush=True)
    return None, None


def main(manifest_path: str, tag: str, use_asr: bool = True, use_embed: bool = True) -> int:
    man = json.load(open(manifest_path, encoding="utf-8"))
    items = [x for x in man["items"] if x.get("wav") and x.get("success")]
    print(len(items), "clips to analyse", flush=True)

    asr, asr_desc = (load_asr("cuda") if use_asr else (None, None))
    enc = None
    if use_embed:
        try:
            from resemblyzer import VoiceEncoder, preprocess_wav
            enc = VoiceEncoder(device="cpu")
        except Exception as ex:  # noqa: BLE001
            print("embedding model unavailable:", str(ex)[:160], flush=True)

    emb_by_voice = defaultdict(list)
    for k, it in enumerate(items):
        p = ROOT / it["wav"]
        it["metrics"] = signal_metrics(p)
        if asr is not None and it["kind"] in ("natural", "slot_fit", "speaker_slot", "profile_sample"):
            try:
                wav_y, wav_sr = sf.read(str(p), dtype="float32", always_2d=False)
                if wav_y.ndim > 1:
                    wav_y = wav_y.mean(axis=1)
                if wav_sr != 16000:
                    wav_y = librosa.resample(wav_y, orig_sr=wav_sr, target_sr=16000)
                segs, _ = asr.transcribe(wav_y, language=it["lang"], beam_size=5, vad_filter=False)
                hyp = " ".join(s.text for s in segs).strip()
                it["asr_text"] = hyp
                it["cer"] = cer(it["text"], hyp)
            except Exception as ex:  # noqa: BLE001
                it["asr_error"] = str(ex)[:100]
        if enc is not None and it["kind"] in ("speaker_slot", "profile_sample"):
            try:
                w = preprocess_wav(p)
                if len(w) > 16000 * 0.8:
                    emb_by_voice[(it["engine"], it["lang"], it["voice_id"])].append(enc.embed_utterance(w))
            except Exception as ex:  # noqa: BLE001
                it["embed_error"] = str(ex)[:100]
        if k % 20 == 0:
            print(" ", k, "/", len(items), flush=True)

    # speaker distinctness
    dist = {}
    groups = defaultdict(dict)
    for (eng, lang, vid), embs in emb_by_voice.items():
        v = np.mean(embs, axis=0)
        groups[(eng, lang)][vid] = v / (np.linalg.norm(v) + 1e-9)
    for (eng, lang), voices in groups.items():
        ids = sorted(voices)
        M = np.array([[1 - float(np.dot(voices[a], voices[b])) for b in ids] for a in ids])
        off = M[np.triu_indices(len(ids), 1)] if len(ids) > 1 else np.array([])
        dist[f"{eng}|{lang}"] = {
            "voices": ids, "cosine_distance_matrix": np.round(M, 3).tolist(),
            "min_pair": round(float(off.min()), 3) if off.size else None,
            "mean_pair": round(float(off.mean()), 3) if off.size else None,
            "n_pairs_below_0.05": int((off < 0.05).sum()) if off.size else None,
            "n_pairs_below_0.10": int((off < 0.10).sum()) if off.size else None,
            "n_pairs_total": int(off.size),
        }

    agg = defaultdict(lambda: defaultdict(list))
    for it in items:
        key = f"{it['engine']}|{it['lang']}|{it['kind']}"
        m = it.get("metrics", {})
        for k in ("duration_s", "rolloff95_hz", "energy_above_4k_pct", "f0_std_semitones", "f0_range_semitones_p5_p95",
                  "dynamic_range_db_p95_p10", "rms", "peak"):
            if k in m:
                agg[key][k].append(m[k])
        for k in ("cer", "wall_s", "stretch_factor"):
            if it.get(k) is not None:
                agg[key][k].append(it[k])
    summary = {k: {m: {"mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3),
                       "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3), "n": len(v)}
                   for m, v in d.items()} for k, d in agg.items()}
    out = {"asr_model": asr_desc, "embedding_model": "resemblyzer" if enc is not None else None,
           "speaker_distance": dist, "aggregates": summary, "items": items}
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f"{tag}_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", RES / f"{tag}_metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], use_asr=("--no-asr" not in sys.argv), use_embed=("--no-embed" not in sys.argv)))
