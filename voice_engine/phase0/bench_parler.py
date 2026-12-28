"""Phase 0 – benchmark AI4Bharat Indic Parler-TTS (run ONLY in the isolated voice venv).

    %USERPROFILE%\\dubsync_voice\\venv\\Scripts\\python.exe voice_engine\\phase0\\bench_parler.py <stage> [--dtype bf16|fp32]

Stages: smoke | natural | rates | profiles | seeds
Audio is written to %USERPROFILE%\\dubsync_voice\\work\\audio\\parler\\ (outside OneDrive); manifests go to
voice_engine/phase0/results/parler_<stage>_manifest.json (wav paths are absolute).
No application source file is imported or modified.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home() / "dubsync_voice"
os.environ.setdefault("HF_HOME", str(HOME / "hf_cache"))
os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P0 = ROOT / "voice_engine" / "phase0"
RES = P0 / "results"
AUDIO = HOME / "work" / "audio" / "parler"
MODEL_ID = "ai4bharat/indic-parler-tts"
QUALITY = "The recording is of very high quality, with the speaker's voice sounding clear and very close up."

# Named speakers published for the model (model card). Gender is VERIFIED empirically in the report (F0), not assumed.
SPEAKERS = {
    "hi": {"Rohit": "male", "Aman": "male", "Divya": "female", "Rani": "female"},
    "kn": {"Suresh": "male", "Chetan": "male", "Anu": "female", "Vidya": "female"},
}
STYLES = {
    "neutral": "speaks in a clear, neutral tone at a moderate speed with moderate pitch, with minimal expression",
    "warm": "speaks in a warm, friendly conversational tone at a moderate speed, with natural expressive intonation",
    "energetic": "speaks in an energetic, enthusiastic and very expressive way at a fast speed with slightly high pitch",
    "calm": "speaks in a calm, soothing and gentle tone at a slightly slow speed with low pitch",
    "authoritative": "speaks in a deep, confident and authoritative tone at a measured speed with low pitch and clear emphasis",
    "soft": "speaks softly and intimately, slightly slow and expressive, as if talking to one listener",
}
RATE_WORDS = {"slow": "very slowly", "moderate": "at a moderate speed", "fast": "very fast"}
DEFAULT_SPK = {"hi": "Divya", "kn": "Anu"}


def desc(speaker: str, style_phrase: str) -> str:
    return f"{speaker}'s voice {style_phrase}. {QUALITY}"


def smi():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                                    text=True, timeout=10).strip().split(",")
        return {"vram_used_mb": int(o[0]), "temp_c": int(o[1]), "power_w": float(o[2])}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:80]}


def rss_mb():
    import psutil
    return round(psutil.Process().memory_info().rss / 1e6, 1)


class Engine:
    def __init__(self, dtype_name: str):
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype_name]
        self.dtype_name = dtype_name
        t0 = time.perf_counter()
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=self.dtype).to(self.dev)
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.dtok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.sr = int(
            getattr(self.model.config, "sampling_rate", None)
            or getattr(getattr(self.model.config, "audio_encoder", None), "sampling_rate", None)
            or 44100
        )
        self.n_params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1)

    @torch.no_grad()
    def gen(self, text: str, description: str, seed: int = 0):
        torch.manual_seed(seed)
        if self.dev == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
        d = self.dtok(description, return_tensors="pt").to(self.dev)
        p = self.tok(text, return_tensors="pt").to(self.dev)
        t0 = time.perf_counter()
        out = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                  prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        return out.float().cpu().numpy().squeeze(), wall


def run_item(eng: Engine, rec: dict, text: str, description: str, wav: Path, seed: int = 0) -> dict:
    wav.parent.mkdir(parents=True, exist_ok=True)
    if wav.exists() and wav.stat().st_size > 1000 and os.environ.get("P0_RESUME_WAVS", "1") == "1":
        info = sf.info(str(wav))
        rec.update({"wav": str(wav), "success": info.duration > 0.1, "wall_s": None, "duration_after_s": round(info.duration, 3),
                    "rtf": None, "seed": seed, "description": description, "resumed_from_disk": True, "peak_vram_alloc_mb": None})
        return rec
    if eng.dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        audio, wall = eng.gen(text, description, seed)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError(f"Non-finite or empty audio generated (size={audio.size})")
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.99:
            audio = audio / peak * 0.95
        sf.write(str(wav), audio, eng.sr, subtype="PCM_16")
        dur = len(audio) / eng.sr
        rec.update({"wav": str(wav), "success": dur > 0.1, "wall_s": round(wall, 3), "duration_after_s": round(dur, 3),
                    "rtf": round(wall / dur, 3) if dur else None, "seed": seed, "description": description,
                    "peak_vram_alloc_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if eng.dev == "cuda" else None})
    except Exception as ex:  # noqa: BLE001
        rec.update({"wav": None, "success": False, "error": str(ex)[:300]})
    return rec


def load_eval():
    return json.load(open(P0 / "eval_set.json", encoding="utf-8"))["languages"]


def finish(stage: str, eng: Engine, items: list, t_start: float):
    ok = [x for x in items if x.get("success")]
    walls = [x["wall_s"] for x in ok if x.get("wall_s") is not None]
    rtfs = [x["rtf"] for x in ok if x.get("rtf") is not None]
    vrams = [x["peak_vram_alloc_mb"] for x in ok if x.get("peak_vram_alloc_mb") is not None]
    summ = {"stage": stage, "dtype": eng.dtype_name, "device": eng.dev, "params_million": eng.n_params_m,
            "sample_rate": eng.sr, "model_load_s": eng.load_s, "n_items": len(items), "n_success": len(ok),
            "n_resumed": sum(1 for x in ok if x.get("resumed_from_disk")),
            "total_wall_s": round(time.perf_counter() - t_start, 1),
            "mean_gen_wall_s": round(float(np.mean(walls)), 3) if walls else None,
            "mean_rtf": round(float(np.mean(rtfs)), 3) if rtfs else None,
            "peak_vram_alloc_mb_max": max(vrams, default=None),
            "rss_mb": rss_mb(), "gpu_after": smi()}
    RES.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summ, "items": items}, open(RES / f"parler_{stage}_manifest.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summ, indent=2), flush=True)


def stage_smoke(dtype):
    ev = load_eval()
    t_start = time.perf_counter()
    eng = Engine(dtype)
    print("loaded", dtype, eng.load_s, "s; params(M)", eng.n_params_m, "sr", eng.sr, smi(), flush=True)
    items = []
    for lang in ("hi", "kn"):
        seg = ev[lang]["selected"][8]
        for rep in range(3):  # first call includes CUDA warm-up; recorded as rep 0
            rec = {"engine": f"parler_{dtype}", "lang": lang, "kind": "smoke", "rep": rep, "text": seg["text"],
                   "target_duration": seg["target_duration"], "voice_id": f"{DEFAULT_SPK[lang]}-neutral"}
            run_item(eng, rec, seg["text"], desc(DEFAULT_SPK[lang], STYLES["neutral"]),
                     AUDIO / f"smoke_{dtype}_{lang}_{rep}.wav")
            print(lang, rep, rec.get("wall_s"), rec.get("duration_after_s"), rec.get("rtf"), rec.get("peak_vram_alloc_mb"),
                  rec.get("error"), flush=True)
            items.append(rec)
    finish(f"smoke_{dtype}", eng, items, t_start)


def stage_natural(dtype, eng=None):
    ev = load_eval()
    t_start = time.perf_counter()
    if eng is None:
        eng = Engine(dtype)
        eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))  # warm-up, excluded
    items = []
    for lang in ("hi", "kn"):
        spk = DEFAULT_SPK[lang]
        for i, seg in enumerate(ev[lang]["selected"]):
            rec = {"engine": "parler", "lang": lang, "kind": "natural", "voice_id": f"{spk}-neutral", "bucket": seg["bucket"],
                   "text": seg["text"], "target_duration": seg["target_duration"]}
            run_item(eng, rec, seg["text"], desc(spk, STYLES["neutral"]), AUDIO / lang / f"natural_seg{i:02d}_{seg['bucket']}.wav")
            print(f"[natural] {lang} {i} wall={rec.get('wall_s')} dur={rec.get('duration_after_s')} rtf={rec.get('rtf')} err={rec.get('error')}", flush=True)
            items.append(rec)
    finish("natural", eng, items, t_start)


def stage_rates(dtype, eng=None):
    ev = load_eval()
    t_start = time.perf_counter()
    if eng is None:
        eng = Engine(dtype)
        eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))
    items = []
    for lang in ("hi", "kn"):
        spk = DEFAULT_SPK[lang]
        segs = ev[lang]["selected"]
        pick = [(i, segs[i]) for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)]
        for i, seg in pick:
            for rname, rword in RATE_WORDS.items():
                style = f"speaks in a clear, neutral tone {rword}, with moderate pitch"
                rec = {"engine": "parler", "lang": lang, "kind": "rate_test", "rate_word": rname, "voice_id": f"{spk}-{rname}",
                       "bucket": seg["bucket"], "text": seg["text"], "target_duration": seg["target_duration"]}
                run_item(eng, rec, seg["text"], desc(spk, style), AUDIO / lang / f"rate_{rname}_seg{i:02d}.wav")
                print(f"[rates] {lang} {i} {rname} dur={rec.get('duration_after_s')} wall={rec.get('wall_s')}", flush=True)
                items.append(rec)
    finish("rates", eng, items, t_start)


def stage_profiles(dtype, eng=None):
    ev = load_eval()
    t_start = time.perf_counter()
    if eng is None:
        eng = Engine(dtype)
        eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))
    # 4 speakers x 4 contrasting styles per language = 32 distinct profiles (>= 20) x 2 sentences = 64 clips
    profile_styles = ("neutral", "warm", "energetic", "calm")
    items = []
    for lang in ("hi", "kn"):
        sents = ev[lang]["selected"][8:10]  # 2 medium-length sentences matching existing-engine speaker test
        for spk, gender in SPEAKERS[lang].items():
            for sname in profile_styles:
                sphrase = STYLES[sname]
                vid = f"{spk}-{sname}"
                for si, seg in enumerate(sents):
                    rec = {"engine": "parler", "lang": lang, "kind": "profile_sample", "voice_id": vid, "named_speaker": spk,
                           "declared_gender": gender, "style": sname, "sentence_idx": si, "text": seg["text"]}
                    run_item(eng, rec, seg["text"], desc(spk, sphrase), AUDIO / lang / f"prof_{vid}_s{si}.wav")
                    items.append(rec)
                print(f"[profiles] {lang} {vid} durs={[x.get('duration_after_s') for x in items[-2:]]}", flush=True)
    finish("profiles", eng, items, t_start)


def stage_seeds(dtype, eng=None):
    ev = load_eval()
    t_start = time.perf_counter()
    if eng is None:
        eng = Engine(dtype)
        eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))
    items = []
    for lang in ("hi", "kn"):
        seg = ev[lang]["selected"][9]
        for spk in list(SPEAKERS[lang])[:4]:
            for seed in range(4):
                rec = {"engine": "parler", "lang": lang, "kind": "profile_sample", "voice_id": f"seedtest-{spk}",
                       "named_speaker": spk, "style": "neutral", "sentence_idx": seed, "text": seg["text"]}
                run_item(eng, rec, seg["text"], desc(spk, STYLES["neutral"]), AUDIO / lang / f"seed_{spk}_{seed}.wav", seed=seed)
                items.append(rec)
        print(f"[seeds] {lang} seeds done", flush=True)
    finish("seeds", eng, items, t_start)


def stage_batch_all(dtype):
    eng = Engine(dtype)
    print("BATCH_ALL loaded", dtype, eng.load_s, "s; params(M)", eng.n_params_m, "sr", eng.sr, smi(), flush=True)
    eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))  # warm-up, excluded
    stage_natural(dtype, eng=eng)
    stage_rates(dtype, eng=eng)
    stage_profiles(dtype, eng=eng)
    stage_seeds(dtype, eng=eng)


def stage_remaining(dtype):
    eng = Engine(dtype)
    print("REMAINING loaded", dtype, eng.load_s, "s; params(M)", eng.n_params_m, "sr", eng.sr, smi(), flush=True)
    eng.gen("नमस्ते", desc("Divya", STYLES["neutral"]))  # warm-up, excluded
    stage_rates(dtype, eng=eng)
    stage_profiles(dtype, eng=eng)
    stage_seeds(dtype, eng=eng)


if __name__ == "__main__":
    st = sys.argv[1]
    dt = sys.argv[sys.argv.index("--dtype") + 1] if "--dtype" in sys.argv else "bf16"
    {"smoke": stage_smoke, "natural": stage_natural, "rates": stage_rates, "profiles": stage_profiles,
     "seeds": stage_seeds, "batch_all": stage_batch_all, "remaining": stage_remaining}[st](dt)
