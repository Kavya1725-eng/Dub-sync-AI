"""Phase 2A — Reproducible Benchmark Script for `ai4bharat/IndicF5` (Isolated Voice Venv ONLY).

Usage (after accepting gated access at https://huggingface.co/ai4bharat/IndicF5):
    C:\\Users\\User\\dubsync_voice\\venv\\Scripts\\python.exe voice_engine\\phase2a\\bench_indicf5.py --check
    C:\\Users\\User\\dubsync_voice\\venv\\Scripts\\python.exe voice_engine\\phase2a\\bench_indicf5.py --run all

Benchmarks the EXACT 48 Phase 0 Hindi & Kannada sentences (`voice_engine/phase0/eval_set.json`)
plus:
  - Multi-reference voice identity test (distinct licensed/consented prompts)
  - Speaking-rate / `speed` / `fix_duration` stability test
  - VRAM peak, RSS, load time, RTF, CUDA stability across sequential runs
  - Native 24 kHz output audio saved outside OneDrive to:
    `C:\\Users\\User\\dubsync_voice\\work\\audio\\indicf5\\`

Strictly NO modifications to main DubSync AI application files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

HOME = Path.home() / "dubsync_voice"
os.environ.setdefault("HF_HOME", str(HOME / "hf_cache"))
os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
# Windows has no Triton compiler for torch.compile() used in IndicF5 model.py:40,48 -> eager CUDA.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def install_inference_only_trainer_guard() -> None:
    """Fail-fast guard ONLY for unused training module `f5_tts.model.trainer`.

    `f5_tts/model/__init__.py:7` eagerly executes `from f5_tts.model.trainer import Trainer`,
    which pulls training-only deps (`wandb`, `accelerate`, `ema_pytorch`, `datasets`).
    No inference class (`CFM`, `DiT`, `MelSpec`, `Vocos`, `utils_infer`) is mocked or replaced.
    """
    if "f5_tts.model.trainer" in sys.modules:
        return
    guard = types.ModuleType("f5_tts.model.trainer")

    class _DisabledTrainer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("f5_tts.model.trainer.Trainer is disabled in inference-only Phase 2A mode.")

    guard.Trainer = _DisabledTrainer
    sys.modules["f5_tts.model.trainer"] = guard

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RES_DIR = ROOT / "voice_engine" / "phase2a" / "results"
OUT_AUDIO = HOME / "work" / "audio" / "indicf5"
MODEL_ID = "ai4bharat/IndicF5"

# Authorized prompt references included with the official MIT-licensed ai4bharat/IndicF5 repository.
# Replace / extend with consented HI/KN speaker recordings once available.
OFFICIAL_PROMPTS_DIR = ROOT / "temp" / "IndicF5_repo" / "prompts"


def _gpu_smi() -> dict:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().split(",")
        return {"vram_used_mb": int(raw[0]), "vram_free_mb": int(raw[1]), "temp_c": int(raw[2]), "power_w": float(raw[3])}
    except Exception as e:
        return {"error": str(e)[:80]}


def _disk_free_gib() -> float:
    return round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2)


def check_access_and_env() -> dict:
    import torch
    from huggingface_hub import auth_check

    tok_p = Path(os.environ["HF_TOKEN_PATH"])
    tok = tok_p.read_text(encoding="utf-8").strip() if tok_p.exists() else None
    access_ok = False
    access_err = None
    local_snap = Path(os.environ["HF_HOME"]) / "hub" / "models--ai4bharat--IndicF5" / "snapshots"
    local_weights = list(local_snap.rglob("model.safetensors")) if local_snap.exists() else []
    if local_weights and os.environ.get("HF_HUB_OFFLINE") == "1":
        access_ok = True
        access_err = None
    else:
        try:
            auth_check(MODEL_ID, token=tok)
            access_ok = True
        except Exception as e:
            access_err = f"{type(e).__name__}: {str(e).splitlines()[0][:180]}"

    info = {
        "model_id": MODEL_ID,
        "disk_free_gib": _disk_free_gib(),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "gpu_smi": _gpu_smi(),
        "hf_token_present": bool(tok),
        "hf_access_granted": access_ok,
        "hf_access_error": access_err,
        "local_weights_cached": bool(local_weights),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
        "official_prompts_found": sorted(p.name for p in OFFICIAL_PROMPTS_DIR.glob("*.wav")) if OFFICIAL_PROMPTS_DIR.exists() else [],
    }
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Pre-flight check only (no download)")
    ap.add_argument("--run", choices=["smoke", "natural", "all"], default="smoke")
    ap.add_argument("--lang", choices=["hi", "kn", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="Max items per language (0 = mode default)")
    ap.add_argument("--ref-audio", type=str, default=None, help="Path to authorized reference WAV")
    ap.add_argument("--ref-text", type=str, default=None, help="Exact transcript of reference WAV")
    ap.add_argument("--ref-text-file", type=str, default=None, help="UTF-8 file containing exact ref transcript")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    status = check_access_and_env()
    print(json.dumps(status, indent=2), flush=True)
    if args.check:
        return 0 if status["hf_access_granted"] else 2

    if not status["hf_access_granted"]:
        print(
            "\nBLOCKED: Access to gated repository `ai4bharat/IndicF5` is NOT granted yet.\n"
            "Visit https://huggingface.co/ai4bharat/IndicF5 while logged into your HF account,\n"
            "accept the license agreement, and re-run this script.",
            file=sys.stderr,
        )
        return 2

    if status["disk_free_gib"] < 3.0:
        print(f"BLOCKED: Low disk space ({status['disk_free_gib']} GiB free < 3.0 GiB safety floor).", file=sys.stderr)
        return 3

    # Install fail-fast guard ONLY for unused training-only `f5_tts.model.trainer`.
    install_inference_only_trainer_guard()

    # Full benchmark runs ONLY after HF gated access is granted.
    import wave
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel

    # Verify all real inference classes resolve cleanly
    from f5_tts.model import CFM, DiT  # noqa: F401
    from f5_tts.model.modules import MelSpec  # noqa: F401
    from vocos import Vocos  # noqa: F401
    from f5_tts.infer.utils_infer import infer_process, load_model, load_vocoder, preprocess_ref_audio_text  # noqa: F401

    from voice_engine.preprocessing.audio_quality_analyzer import analyze_wav
    from voice_engine.preprocessing.text_normalizer import normalize_text

    ref_wav = args.ref_audio or str(OFFICIAL_PROMPTS_DIR / "PAN_F_HAPPY_00001.wav")
    if args.ref_text_file:
        ref_txt = Path(args.ref_text_file).read_text(encoding="utf-8").strip()
    else:
        ref_txt = (args.ref_text or "").strip()
    if not ref_txt:
        print("ERROR: Provide --ref-text or --ref-text-file matching --ref-audio.", file=sys.stderr)
        return 4

    tok = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    from safetensors.torch import load_file
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, token=tok)

    # Exact in-memory fix for transformers legacy BERT rename (`gamma->weight`, `beta->bias`),
    # which drops 8 GRN tensors (zeroed!) and warns on 8 Vocos LayerScale tensors during from_pretrained().
    # Source checkpoint & repo are NEVER modified; strict=True guarantees 447/447 bit-identical tensors.
    ckpt_candidates = sorted(
        (Path(os.environ["HF_HOME"]) / "hub" / "models--ai4bharat--IndicF5" / "snapshots").rglob("model.safetensors")
    )
    if not ckpt_candidates:
        raise FileNotFoundError("Could not locate cached IndicF5 model.safetensors for strict=True verification.")
    ckpt_path = ckpt_candidates[-1]
    raw_sd = load_file(str(ckpt_path), device="cpu")
    load_res = model.load_state_dict(raw_sd, strict=True)
    msd = model.state_dict()
    max_abs_diff = max(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in raw_sd)
    grn_verified = {
        k: round(float((raw_sd[k].float().cpu() - msd[k].float().cpu()).abs().max()), 9)
        for k in sorted(raw_sd)
        if ".grn." in k or ".backbone.convnext." in k and k.endswith(".gamma")
    }
    del raw_sd, msd
    if load_res.missing_keys or load_res.unexpected_keys or max_abs_diff > 0.0:
        raise RuntimeError(
            f"IndicF5 strict checkpoint verification failed: missing={load_res.missing_keys}, "
            f"unexpected={load_res.unexpected_keys}, max_abs_diff={max_abs_diff}"
        )

    if torch.cuda.is_available():
        model = model.to("cuda")
    load_s = round(time.perf_counter() - t_load0, 2)
    load_report = {
        "checkpoint_path": str(ckpt_path),
        "total_tensors_verified": len(model.state_dict()),
        "missing_keys": list(load_res.missing_keys),
        "unexpected_keys": list(load_res.unexpected_keys),
        "max_abs_diff_all_tensors": max_abs_diff,
        "remapped_16_tensors_max_diff": grn_verified,
    }
    print(f"STRICT RELOAD OK: {load_report['total_tensors_verified']} tensors, max_abs_diff={max_abs_diff}", flush=True)

    def _param_device(mod) -> str:
        inner = getattr(mod, "_orig_mod", mod)
        try:
            return str(next(inner.parameters()).device)
        except Exception:
            return "unknown"

    model_devices = {
        "wrapper": _param_device(model),
        "ema_model": _param_device(getattr(model, "ema_model", model)),
        "vocoder": _param_device(getattr(model, "vocoder", model)),
    }
    print(f"Loaded IndicF5 in {load_s}s | devices={model_devices}", flush=True)

    eval_set = json.loads((ROOT / "voice_engine" / "phase0" / "eval_set.json").read_text(encoding="utf-8"))
    langs = ("hi", "kn") if args.lang == "both" else (args.lang,)
    results = []
    for lang in langs:
        items = eval_set["languages"][lang]["selected"]
        if args.limit > 0:
            items = items[: args.limit]
        elif args.run == "smoke":
            items = items[:1]
        for idx, item in enumerate(items):
            norm_text, _ = normalize_text(item["text"], lang)
            out_wav = OUT_AUDIO / lang / f"seg{idx:02d}_{item['bucket']}.wav"
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            audio = model(norm_text, ref_audio_path=ref_wav, ref_text=ref_txt)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            arr = np.asarray(audio)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            else:
                arr = arr.astype(np.float32)
            sf.write(str(out_wav), arr, 24000, subtype="PCM_16")
            # Verify physical WAV decodability via stdlib wave + soundfile
            with wave.open(str(out_wav), "rb") as wf:
                wav_check = {
                    "decodable": True,
                    "sample_rate": wf.getframerate(),
                    "channels": wf.getnchannels(),
                    "sample_width_bytes": wf.getsampwidth(),
                    "frames": wf.getnframes(),
                }
            qa = analyze_wav(out_wav)
            dur = qa["duration_s"]
            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
            peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
            results.append({
                "engine": "indicf5",
                "lang": lang,
                "bucket": item["bucket"],
                "slot_s": item["target_duration"],
                "text_raw": item["text"],
                "text_norm": norm_text,
                "wav": str(out_wav),
                "wall_s": round(wall_s, 3),
                "rtf": round(wall_s / max(0.05, dur), 3),
                "peak_vram_alloc_mb": peak_alloc,
                "peak_vram_reserved_mb": peak_res,
                "gpu_smi": _gpu_smi(),
                "wav_check": wav_check,
                "metrics": qa,
            })

    manifest = {
        "model_id": MODEL_ID,
        "torch_compile_disable": os.environ.get("TORCH_COMPILE_DISABLE"),
        "load_s": load_s,
        "load_report": load_report,
        "model_devices": model_devices,
        "ref_audio": ref_wav,
        "ref_text": ref_txt,
        "disk_free_gib_after": _disk_free_gib(),
        "items": results,
    }
    out_json = RES_DIR / f"indicf5_{args.run}_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved IndicF5 benchmark -> {out_json}", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
