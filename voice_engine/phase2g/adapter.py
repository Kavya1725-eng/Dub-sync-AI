"""Isolated, modular IndicF5 voice-engine adapter for DubSync AI (Phase 2G).

Key guarantees:
- Does NOT touch Flask, PostgreSQL, Parler-TTS, original recordings, or Phase 2A–2F results.
- Hindi ('hi') and Kannada ('kn') ONLY. Punjabi is strictly rejected.
- strict=True 447/447 safetensors reload with max_abs_diff == 0.0 + SHA-256 verification.
- Primary profile C4 (BF16 autocast strictly around ema_model.sample(), FP32 Vocos,
  cached CUDA reference mel, NFE=16, CFG=2.0, sway=-1.0). Fallbacks C3 (NFE=24), C2 (NFE=32).
- Never uses C5 (FP16 NaN overflow) or C6/C7 (batch=2 regressions).
- Hard GPU thermal stop at >= 85°C.
- Atomic PCM-16 WAV writing with full input/output audio safety validation.
"""

from __future__ import annotations

import gc
import hashlib
import os
import subprocess
import time
import types
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from voice_engine.phase2g.audio_validation import (
    normalize_and_limit_true_peak,
    validate_text_input,
    validate_waveform,
    write_wav_atomic,
)
from voice_engine.phase2g.config import (
    CKPT_REVISION,
    DEFAULT_CEILING_DBTP,
    DEFAULT_HF_CACHE,
    DEFAULT_HF_TOKEN_PATH,
    DEFAULT_MIN_GEN_DURATION_S,
    DEFAULT_SEED,
    DEFAULT_TARGET_DBFS,
    EXPECTED_CKPT_BYTES,
    EXPECTED_CKPT_SHA256,
    EXPECTED_TENSOR_COUNT,
    HOP_LENGTH,
    MODEL_ID,
    TARGET_RMS_NORM,
    TARGET_SAMPLE_RATE,
    THERMAL_COOL_TARGET_C,
    THERMAL_COOL_TRIGGER_C,
    THERMAL_HARD_STOP_C,
    THERMAL_MAX_WAIT_S,
    InferenceProfile,
    resolve_profile,
    validate_language,
)
from voice_engine.phase2g.duration_controller import (
    apply_safe_duration_fit,
    assess_kannada_density,
    compute_duration_frames,
)
from voice_engine.phase2g.exceptions import (
    AudioValidationError,
    CheckpointIntegrityError,
    ModelFilesMissingError,
    ThermalSafetyError,
)
from voice_engine.phase2g.speaker_manager import SpeakerManager
from voice_engine.preprocessing.silence_trimmer import trim_edge_silence
from voice_engine.preprocessing.text_normalizer import normalize_text


def _ensure_inference_env(hf_cache: Path = DEFAULT_HF_CACHE, token_path: Path = DEFAULT_HF_TOKEN_PATH) -> None:
    """Configure isolated HF cache & disable torch.compile without disturbing auth token path."""
    if token_path.exists():
        os.environ.setdefault("HF_TOKEN_PATH", str(token_path))
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if "f5_tts.model.trainer" not in __import__("sys").modules:
        tg = types.ModuleType("f5_tts.model.trainer")

        class _DisabledTrainer:
            def __init__(self, *a, **kw):
                raise RuntimeError("Trainer disabled in inference-only Phase 2G adapter.")

        tg.Trainer = _DisabledTrainer
        __import__("sys").modules["f5_tts.model.trainer"] = tg


def query_gpu_telemetry() -> Dict[str, Any]:
    """Query live GPU metrics via nvidia-smi and PyTorch CUDA allocator (safe if CPU-only)."""
    data: Dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "temp_c": None,
        "gpu_util_pct": None,
        "vram_used_mb": None,
        "vram_free_mb": None,
        "power_w": None,
        "torch_alloc_mb": None,
        "torch_reserved_mb": None,
        "torch_peak_alloc_mb": None,
        "torch_peak_reserved_mb": None,
    }
    if torch.cuda.is_available():
        data["torch_alloc_mb"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
        data["torch_reserved_mb"] = round(torch.cuda.memory_reserved() / 1024**2, 1)
        data["torch_peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        data["torch_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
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
        data["gpu_util_pct"] = int(raw[0].strip())
        data["vram_used_mb"] = int(raw[1].strip())
        data["vram_free_mb"] = int(raw[2].strip())
        data["temp_c"] = int(raw[3].strip())
        data["power_w"] = float(raw[4].strip())
    except Exception:
        pass
    return data


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IndicF5Adapter:
    """Isolated, reusable GPU adapter for `ai4bharat/IndicF5`."""

    def __init__(
        self,
        *,
        hf_cache: str | Path = DEFAULT_HF_CACHE,
        ckpt_revision: str = CKPT_REVISION,
        device: str = "cuda",
        verify_sha256: bool = True,
        allow_fp32_fallback: bool = False,
        thermal_hard_stop_c: int = THERMAL_HARD_STOP_C,
        seed: int = DEFAULT_SEED,
        auto_load: bool = False,
    ):
        self.hf_cache = Path(hf_cache)
        self.ckpt_revision = ckpt_revision
        self.device = device
        self.verify_sha256 = verify_sha256
        self.allow_fp32_fallback = allow_fp32_fallback
        self.thermal_hard_stop_c = int(thermal_hard_stop_c)
        self.seed = int(seed)

        self.model: Any = None
        self.loaded: bool = False
        self.model_load_s: Optional[float] = None
        self.ckpt_path: Path = (
            self.hf_cache / "hub" / "models--ai4bharat--IndicF5" / "snapshots" / self.ckpt_revision / "model.safetensors"
        )
        self.vocos_path: Path = self.hf_cache / "hub" / "models--charactr--vocos-mel-24khz"
        self.checkpoint_meta: Dict[str, Any] = {}
        self.thermal_aborted: bool = False
        self.call_count: int = 0
        self.speaker_manager = SpeakerManager(
            hop_length=HOP_LENGTH, target_sr=TARGET_SAMPLE_RATE, target_rms=TARGET_RMS_NORM
        )

        if auto_load:
            self.load()

    def verify_model_files(self) -> Dict[str, Any]:
        """Verify required IndicF5 checkpoint and Vocos cache files exist and match identity."""
        if not self.ckpt_path.exists():
            raise ModelFilesMissingError(f"IndicF5 checkpoint missing: {self.ckpt_path}")
        size = int(self.ckpt_path.stat().st_size)
        if size != EXPECTED_CKPT_BYTES:
            raise CheckpointIntegrityError(
                f"IndicF5 checkpoint size mismatch: got {size} bytes, expected {EXPECTED_CKPT_BYTES}."
            )
        if not self.vocos_path.exists():
            raise ModelFilesMissingError(f"Vocos cache directory missing: {self.vocos_path}")
        meta: Dict[str, Any] = {
            "model_id": MODEL_ID,
            "ckpt_revision": self.ckpt_revision,
            "ckpt_path": str(self.ckpt_path),
            "ckpt_size_bytes": size,
            "vocos_cache_exists": True,
        }
        if self.verify_sha256:
            sha = _sha256_file(self.ckpt_path)
            if sha != EXPECTED_CKPT_SHA256:
                raise CheckpointIntegrityError(
                    f"IndicF5 checkpoint SHA-256 mismatch: got {sha}, expected {EXPECTED_CKPT_SHA256}."
                )
            meta["ckpt_sha256"] = sha
            meta["sha256_verified"] = True
        else:
            meta["sha256_verified"] = False
        return meta

    def load(self) -> Dict[str, Any]:
        """Load model once with mandatory strict=True 447/447 safetensors reload verification."""
        if self.loaded and self.model is not None:
            return self.checkpoint_meta

        _ensure_inference_env(self.hf_cache)
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for IndicF5Adapter but torch.cuda.is_available() is False.")

        file_meta = self.verify_model_files()
        from safetensors.torch import load_file
        from transformers import AutoModel

        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
        sd = load_file(str(self.ckpt_path), device="cpu")
        if len(sd) != EXPECTED_TENSOR_COUNT:
            raise CheckpointIntegrityError(f"Expected {EXPECTED_TENSOR_COUNT} tensors in checkpoint, got {len(sd)}.")

        res = model.load_state_dict(sd, strict=True)
        if res.missing_keys or res.unexpected_keys:
            raise CheckpointIntegrityError(
                f"strict=True reload failed: missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}."
            )

        msd = model.state_dict()
        max_abs_diff = max(float((sd[k].float().cpu() - msd[k].float().cpu()).abs().max()) for k in sd)
        del sd, msd
        if max_abs_diff != 0.0:
            raise CheckpointIntegrityError(f"Checkpoint tensor mismatch after reload: max_abs_diff={max_abs_diff}.")

        model = model.to(self.device).eval()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

        self.model = model
        self.loaded = True
        self.model_load_s = round(time.perf_counter() - t0, 3)
        self.checkpoint_meta = {
            **file_meta,
            "tensor_count": EXPECTED_TENSOR_COUNT,
            "missing_keys": 0,
            "unexpected_keys": 0,
            "max_abs_diff": 0.0,
            "model_load_s": self.model_load_s,
            "device": self.device,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()) if self.device.startswith("cuda") else False,
        }
        return self.checkpoint_meta

    def _check_thermal_safety(self, *, stage: str, cool_if_warm: bool = False) -> Dict[str, Any]:
        smi = query_gpu_telemetry()
        temp = smi.get("temp_c")
        if temp is not None and temp >= self.thermal_hard_stop_c:
            self.thermal_aborted = True
            self._release_temp_cuda_memory()
            raise ThermalSafetyError(
                f"GPU thermal HARD STOP ({stage}): {temp}°C >= {self.thermal_hard_stop_c}°C. "
                "Inference aborted immediately; wait for cooling before retrying."
            )
        if cool_if_warm and temp is not None and temp >= THERMAL_COOL_TRIGGER_C:
            t0 = time.perf_counter()
            while temp is not None and temp > THERMAL_COOL_TARGET_C and (time.perf_counter() - t0) < THERMAL_MAX_WAIT_S:
                time.sleep(2.5)
                smi = query_gpu_telemetry()
                temp = smi.get("temp_c")
                if temp is not None and temp >= self.thermal_hard_stop_c:
                    self.thermal_aborted = True
                    self._release_temp_cuda_memory()
                    raise ThermalSafetyError(
                        f"GPU thermal HARD STOP during cooling ({stage}): {temp}°C >= {self.thermal_hard_stop_c}°C."
                    )
        return smi

    def _release_temp_cuda_memory(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _resolve_active_profile(self, quality_profile: str) -> tuple[InferenceProfile, bool]:
        bf16_ok = bool(torch.cuda.is_bf16_supported()) if self.device.startswith("cuda") else False
        return resolve_profile(
            quality_profile,
            bf16_supported=bf16_ok,
            allow_fp32_fallback=self.allow_fp32_fallback,
        )

    def generate_speech(
        self,
        text: str,
        language: str,
        speaker_id: str,
        reference_audio: str | Path,
        reference_text: str,
        output_path: str | Path,
        duration_target: Optional[float] = None,
        quality_profile: str = "balanced",
        *,
        normalize: bool = True,
        trim_silence: bool = False,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate Hindi or Kannada speech with strict validation, isolation, and safety."""
        t_total_0 = time.perf_counter()
        if self.thermal_aborted:
            raise ThermalSafetyError("Adapter is halted after a prior GPU thermal abort (>=85°C). Call reset_thermal_halt() after cooling.")

        # 1. Strict input validation BEFORE touching GPU
        lang = validate_language(language)
        clean_text = validate_text_input(text, field_name="text")
        if normalize:
            norm_text, norm_notes = normalize_text(clean_text, lang)
        else:
            norm_text, norm_notes = clean_text, []
        if duration_target is not None:
            if not isinstance(duration_target, (int, float)) or not np.isfinite(duration_target) or duration_target <= 0:
                raise AudioValidationError(f"Invalid duration_target: {duration_target!r} (must be positive finite seconds).")

        profile, fallback_used = self._resolve_active_profile(quality_profile)

        # 2. Ensure model loaded (reuses persistent instance)
        cold_load_happened = False
        if not self.loaded or self.model is None:
            self.load()
            cold_load_happened = True

        # 3. Thermal pre-check
        pre_smi = self._check_thermal_safety(stage="pre_inference", cool_if_warm=True)

        # 4. Strict speaker validation + cached CUDA reference mel
        ref_entry, ref_cache_hit, ref_build_ms = self.speaker_manager.get_or_build(
            self.model,
            speaker_id=speaker_id,
            reference_audio=reference_audio,
            reference_text=reference_text,
            device=self.device,
            use_cache=profile.use_ref_cache,
            strict_isolation=True,
        )

        # 5. Text + duration plan (with min_1.1s short-utterance floor)
        from f5_tts.model.utils import convert_char_to_pinyin

        t_txt_0 = time.perf_counter()
        txt_list = convert_char_to_pinyin([ref_entry.reference_text + norm_text])
        dur_plan = compute_duration_frames(
            ref_entry.ref_wav_frames,
            ref_entry.ref_dur_s,
            ref_entry.reference_text,
            norm_text,
            min_gen_s=DEFAULT_MIN_GEN_DURATION_S,
            sr=TARGET_SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        )
        txt_ms = round((time.perf_counter() - t_txt_0) * 1000.0, 2)

        kn_density = assess_kannada_density(norm_text, duration_target) if lang == "kn" else None

        # 6. Seed + DiT ODE inference (BF16 autocast strictly around ema_model.sample(); Vocos in FP32)
        run_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(run_seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(run_seed)
            torch.cuda.reset_peak_memory_stats()
        np.random.seed(run_seed)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t_dit_0 = time.perf_counter()
        with torch.inference_mode():
            if profile.precision == "bf16":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated, _ = self.model.ema_model.sample(
                        cond=ref_entry.mel_cuda,
                        text=txt_list,
                        duration=dur_plan.duration_frames,
                        steps=profile.nfe_step,
                        cfg_strength=profile.cfg_strength,
                        sway_sampling_coef=profile.sway_sampling_coef,
                    )
            else:
                generated, _ = self.model.ema_model.sample(
                    cond=ref_entry.mel_cuda,
                    text=txt_list,
                    duration=dur_plan.duration_frames,
                    steps=profile.nfe_step,
                    cfg_strength=profile.cfg_strength,
                    sway_sampling_coef=profile.sway_sampling_coef,
                )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dit_ms = round((time.perf_counter() - t_dit_0) * 1000.0, 2)

        # 7. FP32 Vocos decode
        t_voc_0 = time.perf_counter()
        with torch.inference_mode():
            gen_sl = generated.to(torch.float32)[:, ref_entry.ref_mel_frames :, :].permute(0, 2, 1)
            wav_t = self.model.vocoder.decode(gen_sl)
            if ref_entry.orig_rms < TARGET_RMS_NORM:
                wav_t = wav_t * (ref_entry.orig_rms / max(TARGET_RMS_NORM, 1e-9))
            raw_np = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
        del generated, gen_sl, wav_t
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        voc_ms = round((time.perf_counter() - t_voc_0) * 1000.0, 2)

        # 8. Post-call thermal safety check (hard abort immediately >= 85°C)
        post_smi = self._check_thermal_safety(stage="post_inference", cool_if_warm=False)

        # 9. Validate raw waveform (NaN/Inf, empty, SR, duration) BEFORE limiting & saving
        raw_val = validate_waveform(raw_np, TARGET_SAMPLE_RATE, expected_sr=TARGET_SAMPLE_RATE, expected_channels=1)

        # 10. RMS normalize + soft-knee true-peak limit at -1.0 dBTP
        lim_np, lim_meta = normalize_and_limit_true_peak(
            raw_np, target_dbfs=DEFAULT_TARGET_DBFS, ceiling_dbtp=DEFAULT_CEILING_DBTP
        )
        if trim_silence:
            lim_np, trim_rep = trim_edge_silence(lim_np, TARGET_SAMPLE_RATE)
            trim_meta = trim_rep.to_dict()
        else:
            trim_meta = None

        lim_val = validate_waveform(
            lim_np,
            TARGET_SAMPLE_RATE,
            expected_sr=TARGET_SAMPLE_RATE,
            expected_channels=1,
            ceiling_dbtp=DEFAULT_CEILING_DBTP,
        )

        # 11. Atomic write & file integrity verification
        out_p = Path(output_path)
        file_meta = write_wav_atomic(out_p, lim_np, TARGET_SAMPLE_RATE)

        # 12. Optional non-destructive duration fit + overflow reporting
        duration_fit_meta: Optional[Dict[str, Any]] = None
        if duration_target is not None:
            tmp_tr = out_p.with_suffix(".trim_tmp.wav")
            tmp_fit = out_p.with_suffix(".fit_tmp.wav")
            try:
                tx, _ = trim_edge_silence(lim_np, TARGET_SAMPLE_RATE)
                write_wav_atomic(tmp_tr, tx, TARGET_SAMPLE_RATE)
                _, duration_fit_meta = apply_safe_duration_fit(tmp_tr, tmp_fit, float(duration_target))
            finally:
                for tp in (tmp_tr, tmp_fit):
                    if tp.exists():
                        try:
                            tp.unlink()
                        except OSError:
                            pass

        self.call_count += 1
        total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)
        infer_s = round((dit_ms + voc_ms + txt_ms) / 1000.0, 4)
        dur_s = lim_val["duration_s"]

        return {
            "status": "OK",
            "output_path": file_meta["path"],
            "language": lang,
            "speaker_id": ref_entry.speaker_id,
            "config_requested": quality_profile,
            "config_selected": profile.config_id,
            "precision": profile.precision,
            "vocoder_precision": profile.vocoder_precision,
            "nfe_step": profile.nfe_step,
            "cfg_strength": profile.cfg_strength,
            "sway_sampling_coef": profile.sway_sampling_coef,
            "precision_fallback_used": fallback_used,
            "seed": run_seed,
            "cold_load_happened": cold_load_happened,
            "ref_cache_hit": ref_cache_hit,
            "ref_build_ms": ref_build_ms,
            "text_original": clean_text,
            "text_normalized": norm_text,
            "normalization_notes": norm_notes,
            "duration_plan": dur_plan.to_dict(),
            "kannada_density_advisory": kn_density,
            "duration_fit": duration_fit_meta,
            "timings": {
                "total_wall_ms": total_ms,
                "inference_s": infer_s,
                "txt_ms": txt_ms,
                "dit_ms": dit_ms,
                "vocos_ms": voc_ms,
                "isolated_tts_rtf": round(infer_s / max(0.05, dur_s), 4),
                "end_to_end_call_rtf": round((total_ms / 1000.0) / max(0.05, dur_s), 4),
            },
            "audio": {
                "file": file_meta,
                "raw_validation": raw_val,
                "limiter": lim_meta,
                "trimmed": trim_meta,
                "final_validation": lim_val,
            },
            "speaker_meta": ref_entry.public_metadata(),
            "gpu": {
                "pre": pre_smi,
                "post": post_smi,
                "thermal_hard_stop_c": self.thermal_hard_stop_c,
            },
            "limitations": {
                "kannada_asr_cer": "BLOCKED (no verified native Kannada ASR cached locally)",
                "male_voice_validation": "BLOCKED (no authorized male English reference available)",
            },
        }

    def reset_thermal_halt(self) -> None:
        """Clear thermal abort flag ONLY after verifying GPU cooled below trigger threshold."""
        smi = query_gpu_telemetry()
        temp = smi.get("temp_c")
        if temp is not None and temp >= THERMAL_COOL_TRIGGER_C:
            raise ThermalSafetyError(
                f"Cannot clear thermal halt: GPU still warm ({temp}°C >= {THERMAL_COOL_TRIGGER_C}°C)."
            )
        self.thermal_aborted = False

    def cleanup(self) -> Dict[str, Any]:
        """Release cached speaker mel tensors, unload model cleanly, and free CUDA cache."""
        invalidated = self.speaker_manager.clear()
        had_model = self.model is not None
        if self.model is not None:
            del self.model
            self.model = None
        self.loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return {
            "model_unloaded": had_model,
            "speakers_invalidated": invalidated,
            "gpu_after_cleanup": query_gpu_telemetry(),
        }


# ---------------------------------------------------------------------------
# Module-level clean API matching the Phase 2G specification
# ---------------------------------------------------------------------------
_DEFAULT_ADAPTER: Optional[IndicF5Adapter] = None


def get_default_adapter(**kwargs: Any) -> IndicF5Adapter:
    global _DEFAULT_ADAPTER
    if _DEFAULT_ADAPTER is None:
        _DEFAULT_ADAPTER = IndicF5Adapter(**kwargs)
    return _DEFAULT_ADAPTER


def shutdown_default_adapter() -> Dict[str, Any]:
    global _DEFAULT_ADAPTER
    if _DEFAULT_ADAPTER is None:
        return {"model_unloaded": False, "speakers_invalidated": 0}
    res = _DEFAULT_ADAPTER.cleanup()
    _DEFAULT_ADAPTER = None
    return res


def generate_speech(
    text: str,
    language: str,
    speaker_id: str,
    reference_audio: str | Path,
    reference_text: str,
    output_path: str | Path,
    duration_target: Optional[float] = None,
    quality_profile: str = "balanced",
) -> Dict[str, Any]:
    """Clean standalone Phase 2G interface backed by a reusable isolated IndicF5Adapter."""
    adapter = get_default_adapter()
    return adapter.generate_speech(
        text=text,
        language=language,
        speaker_id=speaker_id,
        reference_audio=reference_audio,
        reference_text=reference_text,
        output_path=output_path,
        duration_target=duration_target,
        quality_profile=quality_profile,
    )
