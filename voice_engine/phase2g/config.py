"""Explicit, immutable configuration definitions for the isolated Phase 2G IndicF5 adapter.

Production output languages are Hindi ('hi') and Kannada ('kn') ONLY.
Punjabi ('pa') is explicitly forbidden and never accepted here.

Rejected Phase 2F configurations (C5 FP16 NaN overflow; C6/C7 batch=2 quality/leak regressions)
are explicitly blocked from selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from voice_engine.phase2g.exceptions import (
    UnsupportedConfigurationError,
    UnsupportedLanguageError,
)

# ---------------------------------------------------------------------------
# Paths & Checkpoint Identity (Verified during Phase 2A–2F & 2G Audit)
# ---------------------------------------------------------------------------
MODEL_ID = "ai4bharat/IndicF5"
CKPT_REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"
EXPECTED_CKPT_BYTES = 1_402_789_408
EXPECTED_CKPT_SHA256 = "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"
EXPECTED_TENSOR_COUNT = 447

DEFAULT_VOICE_HOME = Path.home() / "dubsync_voice"
DEFAULT_HF_CACHE = DEFAULT_VOICE_HOME / "hf_cache"
DEFAULT_HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"

# ---------------------------------------------------------------------------
# Supported Languages — Hindi & Kannada ONLY
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES: Tuple[str, ...] = ("hi", "kn")

# Canonical audio & generation constants (validated across Phases 2B–2F)
TARGET_SAMPLE_RATE = 24_000
TARGET_CHANNELS = 1
HOP_LENGTH = 256
TARGET_RMS_NORM = 0.1
DEFAULT_MIN_GEN_DURATION_S = 1.1
DEFAULT_TARGET_DBFS = -20.0
DEFAULT_CEILING_DBTP = -1.0
DEFAULT_PAUSE_BORROW_S = 0.50
DEFAULT_PAUSE_BORROW_TRIGGER_S = 0.05
DEFAULT_SEED = 20260412

# Thermal safety hard stop (never bypass!)
THERMAL_HARD_STOP_C = 85
THERMAL_COOL_TRIGGER_C = 72
THERMAL_COOL_TARGET_C = 58
THERMAL_MAX_WAIT_S = 45.0

# ---------------------------------------------------------------------------
# Approved Inference Configurations (C4 Primary, C3/C2 Fallbacks)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InferenceProfile:
    config_id: str
    quality_profile: str
    precision: str  # "bf16" | "fp32"
    nfe_step: int
    cfg_strength: float = 2.0
    sway_sampling_coef: float = -1.0
    use_ref_cache: bool = True
    vocoder_precision: str = "fp32"
    description: str = ""


APPROVED_PROFILES: Dict[str, InferenceProfile] = {
    "C4": InferenceProfile(
        config_id="C4_refcache_bf16_nfe16",
        quality_profile="balanced",
        precision="bf16",
        nfe_step=16,
        cfg_strength=2.0,
        sway_sampling_coef=-1.0,
        use_ref_cache=True,
        vocoder_precision="fp32",
        description="Primary Phase 2F recommended config: BF16 DiT autocast, FP32 Vocos, cached ref mel, NFE=16.",
    ),
    "C3": InferenceProfile(
        config_id="C3_refcache_bf16_nfe24",
        quality_profile="high",
        precision="bf16",
        nfe_step=24,
        cfg_strength=2.0,
        sway_sampling_coef=-1.0,
        use_ref_cache=True,
        vocoder_precision="fp32",
        description="Conservative fallback: BF16 DiT autocast, FP32 Vocos, cached ref mel, NFE=24.",
    ),
    "C2": InferenceProfile(
        config_id="C2_refcache_bf16_nfe32",
        quality_profile="max_quality",
        precision="bf16",
        nfe_step=32,
        cfg_strength=2.0,
        sway_sampling_coef=-1.0,
        use_ref_cache=True,
        vocoder_precision="fp32",
        description="Maximum-step BF16 fallback: BF16 DiT autocast, FP32 Vocos, cached ref mel, NFE=32.",
    ),
    "FP32_SAFE": InferenceProfile(
        config_id="C1_refcache_fp32_nfe32",
        quality_profile="fp32_safe",
        precision="fp32",
        nfe_step=32,
        cfg_strength=2.0,
        sway_sampling_coef=-1.0,
        use_ref_cache=True,
        vocoder_precision="fp32",
        description="Explicit FP32 fallback ONLY when caller requests it or authorizes BF16 fallback.",
    ),
}

# Alias map from friendly quality_profile names -> APPROVED_PROFILES keys
PROFILE_ALIASES: Dict[str, str] = {
    "balanced": "C4",
    "fast": "C4",
    "c4": "C4",
    "c4_refcache_bf16_nfe16": "C4",
    "high": "C3",
    "c3": "C3",
    "c3_refcache_bf16_nfe24": "C3",
    "max": "C2",
    "max_quality": "C2",
    "c2": "C2",
    "c2_refcache_bf16_nfe32": "C2",
    "fp32_safe": "FP32_SAFE",
    "c1": "FP32_SAFE",
    "c1_refcache_fp32_nfe32": "FP32_SAFE",
}

FORBIDDEN_CONFIG_TOKENS = {
    "c5", "c6", "c7", "fp16", "float16", "half", "batch2", "batched", "batched_b2"
}


def validate_language(language: str) -> str:
    """Strictly validate production language code: Hindi ('hi') and Kannada ('kn') ONLY."""
    if not isinstance(language, str):
        raise UnsupportedLanguageError(f"Language must be a string, got {type(language).__name__}.")
    code = language.strip().lower()
    if code not in SUPPORTED_LANGUAGES:
        raise UnsupportedLanguageError(
            f"Unsupported language '{language}'. Production adapter accepts ONLY Hindi ('hi') and Kannada ('kn')."
        )
    return code


def resolve_profile(
    quality_profile: str = "balanced",
    *,
    bf16_supported: bool = True,
    allow_fp32_fallback: bool = False,
) -> Tuple[InferenceProfile, bool]:
    """Resolve an explicit quality profile to an approved InferenceProfile.

    Returns (profile, fallback_used).
    - Explicitly rejects forbidden C5 (FP16) and C6/C7 (batch=2) configurations.
    - NEVER silently switches precision: if BF16 is unsupported and
      `allow_fp32_fallback=False`, raises UnsupportedConfigurationError.
    """
    if not isinstance(quality_profile, str) or not quality_profile.strip():
        raise UnsupportedConfigurationError("quality_profile must be a non-empty string.")
    key = quality_profile.strip().lower()
    if key in FORBIDDEN_CONFIG_TOKENS or any(tok in key for tok in ("fp16", "float16", "batched_b2", "c5_", "c6_", "c7_")):
        raise UnsupportedConfigurationError(
            f"Configuration '{quality_profile}' is explicitly forbidden (C5 FP16 causes NaN/Inf; C6/C7 batch=2 degrades quality/identity)."
        )
    if key not in PROFILE_ALIASES:
        raise UnsupportedConfigurationError(
            f"Unknown quality_profile '{quality_profile}'. Approved values: balanced (C4), high (C3), max_quality (C2), fp32_safe (C1)."
        )
    prof = APPROVED_PROFILES[PROFILE_ALIASES[key]]
    if prof.precision == "bf16" and not bf16_supported:
        if not allow_fp32_fallback:
            raise UnsupportedConfigurationError(
                f"Profile '{prof.config_id}' requires CUDA BF16, which is unsupported on this device. "
                "Set allow_fp32_fallback=True explicitly or select quality_profile='fp32_safe'."
            )
        return APPROVED_PROFILES["FP32_SAFE"], True
    return prof, False
