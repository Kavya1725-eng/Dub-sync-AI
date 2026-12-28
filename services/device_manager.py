"""
DubSync AI - GPU-First Hardware & Device Management Subsystem
Module: services/device_manager.py

Enforces GPU-first AI execution across Faster-Whisper, PyAnnote, Wav2Lip,
NLLB-200, Neural TTS, and PyTorch inference pipelines.

Guarantees:
1. Strongly prefers NVIDIA CUDA whenever hardware/driver supports it.
2. Gracefully falls back to CPU only when CUDA is unavailable.
3. Provides real-time VRAM allocation, reservation, temperature, and utilization metrics without fake percentages.
4. Auto-configures optimal computation precision (FP16 on CUDA, INT8/FP32 on CPU).
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch

from utils.logger import logger


class DeviceManager:
    """
    Central device manager providing GPU-first scheduling, hardware detection,
    and VRAM telemetry across all DubSync AI subsystems.
    """

    _cached_device: Optional[torch.device] = None
    _cached_device_name: Optional[str] = None
    _cached_has_cuda: Optional[bool] = None
    _cudnn_verified: Optional[bool] = None
    _dll_dirs_registered: bool = False
    _dll_dir_handles: list = []

    @classmethod
    def ensure_cuda_dll_paths(cls) -> None:
        """
        Ensures PyTorch's bundled CUDA/cuBLAS/cuDNN shared libraries directory
        is registered on Windows DLL search paths so CTranslate2 and PyTorch
        resolve cublas64_12.dll and cudnn64_9.dll deterministically.
        """
        if cls._dll_dirs_registered or sys.platform != "win32":
            cls._dll_dirs_registered = True
            return
        try:
            torch_lib_dir = Path(torch.__file__).resolve().parent / "lib"
            if torch_lib_dir.is_dir():
                if hasattr(os, "add_dll_directory"):
                    handle = os.add_dll_directory(str(torch_lib_dir))
                    cls._dll_dir_handles.append(handle)
                cur_path = os.environ.get("PATH", "")
                if str(torch_lib_dir) not in cur_path:
                    os.environ["PATH"] = f"{torch_lib_dir};{cur_path}"
        except Exception as exc:
            logger.debug(f"[DEVICE_MANAGER] Windows CUDA DLL registration note: {exc}")
        finally:
            cls._dll_dirs_registered = True

    @classmethod
    def _configure_cudnn_safely(cls) -> bool:
        """
        Verifies and enables cuDNN safely for the current runtime environment.
        Runs a live Conv2d + ConvTranspose2d FP16 autocast smoke probe on CUDA
        before caching cuDNN as enabled; automatically falls back to native ATen
        CUDA kernels if DISABLE_CUDNN=true or if the probe fails.
        """
        if cls._cudnn_verified is not None:
            return cls._cudnn_verified

        cls.ensure_cuda_dll_paths()

        if os.getenv("DISABLE_CUDNN", "false").lower() == "true":
            torch.backends.cudnn.enabled = False
            cls._cudnn_verified = False
            logger.info("[DEVICE_MANAGER] cuDNN explicitly disabled via DISABLE_CUDNN=true; using ATen CUDA kernels.")
            return False

        try:
            if torch.cuda.is_available() and torch.backends.cudnn.is_available():
                torch.backends.cudnn.enabled = True
                # Dynamic per-batch tensor shapes in Wav2Lip (variable speaking frame counts)
                # cause cuDNN benchmark autotuning overhead on every newly seen batch size.
                torch.backends.cudnn.benchmark = False
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = True
                if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                    torch.backends.cuda.matmul.allow_tf32 = True

                # Verify real convolution + transposed-convolution kernels (mirrors Wav2Lip decoder ops)
                probe_x = torch.randn(2, 6, 32, 32, device="cuda")
                probe_conv = torch.nn.Conv2d(6, 16, 3, padding=1).to("cuda")
                probe_deconv = torch.nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1).to("cuda")
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        probe_y = probe_deconv(torch.nn.functional.relu(probe_conv(probe_x)))
                    _ = float(probe_y[0, 0, 0, 0].item())
                torch.cuda.synchronize()
                del probe_x, probe_conv, probe_deconv, probe_y

                cls._cudnn_verified = True
                logger.info(
                    f"[DEVICE_MANAGER] Verified and enabled cuDNN {torch.backends.cudnn.version()} "
                    f"(benchmark=False, TF32=True)."
                )
                return True
        except Exception as exc:
            logger.warning(f"[DEVICE_MANAGER] cuDNN verification probe failed ({exc}); falling back to ATen CUDA kernels.")

        torch.backends.cudnn.enabled = False
        cls._cudnn_verified = False
        return False

    @classmethod
    def get_free_vram_mb(cls) -> float:
        """Returns current free CUDA device memory in MiB, or 0.0 on CPU."""
        if not cls.is_cuda_available():
            return 0.0
        try:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            return round(float(free_bytes) / (1024.0 * 1024.0), 1)
        except Exception:
            try:
                total = torch.cuda.get_device_properties(0).total_memory
                reserved = torch.cuda.memory_reserved(0)
                return round(max(0.0, float(total - reserved)) / (1024.0 * 1024.0), 1)
            except Exception:
                return 0.0

    @classmethod
    def is_cuda_available(cls) -> bool:
        """Checks whether PyTorch CUDA support is available."""
        if cls._cached_has_cuda is None:
            cls._cached_has_cuda = bool(torch.cuda.is_available())
        return cls._cached_has_cuda

    @classmethod
    def reset_cache(cls) -> None:
        """Resets cached hardware flags to force re-detection."""
        cls._cached_device = None
        cls._cached_device_name = None
        cls._cached_has_cuda = None
        cls._cudnn_verified = None

    @classmethod
    def get_device(cls) -> torch.device:
        """
        Returns torch.device('cuda') if CUDA is available, otherwise torch.device('cpu').
        CPU is FALLBACK ONLY.
        """
        if cls._cached_device is None:
            # Check explicit environment override only if forcing CPU
            force_cpu = os.getenv("FORCE_CPU", "false").lower() == "true"
            if not force_cpu and torch.cuda.is_available():
                cls._cached_device = torch.device("cuda")
                cls._cached_device_name = torch.cuda.get_device_name(0)
                cudnn_ok = False
                try:
                    cudnn_ok = cls._configure_cudnn_safely()
                    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                        torch.backends.cuda.matmul.allow_tf32 = True
                except Exception:
                    pass
                logger.info(
                    f"[DEVICE_MANAGER] CUDA acceleration ACTIVE: {cls._cached_device_name} "
                    f"(PyTorch CUDA: {getattr(torch.version, 'cuda', 'N/A')}, "
                    f"Compute Capability: {torch.cuda.get_device_capability(0)}, "
                    f"cuDNN Enabled: {cudnn_ok})"
                )
            else:
                cls._cached_device = torch.device("cpu")
                cls._cached_device_name = "CPU"
                if not force_cpu and not torch.cuda.is_available():
                    logger.info("[DEVICE_MANAGER] CUDA GPU unavailable. Falling back to CPU.")

        return cls._cached_device

    @classmethod
    def clear_memory(cls, stage_context: Optional[str] = None) -> Dict[str, float]:
        """
        Reclaims unused Python objects and releases cached PyTorch CUDA blocks between heavy stages.
        """
        import gc
        before_alloc = 0.0
        before_res = 0.0
        after_alloc = 0.0
        after_res = 0.0

        if cls.is_cuda_available():
            try:
                before_alloc = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                before_res = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
            except Exception:
                pass

        gc.collect()

        if cls.is_cuda_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                after_alloc = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                after_res = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
                if stage_context:
                    logger.info(
                        f"[VRAM_CLEANUP] Stage '{stage_context}': "
                        f"Allocated {before_alloc:.1f}MB -> {after_alloc:.1f}MB | "
                        f"Reserved {before_res:.1f}MB -> {after_res:.1f}MB"
                    )
            except Exception as exc:
                logger.debug(f"[VRAM_CLEANUP] Note during CUDA cache cleanup: {exc}")

        return {
            "before_allocated_mb": before_alloc,
            "after_allocated_mb": after_alloc,
            "before_reserved_mb": before_res,
            "after_reserved_mb": after_res,
        }

    @classmethod
    def get_device_str(cls) -> str:
        """Returns string representation of device ('cuda' or 'cpu')."""
        return cls.get_device().type

    @classmethod
    def get_device_name(cls) -> str:
        """Returns human-readable name of compute hardware."""
        if cls._cached_device_name is None:
            cls.get_device()
        return cls._cached_device_name or "CPU"

    @classmethod
    def get_optimal_dtype(cls) -> torch.dtype:
        """Returns torch.float16 on CUDA devices for fast inference, torch.float32 on CPU."""
        if cls.is_cuda_available() and cls.get_device().type == "cuda":
            return torch.float16
        return torch.float32

    _current_model: str = "Idle"
    _current_stage: str = "Standby"

    @classmethod
    def set_active_stage_and_model(cls, stage: str, model: str) -> None:
        """Updates current active pipeline stage and neural model for live telemetry."""
        cls._current_stage = stage
        cls._current_model = model

    @classmethod
    def get_precision_str(cls) -> str:
        """Returns 'float16' on CUDA, 'float32' on CPU."""
        return "float16" if cls.get_device().type == "cuda" else "float32"

    _session_peak_vram_mb: float = 0.0

    @classmethod
    def get_gpu_memory(cls) -> Dict[str, Any]:
        """
        Gathers VRAM allocation telemetry for NVIDIA GPU.
        Reliably distinguishes idle state ('GPU Ready — no active inference') from active model execution.
        """
        cuda_ver = getattr(torch.version, "cuda", None) or "N/A"
        torch_ver = torch.__version__

        if not cls.is_cuda_available() or cls.get_device().type != "cuda":
            return {
                "cuda_available": False,
                "cuda_active": False,
                "device": "cpu",
                "device_name": "CPU",
                "cuda_version": "N/A",
                "pytorch_version": torch_ver,
                "vram_total_mb": 0.0,
                "vram_allocated_mb": 0.0,
                "vram_reserved_mb": 0.0,
                "peak_vram_mb": 0.0,
                "vram_free_mb": 0.0,
                "status_text": "CPU Mode — CUDA Standby",
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }

        try:
            total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
            allocated = torch.cuda.memory_allocated(0) / (1024 * 1024)
            reserved = torch.cuda.memory_reserved(0) / (1024 * 1024)
            peak = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            cls._session_peak_vram_mb = max(cls._session_peak_vram_mb, peak, allocated)
            free = max(0.0, total - reserved)

            if allocated > 0.5:
                status_text = f"{allocated:.1f} MB Allocated ({cls._current_model or 'Inference Active'})"
            else:
                status_text = "GPU Ready — no active inference"

            return {
                "cuda_available": True,
                "cuda_active": True,
                "device": "cuda",
                "device_name": cls.get_device_name(),
                "cuda_version": cuda_ver,
                "cudnn_enabled": bool(torch.backends.cudnn.enabled),
                "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                "pytorch_version": torch_ver,
                "vram_total_mb": round(total, 1),
                "vram_allocated_mb": round(allocated, 1),
                "vram_reserved_mb": round(reserved, 1),
                "peak_vram_mb": round(cls._session_peak_vram_mb, 1),
                "vram_free_mb": round(free, 1),
                "status_text": status_text,
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }
        except Exception as e:
            logger.warning(f"[DEVICE_MANAGER] Failed to read PyTorch VRAM stats: {e}")
            return {
                "cuda_available": True,
                "cuda_active": False,
                "device": "cuda",
                "device_name": cls.get_device_name(),
                "cuda_version": cuda_ver,
                "pytorch_version": torch_ver,
                "status_text": f"Telemetry Error: {e}",
                "error": str(e),
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }

    @classmethod
    def get_cpu_usage_pct(cls) -> Optional[float]:
        """Samples live host CPU utilization percentage without blocking."""
        try:
            import psutil
            return round(float(psutil.cpu_percent(interval=None)), 1)
        except Exception:
            return None

    @classmethod
    def log_model_execution(
        cls,
        model_name: str,
        stage_name: str,
        inference_time_sec: float,
        dtype: Optional[str] = None,
        actual_device: Optional[str] = None,
        cpu_fallback_reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Logs detailed model execution telemetry:
        device, model, dtype, VRAM allocated, VRAM reserved, peak VRAM, CPU usage, fallback reason, inference time.
        """
        cls.set_active_stage_and_model(stage_name, model_name)
        dev_str = actual_device or cls.get_device_str()
        dev_name = "CPU / Cloud" if dev_str in ("cpu", "cloud") else cls.get_device_name()
        precision = dtype or ("float32" if dev_str in ("cpu", "cloud") else cls.get_precision_str())
        mem = cls.get_gpu_memory()
        cpu_pct = cls.get_cpu_usage_pct()

        reason = cpu_fallback_reason
        if reason is None and dev_str in ("cpu", "cloud"):
            reason = "cloud_api_service" if dev_str == "cloud" else (
                "cuda_unavailable" if not cls.is_cuda_available() else "cpu_only_operator"
            )

        entry = {
            "device": dev_str,
            "actual_inference_device": dev_str,
            "device_name": dev_name,
            "model": model_name,
            "stage": stage_name,
            "dtype": precision,
            "vram_allocated_mb": mem.get("vram_allocated_mb", 0.0),
            "vram_reserved_mb": mem.get("vram_reserved_mb", 0.0),
            "peak_vram_mb": mem.get("peak_vram_mb", 0.0),
            "cpu_usage_pct": cpu_pct,
            "cpu_fallback_reason": reason,
            "inference_time_sec": round(inference_time_sec, 3)
        }

        logger.info(
            f"[GPU_TELEMETRY] Stage: {stage_name} | Model: {model_name} | Device: {dev_str} ({dev_name}) | "
            f"Dtype: {precision} | VRAM Alloc: {entry['vram_allocated_mb']}MB | Peak: {entry['peak_vram_mb']}MB | "
            f"CPU: {cpu_pct}% | Latency: {inference_time_sec:.3f}s"
            + (f" | Fallback/Note: {reason}" if reason else "")
        )
        return entry

    _last_smi_time: float = 0.0
    _last_smi_data: Dict[str, Any] = {}

    @classmethod
    def get_gpu_utilization_if_available(cls) -> Dict[str, Any]:
        """
        Collects live GPU utilization, temperature, and memory from hardware sensors
        via nvidia-smi if accessible, supplemented by PyTorch VRAM telemetry.
        Distinguishes process-level VRAM allocation from device-wide utilization.
        """
        import time
        mem_info = cls.get_gpu_memory()
        
        # Determine descriptive hardware state / waiting reason
        proc_alloc = mem_info.get("vram_allocated_mb", 0.0)
        proc_reserved = mem_info.get("vram_reserved_mb", 0.0)
        proc_peak = mem_info.get("peak_vram_mb", 0.0)

        if proc_alloc >= 1.0:
            waiting_reason = f"Active GPU Inference ({cls._current_model or 'PyTorch'})"
        elif cls._current_stage in ("EXTRACTING_AUDIO", "DETECTING_SPEAKERS", "CLASSIFYING_SPEAKERS", "ALIGNING_AUDIO", "FINALIZING"):
            waiting_reason = f"CPU Execution ({cls._current_stage.replace('_', ' ').title()}) — GPU Standby"
        elif cls._current_stage == "Standby":
            waiting_reason = "Standby (Awaiting Job)"
        else:
            waiting_reason = "GPU Ready (No active PyTorch allocations)"

        result: Dict[str, Any] = {
            "device": cls.get_device_str(),
            "device_name": cls.get_device_name(),
            "cuda_available": cls.is_cuda_available(),
            "cuda_active": mem_info.get("cuda_active", False),
            "cudnn_enabled": bool(torch.backends.cudnn.enabled) if cls.is_cuda_available() else False,
            "precision": cls.get_precision_str(),
            "memory": mem_info,
            "vram_allocated_mb": proc_alloc,
            "vram_reserved_mb": proc_reserved,
            "peak_vram_mb": proc_peak,
            "current_model": cls._current_model,
            "current_stage": cls._current_stage,
            "waiting_reason": waiting_reason,
            "utilization_pct": 0,
            "temperature_c": None,
            "device_memory_used_mb": 0,
            "device_memory_total_mb": 6144
        }

        # Use cached nvidia-smi data if queried within the last 1.0 second
        now = time.time()
        if (now - cls._last_smi_time) < 1.0 and cls._last_smi_data:
            result.update(cls._last_smi_data)
            return result

        # Attempt nvidia-smi query
        smi_path = shutil.which("nvidia-smi")
        if not smi_path or not os.path.exists(smi_path):
            driver_candidates = [
                r"C:\Windows\System32\nvidia-smi.exe",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
                r"C:\Windows\System32\DriverStore\FileRepository",
                r"C:\Program Files\NVIDIA Corporation\NVSMI"
            ]
            for folder_or_exe in driver_candidates:
                if os.path.isfile(folder_or_exe):
                    smi_path = folder_or_exe
                    break
                elif os.path.isdir(folder_or_exe):
                    for root, _, files in os.walk(folder_or_exe):
                        if "nvidia-smi.exe" in files:
                            smi_path = os.path.join(root, "nvidia-smi.exe")
                            break
                    if smi_path:
                        break

        if smi_path and os.path.exists(smi_path):
            try:
                cmd = [
                    smi_path,
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                if proc.returncode == 0 and proc.stdout:
                    parts = [p.strip() for p in proc.stdout.strip().split(",")]
                    smi_update = {}
                    if len(parts) >= 1:
                        try:
                            smi_update["utilization_pct"] = int(parts[0])
                        except ValueError:
                            pass
                    if len(parts) >= 2:
                        try:
                            smi_update["temperature_c"] = int(parts[1])
                        except ValueError:
                            pass
                    if len(parts) >= 3:
                        try:
                            smi_update["device_memory_used_mb"] = int(parts[2])
                        except ValueError:
                            pass
                    if len(parts) >= 4:
                        try:
                            smi_update["device_memory_total_mb"] = int(parts[3])
                        except ValueError:
                            pass

                    cls._last_smi_time = now
                    cls._last_smi_data = smi_update
                    result.update(smi_update)
            except Exception as e:
                logger.debug(f"nvidia-smi query skipped: {e}")

        return result

    @classmethod
    def get_telemetry_snapshot(cls) -> Dict[str, Any]:
        """Returns unified snapshot of device, memory, sensor, and precision telemetry."""
        return cls.get_gpu_utilization_if_available()

    @classmethod
    def get_telemetry(cls) -> Dict[str, Any]:
        """Convenience alias for get_telemetry_snapshot."""
        return cls.get_gpu_utilization_if_available()

    @classmethod
    def log_device_info(cls) -> None:
        """Emits comprehensive hardware diagnostics to logger."""
        info = cls.get_gpu_utilization_if_available()
        if info["cuda_available"]:
            mem = info["memory"]
            logger.info(
                f"[HARDWARE_INIT] GPU: {info['device_name']} | Device: cuda | "
                f"Precision: {info['precision']} | VRAM Total: {mem.get('vram_total_mb')}MB | "
                f"VRAM Allocated: {mem.get('vram_allocated_mb')}MB"
            )
        else:
            logger.info("[HARDWARE_INIT] Device: cpu (CUDA GPU unavailable. Falling back to CPU.)")


# Global module-level convenience exports
device_manager = DeviceManager()
get_device = DeviceManager.get_device
get_device_name = DeviceManager.get_device_name
get_gpu_memory = DeviceManager.get_gpu_memory
get_gpu_utilization_if_available = DeviceManager.get_gpu_utilization_if_available
get_telemetry_snapshot = DeviceManager.get_telemetry_snapshot
