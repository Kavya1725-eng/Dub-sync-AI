"""
DubSync AI - Real GPU VRAM & Neural Throughput Instrumenter
Script: scripts/measure_actual_gpu_vram.py

Instruments real PyTorch CUDA execution on NVIDIA RTX 3050 Laptop GPU:
1. Measures torch.cuda.memory_allocated(), memory_reserved(), max_memory_allocated(), max_memory_reserved().
2. Measures actual forward-pass batch inference time and FPS.
3. Validates CUDA device name, PyTorch version, compute capability.
"""

import os
import sys
import time
import json
from pathlib import Path
import torch
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure UTF-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from services.lipsync_service import LipSyncService, compute_wav2lip_mel


def measure_gpu_vram_and_throughput():
    print("=" * 70)
    print("DUBSYNC AI — REAL RTX 3050 GPU HARDWARE & VRAM INSTRUMENTATION")
    print("=" * 70)

    cuda_available = torch.cuda.is_available()
    device_str = "cuda" if cuda_available else "cpu"
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    cuda_ver = torch.version.cuda if cuda_available else "N/A"
    compute_cap = torch.cuda.get_device_capability(0) if cuda_available else (0, 0)

    print(f"CUDA Available      : {cuda_available}")
    print(f"Active Device       : {device_name} (CUDA {cuda_ver}, Compute Capability: {compute_cap})")

    if not cuda_available:
        print("ERROR: CUDA GPU is not available.")
        sys.exit(1)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 1. Baseline Memory
    baseline_alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
    baseline_res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
    print(f"\n[Baseline GPU Memory]")
    print(f"  Allocated: {baseline_alloc_mb} MB | Reserved: {baseline_res_mb} MB")

    # 2. Model Loading
    ckpt_path = "models/checkpoints/Wav2Lip-SD-GAN.pt"
    if not os.path.exists(ckpt_path):
        ckpt_path = "models/checkpoints/Wav2Lip-SD-GAN.pth"

    t0_load = time.time()
    service = LipSyncService(checkpoint_path=ckpt_path, device="cuda", batch_size=16)
    t_load = round(time.time() - t0_load, 3)

    model_alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
    model_res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
    print(f"\n[Post-Model-Load Memory (Model Weight: {os.path.getsize(ckpt_path)/(1024*1024):.1f} MB)]")
    print(f"  Load Time: {t_load}s")
    print(f"  Allocated: {model_alloc_mb} MB | Reserved: {model_res_mb} MB")

    # 3. Real Neural Inference Forward Pass across 100 batches (1600 frames)
    batch_size = 16
    dummy_faces = torch.randn((batch_size, 6, 96, 96), dtype=torch.float32, device="cuda")
    dummy_mel = torch.randn((batch_size, 1, 80, 16), dtype=torch.float32, device="cuda")

    # Warmup
    for _ in range(5):
        with torch.inference_mode():
            _ = service.model(dummy_mel, dummy_faces)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    num_batches = 100
    t0_infer = time.time()

    for _ in range(num_batches):
        with torch.inference_mode():
            _ = service.model(dummy_mel, dummy_faces)

    torch.cuda.synchronize()
    t_infer = time.time() - t0_infer

    total_frames = num_batches * batch_size
    fps = round(total_frames / t_infer, 1)
    ms_per_frame = round((t_infer / total_frames) * 1000.0, 2)
    ms_per_batch = round((t_infer / num_batches) * 1000.0, 2)

    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
    current_alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
    current_res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)

    print(f"\n[Active Neural Inference Benchmarks ({total_frames} frames / {num_batches} batches)]")
    print(f"  Total Inference Time   : {t_infer:.3f} s")
    print(f"  Inference Throughput   : {fps} FPS ({ms_per_frame} ms/frame, {ms_per_batch} ms/batch of {batch_size})")
    print(f"  Peak Memory Allocated  : {peak_alloc_mb} MB (Active tensor allocations)")
    print(f"  Peak Memory Reserved   : {peak_res_mb} MB (Total CUDA memory pooled by PyTorch allocator)")
    print(f"  Current Memory Allocated: {current_alloc_mb} MB")
    print(f"  Current Memory Reserved : {current_res_mb} MB")

    results = {
        "device_name": device_name,
        "cuda_version": cuda_ver,
        "compute_capability": f"{compute_cap[0]}.{compute_cap[1]}",
        "checkpoint": ckpt_path,
        "model_file_size_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "model_load_time_seconds": t_load,
        "batch_size": batch_size,
        "total_frames_tested": total_frames,
        "inference_fps": fps,
        "ms_per_frame": ms_per_frame,
        "ms_per_batch": ms_per_batch,
        "memory_metrics": {
            "baseline_allocated_mb": baseline_alloc_mb,
            "baseline_reserved_mb": baseline_res_mb,
            "post_load_allocated_mb": model_alloc_mb,
            "post_load_reserved_mb": model_res_mb,
            "peak_memory_allocated_mb": peak_alloc_mb,
            "peak_memory_reserved_mb": peak_res_mb,
            "current_memory_allocated_mb": current_alloc_mb,
            "current_memory_reserved_mb": current_res_mb
        }
    }

    out_json = Path("reports/section4b_gpu_telemetry.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved GPU Telemetry -> {out_json}")
    print("=" * 70)


if __name__ == "__main__":
    measure_gpu_vram_and_throughput()
