"""GPU benchmark for footall-analytics.

Prints the GPU name and free memory, then measures a small YOLO model at
1280 px in FP16. Warms up first, then reports average ms per frame and peak
GPU memory.

Usage:
    python tools/benchmark.py
    python tools/benchmark.py --model yolo11n.pt --imgsz 1280 --iters 50

This script never falls back to the CPU silently: if CUDA is not available it
stops with a non-zero exit code and explains why.
"""

from __future__ import annotations

import argparse
import sys
import time


def human_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 ** 2):.0f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO FP16 GPU benchmark")
    parser.add_argument("--model", default="yolo11n.pt",
                        help="Small Ultralytics YOLO model (default: yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference size (px)")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up iterations")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations")
    args = parser.parse_args()

    import torch

    # --- CUDA gate: never run on CPU silently ---------------------------
    if not torch.cuda.is_available():
        print("CUDA is NOT available to PyTorch. Stopping (no CPU fallback).")
        print(f"  torch        : {torch.__version__}")
        print(f"  torch.cuda   : {torch.version.cuda}")
        print("Check your NVIDIA driver and that the CUDA build of torch is installed.")
        return 1

    device = 0
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device)
    free_before, total = torch.cuda.mem_get_info(device)

    print("=== GPU ===")
    print(f"  device       : {name}")
    print(f"  total memory : {human_mb(total)}")
    print(f"  free memory  : {human_mb(free_before)}")
    print(f"  torch        : {torch.__version__} (CUDA {torch.version.cuda})")

    # --- Load model -----------------------------------------------------
    import numpy as np
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    # Quiet ultralytics' per-call deprecation notices so the timing output
    # stays readable. FP16 is still requested via half=True below.
    LOGGER.setLevel("ERROR")

    print("\n=== Model ===")
    print(f"  model        : {args.model}")
    print(f"  imgsz        : {args.imgsz}")
    print(f"  precision    : FP16 (half=True)")

    model = YOLO(args.model)

    # A fixed random 1080p frame stands in for a real video frame.
    frame = np.random.randint(0, 256, size=(1080, 1920, 3), dtype=np.uint8)

    predict_kwargs = dict(
        imgsz=args.imgsz,
        half=True,
        device=device,
        verbose=False,
    )

    # --- Warm up --------------------------------------------------------
    print(f"\n=== Warm-up ({args.warmup} iters) ===")
    for _ in range(args.warmup):
        model.predict(frame, **predict_kwargs)
    torch.cuda.synchronize(device)

    # --- Timed run ------------------------------------------------------
    torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Timed ({args.iters} iters) ===")
    t0 = time.perf_counter()
    for _ in range(args.iters):
        model.predict(frame, **predict_kwargs)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()

    total_ms = (t1 - t0) * 1000.0
    avg_ms = total_ms / args.iters
    fps = 1000.0 / avg_ms if avg_ms > 0 else float("nan")

    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    free_after, _ = torch.cuda.mem_get_info(device)
    used_total = total - free_after

    print("\n=== Results (measured) ===")
    print(f"  avg per frame     : {avg_ms:.2f} ms  ({fps:.1f} fps)")
    print(f"  peak torch alloc  : {human_mb(peak_alloc)}")
    print(f"  peak torch reserved: {human_mb(peak_reserved)}")
    print(f"  GPU used (nvidia) : {human_mb(used_total)} of {human_mb(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
