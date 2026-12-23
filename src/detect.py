"""Stage 1: detection (GPU).

Runs a YOLO detector over every frame of the clip once and caches the raw
boxes to a parquet file. No tracking here - that is stage 2, so changing a
tracking parameter never reruns this GPU pass.

Never falls back to the CPU silently: if CUDA is unavailable it raises.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from .cache import file_sig, is_fresh, mark

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "conf", "cls"]


def person_classes(cfg: dict[str, Any]) -> list[int]:
    """Detector classes tracked as people (older configs: one person_class)."""
    d = cfg["detect"]
    return [int(c) for c in d.get("person_classes", [d.get("person_class", 0)])]


def _require_cuda(device: int) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available to PyTorch. Stopping (no CPU fallback). "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}."
        )
    torch.cuda.set_device(device)


def run_detection(video_path: str, cfg: dict[str, Any], out_path: str,
                  force: bool = False, progress=None) -> pd.DataFrame:
    """Detect objects in every frame and cache them to `out_path` (parquet).

    Returns the detections as a DataFrame with columns DET_COLUMNS.
    """
    dcfg = cfg["detect"]
    device = cfg["device"]
    key = {"detect": dcfg, "device": device, "video": file_sig(video_path)}
    if not force and is_fresh(out_path, key):
        print(f"[detect] cache hit -> {out_path} (use --force to redo)")
        return pd.read_parquet(out_path)

    _require_cuda(device)

    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    LOGGER.setLevel("ERROR")  # quiet per-frame deprecation notices

    print(f"[detect] model={dcfg['model']} imgsz={dcfg['imgsz']} half={dcfg['half']}")
    model = YOLO(dcfg["model"])

    rows: list[tuple] = []
    class_conf = {int(k): float(v) for k, v in dcfg["class_conf"].items()}
    results = model.predict(
        source=video_path,
        imgsz=dcfg["imgsz"],
        half=dcfg["half"],
        conf=min(class_conf.values()),
        iou=dcfg["iou"],
        agnostic_nms=bool(dcfg.get("agnostic_nms", False)),
        classes=dcfg.get("classes"),
        max_det=dcfg.get("max_det", 300),
        device=device,
        stream=True,
        verbose=False,
    )

    from .video import probe
    n_total = probe(video_path).n_frames
    for frame_idx, res in enumerate(results):
        if progress is not None:
            progress(frame_idx + 1, n_total)
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            if c < class_conf.get(int(k), 1.0):
                continue
            rows.append((frame_idx, float(x1), float(y1), float(x2), float(y2),
                         float(c), int(k)))

    df = pd.DataFrame(rows, columns=DET_COLUMNS)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    n_frames = df["frame"].nunique() if len(df) else 0
    print(f"[detect] {len(df)} detections across {n_frames} frames -> {out_path}")
    return df
