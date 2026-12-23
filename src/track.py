"""Stage 2 (part): tracking on the CPU.

Runs BoT-SORT with camera-motion compensation over the cached detections
from stage 1, so the panning broadcast camera does not break tracks. Reads
the original frames only to drive motion compensation. Writes tracks.parquet.

Team assignment, ball-gap filling and event counting are later milestones.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .detect import person_classes
from .video import probe

TRACK_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "cls"]


class _Dets:
    """Minimal Results-like view the ultralytics tracker can consume."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, m) -> "_Dets":
        return _Dets(self.xyxy[m], self.conf[m], self.cls[m])


def _frames(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield t, frame
            t += 1
    finally:
        cap.release()


def _build_args(tcfg: dict[str, Any], fps: float) -> SimpleNamespace:
    track_buffer = max(1, int(round(tcfg["track_buffer_seconds"] * fps)))
    return SimpleNamespace(
        track_high_thresh=tcfg["track_high_thresh"],
        track_low_thresh=tcfg["track_low_thresh"],
        new_track_thresh=tcfg["new_track_thresh"],
        track_buffer=track_buffer,
        match_thresh=tcfg["match_thresh"],
        fuse_score=tcfg["fuse_score"],
        gmc_method=tcfg["gmc_method"],
        proximity_thresh=tcfg["proximity_thresh"],
        appearance_thresh=tcfg["appearance_thresh"],
        with_reid=tcfg["with_reid"],
        model="auto",
        device="cpu",
    )


def camera_warps(rel: np.ndarray, width: int, height: int) -> np.ndarray:
    """(n, 2, 3) affine previous frame -> this frame, fitted to the camera
    stage's homographies (rel[t]: t -> t-1) on a grid over the image. This
    is what BoT-SORT's own motion compensation would estimate, without
    reading the video a second time."""
    gx, gy = np.meshgrid(np.linspace(0, width, 9), np.linspace(0, height, 6))
    src = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]
    out = np.repeat(np.eye(2, 3)[None], len(rel), axis=0)
    for t in range(1, len(rel)):
        d = src @ np.linalg.inv(rel[t]).T
        d = d[:, :2] / d[:, 2:]
        out[t] = np.linalg.lstsq(src, d, rcond=None)[0].T
    return out


def run_tracking(video_path: str, detections: pd.DataFrame, cfg: dict[str, Any],
                 out_path: str, det_path: str, force: bool = False,
                 cam: dict | None = None, cam_path: str | None = None) -> pd.DataFrame:
    """Track cached detections and cache the result to `out_path` (parquet).

    `det_path` is the detections file, used only to key the cache. With
    gmc_method "camera", the camera stage's motion (`cam`) compensates the
    panning camera and the video is not read here at all.
    """
    tcfg = cfg["track"]
    use_cam = tcfg["gmc_method"] == "camera"
    if use_cam and cam is None:
        raise ValueError("track.gmc_method 'camera' needs the camera stage (calibration.enabled)")
    key = {"track": tcfg, "person_classes": person_classes(cfg),
           "detections": file_sig(det_path)}
    if use_cam:
        key["camera"] = file_sig(cam_path)
    if not force and is_fresh(out_path, key):
        print(f"[track] cache hit -> {out_path} (use --force to redo)")
        return pd.read_parquet(out_path)

    from ultralytics.trackers import BOTSORT

    info = probe(video_path)
    args = _build_args(tcfg, info.fps)
    if use_cam:
        args.gmc_method = "sparseOptFlow"     # replaced below; keeps the GMC hook active
    tracker = BOTSORT(args)

    people = detections[detections.cls.isin(person_classes(cfg))]
    by_frame = {f: g for f, g in people.groupby("frame")}
    n_frames = info.n_frames

    if use_cam:
        warps = camera_warps(cam["rel"], info.width, info.height)
        current = {"t": 0}
        tracker.gmc.apply = lambda img, dets=None: warps[current["t"]].copy()
        blank = np.zeros((1, 1, 3), np.uint8)
        frames = ((t, blank) for t in range(len(warps)))
    else:
        frames = _frames(video_path)

    rows: list[tuple] = []
    for frame_idx, frame in frames:
        if use_cam:
            current["t"] = frame_idx
        g = by_frame.get(frame_idx)
        if g is not None and len(g):
            dets = _Dets(g[["x1", "y1", "x2", "y2"]].to_numpy(),
                         g["conf"].to_numpy(), g["cls"].to_numpy())
        else:
            dets = _Dets(np.empty((0, 4)), np.empty((0,)), np.empty((0,)))
        out = tracker.update(dets, img=frame)
        for r in out:
            x1, y1, x2, y2, tid, score, cls = r[0], r[1], r[2], r[3], r[4], r[5], r[6]
            rows.append((frame_idx, int(tid), float(x1), float(y1),
                         float(x2), float(y2), float(score), int(cls)))

    df = pd.DataFrame(rows, columns=TRACK_COLUMNS)

    # Drop tracks shorter than min_track_seconds (converted from seconds).
    min_frames = max(1, int(round(tcfg["min_track_seconds"] * info.fps)))
    if len(df):
        counts = df.groupby("track_id")["frame"].transform("size")
        before = df["track_id"].nunique()
        df = df[counts >= min_frames].reset_index(drop=True)
        after = df["track_id"].nunique()
        print(f"[track] kept {after}/{before} tracks "
              f"(>= {min_frames} frames = {tcfg['min_track_seconds']}s)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    print(f"[track] {len(df)} track rows over {df['frame'].nunique() if len(df) else 0} "
          f"frames (of {n_frames}) -> {out_path}")
    return df
