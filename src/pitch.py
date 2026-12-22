"""Pitch model, landmark detection (stage 1) and homography (stage 2).

Pitch coordinates are metres: x along the length from the left goal line
(0..105), y across the width from the y=0 touchline (0..68).

Landmark order matches the 32-keypoint layout of Roboflow's
football-field-detection dataset (roboflow/sports SoccerPitchConfiguration),
so model keypoint i is landmark i by default. Verify it against the
keypoint_index.jpg the training notebook exports; config `pitch.keypoint_map`
can remap it.
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .video import probe

# Standard markings (metres). Only length/width vary between grounds.
PENALTY_BOX_WIDTH = 40.32
PENALTY_BOX_DEPTH = 16.5
GOAL_BOX_WIDTH = 18.32
GOAL_BOX_DEPTH = 5.5
PENALTY_SPOT = 11.0
CIRCLE_R = 9.15

KP_COLUMNS = ["frame", "kp", "x", "y", "conf"]


def landmarks(length: float, width: float) -> list[tuple[str, float, float]]:
    """The 32 named landmarks (name, x_m, y_m) in model keypoint order."""
    L, W = length, width
    pbt, pbb = (W - PENALTY_BOX_WIDTH) / 2, (W + PENALTY_BOX_WIDTH) / 2
    gbt, gbb = (W - GOAL_BOX_WIDTH) / 2, (W + GOAL_BOX_WIDTH) / 2
    c = W / 2
    return [
        ("corner_top_left", 0, 0),
        ("left_goalline_pbox_top", 0, pbt),
        ("left_goalline_gbox_top", 0, gbt),
        ("left_goalline_gbox_bottom", 0, gbb),
        ("left_goalline_pbox_bottom", 0, pbb),
        ("corner_bottom_left", 0, W),
        ("left_gbox_corner_top", GOAL_BOX_DEPTH, gbt),
        ("left_gbox_corner_bottom", GOAL_BOX_DEPTH, gbb),
        ("left_penalty_spot", PENALTY_SPOT, c),
        ("left_pbox_corner_top", PENALTY_BOX_DEPTH, pbt),
        ("left_pbox_front_gbox_top", PENALTY_BOX_DEPTH, gbt),
        ("left_pbox_front_gbox_bottom", PENALTY_BOX_DEPTH, gbb),
        ("left_pbox_corner_bottom", PENALTY_BOX_DEPTH, pbb),
        ("halfway_top", L / 2, 0),
        ("halfway_circle_top", L / 2, c - CIRCLE_R),
        ("halfway_circle_bottom", L / 2, c + CIRCLE_R),
        ("halfway_bottom", L / 2, W),
        ("right_pbox_corner_top", L - PENALTY_BOX_DEPTH, pbt),
        ("right_pbox_front_gbox_top", L - PENALTY_BOX_DEPTH, gbt),
        ("right_pbox_front_gbox_bottom", L - PENALTY_BOX_DEPTH, gbb),
        ("right_pbox_corner_bottom", L - PENALTY_BOX_DEPTH, pbb),
        ("right_penalty_spot", L - PENALTY_SPOT, c),
        ("right_gbox_corner_top", L - GOAL_BOX_DEPTH, gbt),
        ("right_gbox_corner_bottom", L - GOAL_BOX_DEPTH, gbb),
        ("corner_top_right", L, 0),
        ("right_goalline_pbox_top", L, pbt),
        ("right_goalline_gbox_top", L, gbt),
        ("right_goalline_gbox_bottom", L, gbb),
        ("right_goalline_pbox_bottom", L, pbb),
        ("corner_bottom_right", L, W),
        ("circle_left", L / 2 - CIRCLE_R, c),
        ("circle_right", L / 2 + CIRCLE_R, c),
    ]


def pitch_lines(length: float, width: float) -> list[np.ndarray]:
    """Pitch markings as polylines in metres, for drawing."""
    L, W, c = length, width, width / 2
    rect = lambda x0, y0, x1, y1: np.array(  # noqa: E731
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)
    lines = [rect(0, 0, L, W), np.array([[L / 2, 0], [L / 2, W]], float)]
    t = np.linspace(0, 2 * np.pi, 72)
    lines.append(np.stack([L / 2 + CIRCLE_R * np.cos(t), c + CIRCLE_R * np.sin(t)], 1))
    for side in (0, 1):
        sx = (lambda x: x) if side == 0 else (lambda x: L - x)
        pb = rect(0, (W - PENALTY_BOX_WIDTH) / 2, PENALTY_BOX_DEPTH, (W + PENALTY_BOX_WIDTH) / 2)
        gb = rect(0, (W - GOAL_BOX_WIDTH) / 2, GOAL_BOX_DEPTH, (W + GOAL_BOX_WIDTH) / 2)
        for poly in (pb, gb):
            poly = poly.copy()
            poly[:, 0] = sx(poly[:, 0])
            lines.append(poly)
        # Penalty arc: the part of the spot-centred circle outside the box.
        half = np.arccos((PENALTY_BOX_DEPTH - PENALTY_SPOT) / CIRCLE_R)
        a = np.linspace(-half, half, 24)
        arc = np.stack([PENALTY_SPOT + CIRCLE_R * np.cos(a), c + CIRCLE_R * np.sin(a)], 1)
        arc[:, 0] = sx(arc[:, 0])
        lines.append(arc)
    return lines


def spots(length: float, width: float) -> list[tuple[float, float]]:
    return [(PENALTY_SPOT, width / 2), (length - PENALTY_SPOT, width / 2),
            (length / 2, width / 2)]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


# --- stage 1: landmark detection (GPU) -------------------------------------

def run_landmarks(video_path: str, cfg: dict[str, Any], out_path: str,
                  force: bool = False, progress=None) -> pd.DataFrame | None:
    """Detect pitch keypoints in every frame. Returns None if no model."""
    pcfg = cfg["pitch"]
    if not pcfg.get("enabled", True):
        print("[pitch] disabled in config.yaml (landmark model failed its accuracy "
              "test) - minimap hidden, speeds approximate.")
        return None
    if not os.path.exists(pcfg["model"]):
        print(f"[pitch] no landmark model at {pcfg['model']} - minimap disabled. "
              "Train one with notebooks/train_pitch_keypoints.ipynb.")
        return None
    key = {"model": file_sig(pcfg["model"]), "imgsz": pcfg["imgsz"],
           "half": cfg["detect"]["half"], "device": cfg["device"],
           "video": file_sig(video_path)}
    if not force and is_fresh(out_path, key):
        print(f"[pitch] cache hit -> {out_path}")
        return pd.read_parquet(out_path)

    from .detect import _require_cuda
    _require_cuda(cfg["device"])
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel("ERROR")

    model = YOLO(pcfg["model"])
    rows = []
    results = model.predict(source=video_path, imgsz=pcfg["imgsz"],
                            half=cfg["detect"]["half"], device=cfg["device"],
                            conf=0.1, stream=True, verbose=False)
    n_total = probe(video_path).n_frames
    for fi, res in enumerate(results):
        if progress is not None:
            progress(fi + 1, n_total)
        kps = res.keypoints
        if kps is None or kps.xy is None or len(kps.xy) == 0:
            continue
        best = int(res.boxes.conf.argmax()) if res.boxes is not None and len(res.boxes) else 0
        xy = kps.xy[best].cpu().numpy()
        cf = (kps.conf[best].cpu().numpy() if kps.conf is not None
              else np.ones(len(xy)))
        for k, ((x, y), c) in enumerate(zip(xy, cf)):
            if x > 0 or y > 0:  # ultralytics reports missing keypoints as 0,0
                rows.append((fi, k, float(x), float(y), float(c)))
    df = pd.DataFrame(rows, columns=KP_COLUMNS)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    print(f"[pitch] {len(df)} keypoints over {df.frame.nunique() if len(df) else 0} frames -> {out_path}")
    return df


# --- stage 2: homography (CPU) ---------------------------------------------

def _landmark_table(pcfg: dict[str, Any]) -> np.ndarray:
    lm = landmarks(pcfg["length"], pcfg["width"])
    name_to_xy = {n: (x, y) for n, x, y in lm}
    kmap = pcfg.get("keypoint_map")
    if not kmap:
        return np.array([[x, y] for _, x, y in lm], float)
    table = np.full((len(kmap), 2), np.nan)
    for i, name in enumerate(kmap):
        if name:
            table[i] = name_to_xy[name]
    return table


def _hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(pts.astype(np.float32))))


def _raw_homographies(kps: pd.DataFrame, pcfg: dict[str, Any], n_frames: int):
    """Per-frame RANSAC image->pitch homography with quality checks."""
    table = _landmark_table(pcfg)
    out = [None] * n_frames
    stats = np.full((n_frames, 2), np.nan)  # inliers, mean error (m)
    good = kps[kps.conf >= pcfg["kp_conf"]]
    for fi, g in good.groupby("frame"):
        idx = g.kp.to_numpy()
        ok = idx < len(table)
        idx = idx[ok]
        dst = table[idx]
        keep = ~np.isnan(dst).any(axis=1)
        src = g[["x", "y"]].to_numpy()[ok][keep]
        dst = dst[keep]
        if len(src) < pcfg["min_points"]:
            continue
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, pcfg["ransac_m"])
        if H is None:
            continue
        inl = mask.ravel().astype(bool)
        if inl.sum() < pcfg["min_points"] or _hull_area(dst[inl]) < pcfg["min_spread_m2"]:
            continue
        err = np.linalg.norm(project(H, src[inl]) - dst[inl], axis=1).mean()
        if err > pcfg["max_error_m"]:
            continue
        out[fi] = H
        stats[fi] = (inl.sum(), err)
    return out, stats


def _fill_short_gaps(df: pd.DataFrame, max_len: int) -> pd.DataFrame:
    """Interpolate gaps of at most `max_len` frames from both sides.

    Longer gaps stay entirely empty. (pandas' interpolate(limit=n) would
    fill the first n frames of a long gap too, which is not wanted.)
    """
    filled = df.interpolate(limit_area="inside")
    missing = df.isna().any(axis=1).to_numpy()
    i, n = 0, len(missing)
    while i < n:
        if not missing[i]:
            i += 1
            continue
        j = i
        while j < n and missing[j]:
            j += 1
        if j - i > max_len:
            filled.iloc[i:j] = np.nan
        i = j
    return filled


def estimate_homographies(kps: pd.DataFrame, info, pcfg: dict[str, Any]) -> pd.DataFrame:
    """Raw per-frame homographies, cleaned and smoothed over time.

    Each homography is summarised by where 4 fixed image anchor points land
    on the pitch. Those 8 numbers are cleaned of jumps, gap-filled from both
    sides, smoothed, and turned back into a homography.
    """
    n, fps = info.n_frames, info.fps
    raw, stats = _raw_homographies(kps, pcfg, n)
    ax = np.array([[0.15, 0.45], [0.85, 0.45], [0.15, 0.95], [0.85, 0.95]])
    anchors_img = ax * np.array([info.width, info.height])

    A = np.full((n, 8), np.nan)
    for fi, H in enumerate(raw):
        if H is not None:
            A[fi] = project(H, anchors_img).ravel()
    raw_valid = ~np.isnan(A).any(axis=1)
    df = pd.DataFrame(A)

    # Reject frames that jump away from their neighbours (rolling median).
    win = max(3, int(round(pcfg["jump_window_seconds"] * fps)) | 1)
    med = df.rolling(win, center=True, min_periods=1).median()
    dev = (df - med).abs().to_numpy().reshape(n, 4, 2)
    jump = np.nan_to_num(np.linalg.norm(dev, axis=2).max(axis=1), nan=0.0) > pcfg["jump_m"]
    df.loc[jump] = np.nan

    # Fill short gaps from both sides; leave long gaps empty (dots hidden).
    gap = int(round(pcfg["max_gap_seconds"] * fps))
    filled = _fill_short_gaps(df, gap)
    valid = ~filled.isna().any(axis=1)

    sw = max(1, int(round(pcfg["smooth_seconds"] * fps)) | 1)
    smooth = filled.rolling(sw, center=True, min_periods=1).mean()
    smooth.loc[~valid] = np.nan

    rows = []
    for fi in range(n):
        if not valid[fi]:
            rows.append((fi, False, False, *[np.nan] * 9, *stats[fi]))
            continue
        dst = smooth.iloc[fi].to_numpy().reshape(4, 2)
        H = cv2.getPerspectiveTransform(anchors_img.astype(np.float32),
                                        dst.astype(np.float32))
        rows.append((fi, True, bool(not raw_valid[fi] or jump[fi]),
                     *H.ravel(), *stats[fi]))
    cols = (["frame", "valid", "filled"] + [f"h{i}" for i in range(9)]
            + ["inliers", "error_m"])
    return pd.DataFrame(rows, columns=cols)


def run_homography(video_path: str, kps: pd.DataFrame | None, cfg: dict[str, Any],
                   out_path: str, kp_path: str, force: bool = False) -> pd.DataFrame | None:
    if kps is None:
        return None
    pcfg = cfg["pitch"]
    hkey = {k: v for k, v in pcfg.items() if k not in ("model", "imgsz")}
    key = {"pitch": hkey, "keypoints": file_sig(kp_path)}
    if not force and is_fresh(out_path, key):
        print(f"[homography] cache hit -> {out_path}")
        return pd.read_parquet(out_path)
    info = probe(video_path)
    df = estimate_homographies(kps, info, pcfg)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    v = df.valid.mean() * 100
    raw = df.valid & ~df.filled
    print(f"[homography] valid in {v:.1f}% of frames "
          f"({raw.mean() * 100:.1f}% measured, {(df.valid & df.filled).mean() * 100:.1f}% filled); "
          f"median fit error {df.error_m.median():.2f} m -> {out_path}")
    return df


def homography_of(row) -> np.ndarray:
    return np.array([getattr(row, f"h{i}") for i in range(9)], float).reshape(3, 3)


def run_positions(tracks: pd.DataFrame, homs: pd.DataFrame | None,
                  cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Map each player's feet (box bottom-centre) to pitch metres."""
    if homs is None:
        return None
    pcfg = cfg["pitch"]
    L, W, m = pcfg["length"], pcfg["width"], pcfg["off_pitch_margin_m"]
    hv = homs[homs.valid].set_index("frame")
    out = []
    for fi, g in tracks.groupby("frame"):
        if fi not in hv.index:
            continue
        H = homography_of(hv.loc[fi])
        feet = np.stack([((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()], axis=1)
        p = project(H, feet)
        on = (p[:, 0] >= -m) & (p[:, 0] <= L + m) & (p[:, 1] >= -m) & (p[:, 1] <= W + m)
        out.append(pd.DataFrame({"frame": fi, "track_id": g.track_id.to_numpy(),
                                 "x_m": p[:, 0], "y_m": p[:, 1], "on_pitch": on}))
    return pd.concat(out, ignore_index=True) if out else None
