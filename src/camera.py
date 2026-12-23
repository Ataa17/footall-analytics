"""Stage 2 (part): camera motion and white pitch-line masks (CPU).

One pass over the video at `work_scale`:
  * the camera's frame-to-frame motion as a homography (t -> t-1), from
    corner features tracked with optical flow, checked forwards and
    backwards. Players (from the detection cache) and static broadcast
    overlays are masked out. A broadcast camera turns about a fixed point,
    so one homography fits the whole image, stands included.
  * a mask of white pitch-line pixels on the grass, bit-packed.

Both feed src/calib.py, which turns one clicked frame into a pitch
homography for every frame. Clicking again reuses this cache.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .detect import person_classes
from .video import probe


def _odd(v: float) -> int:
    v = max(1, int(round(v)))
    return v if v % 2 else v + 1


def _workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def _small_frames(video_path: str, scale: float):
    """Frames resized to the work scale, decoded one at a time."""
    cap = cv2.VideoCapture(video_path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    finally:
        cap.release()


def line_mask(img: np.ndarray, lcfg: dict[str, Any], scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(white line pixels on grass, grass area) for a frame already resized
    by `scale`. Lines are thin bright unsaturated structures (top-hat)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gh = lcfg["grass_hsv"]
    grass = cv2.inRange(hsv, (gh["h_min"], gh["s_min"], gh["v_min"]), (gh["h_max"], 255, 255))
    k = _odd(lcfg["grass_close_px"] * scale)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    t = _odd(lcfg["tophat_px"] * scale)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((t, t), np.uint8))
    lines = (th > lcfg["tophat_min"]) & (hsv[..., 1] < lcfg["max_saturation"]) & grass
    return lines, grass


def run_camera(video_path: str, detections: pd.DataFrame, cfg: dict[str, Any],
               out_path: str, det_path: str, force: bool = False, progress=None) -> dict | None:
    """Returns {"rel": (n,3,3) t->t-1 in full-res pixels, "lines": packed,
    "grass": packed, "shape": (h, w), "scale": s}."""
    ccfg = cfg["calibration"]
    key = {"camera": ccfg["camera"], "lines": ccfg["lines"], "scale": ccfg["work_scale"],
           "video": file_sig(video_path), "detections": file_sig(det_path),
           "person_classes": person_classes(cfg)}
    if not force and is_fresh(out_path, key):
        print(f"[camera] cache hit -> {out_path}")
        z = np.load(out_path)
        return {k: z[k] for k in z.files}

    cam, s = ccfg["camera"], ccfg["work_scale"]
    info = probe(video_path)
    det = detections[detections.cls.isin(person_classes(cfg))]
    boxes = {f: g[["x1", "y1", "x2", "y2"]].to_numpy() * s for f, g in det.groupby("frame")}
    say = progress or (lambda f: None)

    # Two decoding passes so that only a few frames are ever held in memory
    # (decoding is cheap: ~6 s per pass for 1034 1080p frames). The per-frame
    # work runs on a thread pool; OpenCV releases the GIL.
    step = max(1, info.n_frames // 100)

    def masks(small):
        lm, gm = line_mask(small, ccfg["lines"], s)
        return np.packbits(lm), np.packbits(gm)

    lines, grass, sample = [], [], []
    with ThreadPoolExecutor(_workers()) as pool:
        futs = []
        for t, small in enumerate(_small_frames(video_path, s)):
            futs.append(pool.submit(masks, small))
            if t % step == 0:
                sample.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if t % 25 == 0:
                say(t / (2 * info.n_frames))
        for f in futs:
            lm, gm = f.result()
            lines.append(lm)
            grass.append(gm)
    n = len(lines)
    if n == 0:
        return None
    h, w = sample[0].shape

    # Static overlays (scoreboard, channel logo) barely change over the clip.
    static = np.stack(sample).astype(np.float32).std(0) < cam["static_std"]
    static = cv2.dilate(static.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    del sample
    pad = cam["box_pad_px"] * s

    def feature_mask(fi: int) -> np.ndarray:
        m = np.where(static, 0, 255).astype(np.uint8)
        for x1, y1, x2, y2 in boxes.get(fi, []):
            cv2.rectangle(m, (int(x1 - pad), int(y1 - pad)), (int(x2 + pad), int(y2 + pad)), 0, -1)
        return m

    S = np.diag([s, s, 1.0])
    Si = np.linalg.inv(S)
    lk = dict(winSize=(cam["lk_window_px"], cam["lk_window_px"]), maxLevel=3)

    def motion(t: int, a: np.ndarray, b: np.ndarray):
        """t -> t-1 in work pixels, or None when the motion is lost."""
        p0 = cv2.goodFeaturesToTrack(a, cam["max_features"], cam["feature_quality"],
                                     cam["feature_min_distance_px"], mask=feature_mask(t - 1))
        if p0 is None or len(p0) < 8:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
        good = ((st.ravel() == 1) & (st2.ravel() == 1)
                & (np.linalg.norm(p0 - pb, axis=2).ravel() < cam["fb_max_px"]))
        if good.sum() < 8:
            return None
        return cv2.findHomography(p1[good], p0[good], cv2.RANSAC, cam["ransac_px"])[0]

    rel = np.repeat(np.eye(3)[None], n, axis=0)
    failed = 0
    max_in_flight = 4 * _workers()
    with ThreadPoolExecutor(_workers()) as pool:
        pending: dict[int, Any] = {}
        prev = None

        def collect(t):
            nonlocal failed
            H = pending.pop(t).result()
            if H is None:
                failed += 1
                H = np.eye(3)
            rel[t] = Si @ H @ S

        for t, small in enumerate(_small_frames(video_path, s)):
            if t >= n:
                break
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                pending[t] = pool.submit(motion, t, prev, g)
                if len(pending) > max_in_flight:
                    collect(min(pending))
            prev = g
            if t % 25 == 0:
                say(0.5 + t / (2 * n))
        for t in sorted(pending):
            collect(t)

    out = {"rel": rel, "lines": np.stack(lines), "grass": np.stack(grass),
           "shape": np.array([h, w]), "scale": np.array(s)}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        np.savez(f, **out)
    mark(out_path, key)
    print(f"[camera] {n} frames, motion lost in {failed} -> {out_path}")
    return out


def chain(rel: np.ndarray) -> np.ndarray:
    """G[t]: frame t -> frame 0 (full-res pixels)."""
    G = np.empty_like(rel)
    G[0] = np.eye(3)
    for t in range(1, len(rel)):
        G[t] = G[t - 1] @ rel[t]
        G[t] /= G[t][2, 2]
    return G


def unpack(packed: np.ndarray, shape) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    return np.unpackbits(packed)[:h * w].reshape(h, w).astype(bool)
