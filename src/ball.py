"""Stage 2 (part): the ball path (CPU).

Stage 1 keeps every ball candidate down to a low confidence, so a frame can
hold zero, one or several (a head, a sock, the real ball). This module picks
one consistent path through the whole clip:

  * a dynamic programme over all candidates in time order; a candidate either
    links to an earlier one (within `max_link_seconds`, and no faster than
    `max_speed_px_s`) or starts a new path at a penalty;
  * the best-scoring chain wins, so an isolated false hit cannot beat a
    consistent trajectory;
  * gaps inside a chain are interpolated from both sides; between chains the
    ball is "unknown" - never invented (the plan's honesty rule).

Writes ball.parquet with one row per frame: x, y, state, conf.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .video import probe

DETECTED, INTERPOLATED, UNKNOWN = "detected", "interpolated", "unknown"


def solve_path(cands: pd.DataFrame, fps: float, bcfg: dict[str, Any]):
    """Return (indices on the best path, segment id per index)."""
    c = cands.sort_values(["frame", "conf"], ascending=[True, False]).reset_index(drop=True)
    n = len(c)
    if n == 0:
        return c, [], []
    f = c.frame.to_numpy()
    x = c.cx.to_numpy()
    y = c.cy.to_numpy()
    gain = c.conf.to_numpy() - bcfg["conf_offset"]
    vmax = bcfg["max_speed_px_s"] / fps           # px per frame
    K = max(1, int(round(bcfg["max_link_seconds"] * fps)))

    score = np.full(n, -np.inf)
    prev = np.full(n, -1)
    linked = np.zeros(n, dtype=bool)
    best_before, best_before_idx = -np.inf, -1     # best score in earlier frames
    start = 0                                      # first index of earlier window
    frame_start = 0
    i = 0
    while i < n:
        j_end = i
        while j_end < n and f[j_end] == f[i]:
            j_end += 1
        # Update the restart reference with everything before this frame.
        for k in range(frame_start, i):
            if score[k] > best_before:
                best_before, best_before_idx = score[k], k
        frame_start = i
        while start < i and f[start] < f[i] - K:
            start += 1
        for a in range(i, j_end):
            # Option 1: start a new path (from nothing, or after the best so far).
            base, p = -bcfg["restart_penalty"], -1
            if best_before - bcfg["restart_penalty"] > base:
                base, p = best_before - bcfg["restart_penalty"], best_before_idx
            is_link = False
            # Option 2: link to a candidate in the last K frames.
            for b in range(start, i):
                gap = f[a] - f[b]
                d = np.hypot(x[a] - x[b], y[a] - y[b])
                if d > vmax * gap + bcfg["slack_px"]:
                    continue
                s = (score[b] - bcfg["miss_penalty"] * (gap - 1)
                     - bcfg["motion_weight"] * d / (vmax * gap + bcfg["slack_px"]))
                if s > base:
                    base, p, is_link = s, b, True
            score[a] = gain[a] + base
            prev[a] = p
            linked[a] = is_link
        i = j_end

    # Backtrack from the best end point.
    end = int(np.argmax(score))
    path, seg_of = [], []
    seg = 0
    k = end
    while k != -1:
        path.append(k)
        seg_of.append(seg)
        if not linked[k]:
            seg += 1
        k = prev[k]
    path.reverse()
    seg_of = [seg - s for s in reversed(seg_of)]
    return c, path, seg_of


def build_ball_track(cands: pd.DataFrame, n_frames: int, fps: float,
                     bcfg: dict[str, Any]) -> pd.DataFrame:
    c, path, seg_of = solve_path(cands, fps, bcfg)
    out = pd.DataFrame({"frame": np.arange(n_frames), "x": np.nan, "y": np.nan,
                        "state": UNKNOWN, "conf": np.nan})
    if not path:
        return out
    pts = c.loc[path, ["frame", "cx", "cy", "conf"]].to_numpy()
    for (fr, cx, cy, cf) in pts:
        out.loc[int(fr), ["x", "y", "state", "conf"]] = [cx, cy, DETECTED, cf]
    # Interpolate inside each chain only.
    for a in range(len(path) - 1):
        if seg_of[a] != seg_of[a + 1]:
            continue
        f0, x0, y0, _ = pts[a]
        f1, x1, y1, _ = pts[a + 1]
        for fr in range(int(f0) + 1, int(f1)):
            t = (fr - f0) / (f1 - f0)
            out.loc[fr, ["x", "y", "state"]] = [x0 + t * (x1 - x0), y0 + t * (y1 - y0), INTERPOLATED]
    return out


def run_ball(video_path: str, detections: pd.DataFrame, cfg: dict[str, Any],
             out_path: str, det_path: str, force: bool = False) -> pd.DataFrame:
    bcfg = cfg["ball"]
    key = {"ball": bcfg, "ball_class": cfg["detect"]["ball_class"],
           "detections": file_sig(det_path)}
    if not force and is_fresh(out_path, key):
        print(f"[ball] cache hit -> {out_path}")
        return pd.read_parquet(out_path)
    info = probe(video_path)
    b = detections[detections.cls == cfg["detect"]["ball_class"]]
    cands = pd.DataFrame({"frame": b.frame.to_numpy(),
                          "cx": ((b.x1 + b.x2) / 2).to_numpy(),
                          "cy": ((b.y1 + b.y2) / 2).to_numpy(),
                          "conf": b.conf.to_numpy()})
    df = build_ball_track(cands, info.n_frames, info.fps, bcfg)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    s = df.state.value_counts()
    print(f"[ball] {len(cands)} candidates -> detected {s.get(DETECTED, 0)}, "
          f"interpolated {s.get(INTERPOLATED, 0)}, unknown {s.get(UNKNOWN, 0)} "
          f"of {len(df)} frames -> {out_path}")
    return df
