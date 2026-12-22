"""Per-player summary for the app: a photo crop, team, time seen and speed.

One crop per track (its tallest, least-overlapped box) so a person can tell
who an ID is before naming it. Crops are cached as JPEGs next to the other
stage outputs.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd


def make_thumbnails(video_path: str, tracks: pd.DataFrame, out_dir: str,
                    height: int = 220) -> dict[int, str]:
    os.makedirs(out_dir, exist_ok=True)
    t = tracks.assign(h=tracks.y2 - tracks.y1)
    rep = t.loc[t.groupby("track_id")["h"].idxmax()]
    paths = {int(r.track_id): os.path.join(out_dir, f"{int(r.track_id)}.jpg")
             for r in rep.itertuples(index=False)}
    todo = rep[[not os.path.exists(paths[int(i)]) for i in rep.track_id]]
    if len(todo):
        need = {f: g for f, g in todo.groupby("frame")}
        cap = cv2.VideoCapture(video_path)
        fi, last = 0, max(need)
        while fi <= last:
            if fi in need:
                ok, frame = cap.read()
                if not ok:
                    break
                H, W = frame.shape[:2]
                for r in need[fi].itertuples(index=False):
                    bw, bh = r.x2 - r.x1, r.y2 - r.y1
                    # Portrait crop centred on the player with some context.
                    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
                    ch = bh * 1.35
                    cw = ch * 0.8
                    x1, x2 = int(max(0, cx - cw / 2)), int(min(W, cx + cw / 2))
                    y1, y2 = int(max(0, cy - ch / 2)), int(min(H, cy + ch / 2))
                    crop = frame[y1:y2, x1:x2]
                    if crop.size:
                        scale = height / crop.shape[0]
                        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), height),
                                          interpolation=cv2.INTER_CUBIC)
                        cv2.imwrite(paths[int(r.track_id)], crop,
                                    [cv2.IMWRITE_JPEG_QUALITY, 88])
            elif not cap.grab():
                break
            fi += 1
        cap.release()
    return paths


def roster_table(tracks: pd.DataFrame, teams: pd.DataFrame,
                 speeds: pd.DataFrame | None, fps: float) -> pd.DataFrame:
    """One row per track: role, team, seconds on screen, avg/top speed."""
    seen = tracks.groupby("track_id").agg(first=("frame", "min"),
                                          frames=("frame", "size"))
    df = teams.set_index("track_id")[["role", "team"]].join(seen, how="inner")
    df["seconds"] = df.frames / fps
    df["first_s"] = df["first"] / fps
    df["avg_kmh"] = np.nan
    df["top_kmh"] = np.nan
    if speeds is not None and len(speeds):
        s = speeds.dropna().groupby("track_id")["speed_kmh"]
        df["avg_kmh"] = s.mean()
        df["top_kmh"] = s.quantile(0.95)   # robust "top speed"
    return df.reset_index().rename(columns={"index": "track_id"})
