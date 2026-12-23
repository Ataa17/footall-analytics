"""Stage 3: render.

Rereads the original video, draws a team-colour-ready ellipse under each
tracked player (centred on the bottom-centre of the box), and encodes the
result with FFmpeg + NVENC. Teams are flat-coloured until milestone 2.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .video import probe


def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg") or "ffmpeg"


def track_colors(teams: pd.DataFrame | None, cfg: dict[str, Any]) -> dict[int, tuple]:
    """Map track_id -> BGR draw colour from the team assignment."""
    if teams is None or not len(teams):
        return {}
    tcfg = cfg["teams"]
    kit_color = {k["name"]: tuple(int(c) for c in k["draw_bgr"]) for k in tcfg["kits"]}
    ref_c = tuple(int(c) for c in tcfg["referee_draw_bgr"])
    other_c = tuple(int(c) for c in tcfg["other_draw_bgr"])
    out = {}
    for r in teams.itertuples(index=False):
        if r.role == "referee":
            out[int(r.track_id)] = ref_c
        elif r.team in kit_color:
            out[int(r.track_id)] = kit_color[r.team]
        else:
            out[int(r.track_id)] = other_c
    return out


def draw_ball_marker(frame: np.ndarray, x: float, y: float, state: str,
                     bcfg: dict[str, Any]) -> None:
    """Triangle pointing down at the ball: filled if detected, outline if
    interpolated. Unknown frames get nothing."""
    s, lift = bcfg["size_px"], bcfg["lift_px"]
    tip = (int(x), int(y) - lift)
    pts = np.array([tip, (tip[0] - s, tip[1] - int(1.6 * s)),
                    (tip[0] + s, tip[1] - int(1.6 * s))], np.int32)
    color = tuple(int(c) for c in bcfg["color_bgr"])
    if state == "detected":
        cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, (20, 20, 20) if state == "detected" else color,
                  2, cv2.LINE_AA)


def _draw_ellipse(frame: np.ndarray, box, ecfg: dict[str, Any], color) -> None:
    x1, y1, x2, y2 = box
    width = x2 - x1
    cx = int(round((x1 + x2) / 2))
    cy = int(round(y2))
    ax = max(1, int(round(width / 2 * ecfg["width_scale"])))
    ay = max(1, int(round(width / 2 * ecfg["height_ratio"])))
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0.0,
                ecfg["start_angle"], ecfg["end_angle"], color,
                thickness=ecfg["thickness"], lineType=cv2.LINE_AA)


def run_render(video_path: str, tracks: pd.DataFrame, cfg: dict[str, Any],
               out_path: str, teams: pd.DataFrame | None = None,
               homs: pd.DataFrame | None = None,
               positions: pd.DataFrame | None = None,
               ball: pd.DataFrame | None = None,
               segs: list | None = None, events: list | None = None,
               speeds: pd.DataFrame | None = None,
               names: dict[str, str] | None = None,
               progress=None) -> str:
    """Draw overlays and encode to `out_path` with NVENC. Returns out_path.

    `names` maps track id (as str) -> display name; several ids may share a
    name (one player split over several tracks). `progress(i, n)` is called
    every frame if given (used by the web app).
    """
    from .events import summarise
    from .overlay import draw_player_label, draw_stats_bar

    info = probe(video_path)
    rcfg = cfg["render"]
    ecfg = rcfg["ellipse"]
    lcfg = rcfg["labels"]
    default_color = tuple(int(c) for c in rcfg["default_color_bgr"])
    colors = track_colors(teams, cfg)
    names = names or {}
    labelled = (set(teams.track_id[teams.role.isin(["player", "goalkeeper"])].astype(int))
                if teams is not None else set())
    speed_of = ({(int(f), int(t)): s for f, t, s in
                 speeds[["frame", "track_id", "speed_kmh"]].itertuples(index=False)}
                if speeds is not None else {})
    speed_approx = bool(speeds is not None and len(speeds) and speeds["approx"].iloc[0])
    kits = cfg["teams"]["kits"]
    team_names = [k["name"] for k in kits]

    minimap = None
    if homs is not None:
        from .minimap import Minimap
        minimap = Minimap(cfg, homs, info.width, info.height)
        valid_by_frame = dict(zip(homs.frame, homs.valid))
        pos_by_frame = ({f: g for f, g in positions.groupby("frame")}
                        if positions is not None else {})
        skip_ids = (set(teams.track_id[teams.role == "other"].astype(int))
                    if teams is not None else set())
    fps = rcfg["fps"] or info.fps

    by_frame = {f: g for f, g in tracks.groupby("frame")} if len(tracks) else {}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ffmpeg = _ffmpeg_bin()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", f"{fps}",
        "-i", "-", "-an",
        "-c:v", rcfg["encoder"],
        "-preset", str(rcfg["nvenc_preset"]),
        "-cq", str(rcfg["nvenc_cq"]),
        "-pix_fmt", "yuv420p",
        out_path,
    ]
    print(f"[render] encoding -> {out_path} ({rcfg['encoder']} preset "
          f"{rcfg['nvenc_preset']} cq {rcfg['nvenc_cq']})")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            g = by_frame.get(frame_idx)
            if g is not None:
                for row in g.itertuples(index=False):
                    color = colors.get(int(row.track_id), default_color)
                    _draw_ellipse(frame, (row.x1, row.y1, row.x2, row.y2),
                                  ecfg, color)
                    tid = int(row.track_id)
                    if lcfg["enabled"] and tid in labelled:
                        w = row.x2 - row.x1
                        below = row.y2 + w / 2 * ecfg["height_ratio"] + 2
                        draw_player_label(frame, (row.x1 + row.x2) / 2, below,
                                          names.get(str(tid), f"#{tid}"),
                                          speed_of.get((frame_idx, tid)) if lcfg["speed"] else None,
                                          lcfg, approx=speed_approx)
            if ball is not None and frame_idx < len(ball):
                b = ball.iloc[frame_idx]
                if b.state != "unknown":
                    draw_ball_marker(frame, b.x, b.y, b.state, rcfg["ball"])
            if minimap is not None:
                minimap.draw(frame, bool(valid_by_frame.get(frame_idx, False)),
                             pos_by_frame.get(frame_idx), colors, skip_ids)
            if rcfg["stats_bar"]["enabled"] and segs is not None:
                st = summarise(segs, events or [], team_names, info.n_frames,
                               info.fps, upto_frame=frame_idx)
                draw_stats_bar(frame, st, kits, rcfg["stats_bar"]["top_px"])
            proc.stdin.write(frame.tobytes())
            frame_idx += 1
            if progress is not None:
                progress(frame_idx, info.n_frames)
    except BrokenPipeError:
        pass                      # FFmpeg stopped early: its own error is reported below
    finally:
        cap.release()
        if proc.stdin:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        err = proc.stderr.read() if proc.stderr else b""
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg/NVENC encode failed (exit {proc.returncode}):\n"
                f"{err.decode(errors='replace')}")

    print(f"[render] wrote {frame_idx} frames -> {out_path}")
    return out_path
