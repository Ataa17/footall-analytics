"""Contact sheet for the milestone-2 check: one crop per track, grouped by
the assigned role/team and framed in its draw colour, so a wrong team stands
out at a glance. It never scores itself; a human checks it.

Usage:
    python tools/team_sheet.py data/match.mp4
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.render import track_colors  # noqa: E402

CELL_W, CELL_H, TEXT_H, COLS = 96, 150, 34, 12


def label_of(r) -> str:
    if r.role == "referee":
        return "REF"
    if r.role == "other" or not r.team:
        return "OTHER"
    short = r.team.split()[-1][:3].upper()
    return f"GK {short}" if r.role == "goalkeeper" else short


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    name = os.path.splitext(os.path.basename(args.video))[0]
    work = os.path.join(cfg["paths"]["output_dir"], name)
    tracks = pd.read_parquet(os.path.join(work, "tracks.parquet"))
    teams = pd.read_parquet(os.path.join(work, "teams.parquet"))
    colors = track_colors(teams, cfg)

    # Representative box per track: the tallest one.
    tracks = tracks.assign(h=tracks.y2 - tracks.y1)
    rep = tracks.loc[tracks.groupby("track_id")["h"].idxmax()]
    need = {f: g for f, g in rep.groupby("frame")}

    crops: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(args.video)
    fi, last = 0, max(need) if need else -1
    while fi <= last:
        if fi in need:
            ok, frame = cap.read()
            if not ok:
                break
            H, W = frame.shape[:2]
            for r in need[fi].itertuples(index=False):
                pw, ph = 0.15 * (r.x2 - r.x1), 0.08 * (r.y2 - r.y1)
                x1, y1 = int(max(0, r.x1 - pw)), int(max(0, r.y1 - ph))
                x2, y2 = int(min(W, r.x2 + pw)), int(min(H, r.y2 + ph))
                crops[int(r.track_id)] = frame[y1:y2, x1:x2].copy()
        elif not cap.grab():
            break
        fi += 1
    cap.release()

    teams = teams.assign(label=[label_of(r) for r in teams.itertuples(index=False)])
    teams = teams.assign(is_gk=teams.label.str.startswith("GK"))
    teams = teams.sort_values(["is_gk", "label", "track_id"])

    cells = []
    for r in teams.itertuples(index=False):
        tid = int(r.track_id)
        cell = np.full((CELL_H, CELL_W, 3), 40, np.uint8)
        crop = crops.get(tid)
        if crop is not None and crop.size:
            ih = CELL_H - TEXT_H - 8
            scale = min(ih / crop.shape[0], (CELL_W - 8) / crop.shape[1])
            c = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                                  max(1, int(crop.shape[0] * scale))))
            oy, ox = 4, (CELL_W - c.shape[1]) // 2
            cell[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        col = colors.get(tid, (255, 255, 255))
        cv2.rectangle(cell, (0, 0), (CELL_W - 1, CELL_H - 1), col, 4)
        cv2.putText(cell, f"#{tid} {r.label}", (5, CELL_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        pur = "" if pd.isna(r.purity) else f"agree {r.purity:.0%}"
        cv2.putText(cell, pur, (5, CELL_H - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 200, 200), 1, cv2.LINE_AA)
        cells.append(cell)

    rows = [cells[i:i + COLS] for i in range(0, len(cells), COLS)]
    blank = np.full((CELL_H, CELL_W, 3), 25, np.uint8)
    sheet = np.vstack([np.hstack(r + [blank] * (COLS - len(r))) for r in rows])
    out = os.path.join(work, "check", "teams_sheet.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, sheet)
    print(f"Wrote {len(cells)} tracks -> {out}")
    print(teams.label.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
