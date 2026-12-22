"""Export N evenly-spaced annotated frames for the milestone-1 pass test.

The pass test ("at least 95% of visible players are circled in 20 checked
frames") needs a human to count. This tool writes those frames as PNGs with
the ellipses drawn, plus the circled count per frame, so they can be checked
by eye. It never claims accuracy itself.

Usage:
    python tools/sample_frames.py data/match.mp4
    python tools/sample_frames.py data/match.mp4 --n 20
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.render import _draw_ellipse, track_colors  # noqa: E402
from src.video import probe  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Export annotated check frames")
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    name = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = cfg["paths"]["output_dir"]
    trk_path = os.path.join(out_dir, name, "tracks.parquet")
    if not os.path.exists(trk_path):
        print(f"No tracks at {trk_path}. Run analyze.py first.", file=sys.stderr)
        return 2
    tracks = pd.read_parquet(trk_path)
    team_path = os.path.join(out_dir, name, "teams.parquet")
    teams = pd.read_parquet(team_path) if os.path.exists(team_path) else None
    colors = track_colors(teams, cfg)

    info = probe(args.video)
    ecfg = cfg["render"]["ellipse"]
    color = tuple(int(c) for c in cfg["render"]["default_color_bgr"])

    # Evenly spaced frame indices across the clip.
    n = max(1, args.n)
    idxs = [int(round(i * (info.n_frames - 1) / (n - 1))) for i in range(n)] \
        if n > 1 else [info.n_frames // 2]

    check_dir = os.path.join(out_dir, name, "check")
    os.makedirs(check_dir, exist_ok=True)
    by_frame = {f: g for f, g in tracks.groupby("frame")}

    cap = cv2.VideoCapture(args.video)
    summary = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        g = by_frame.get(fi)
        count = 0
        if g is not None:
            for row in g.itertuples(index=False):
                c = colors.get(int(row.track_id), color)
                _draw_ellipse(frame, (row.x1, row.y1, row.x2, row.y2), ecfg, c)
                count += 1
        cv2.putText(frame, f"frame {fi}  circled={count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        path = os.path.join(check_dir, f"frame_{fi:05d}.png")
        cv2.imwrite(path, frame)
        summary.append((fi, count))
    cap.release()

    print(f"Wrote {len(summary)} frames to {check_dir}")
    print("frame,circled")
    for fi, c in summary:
        print(f"{fi},{c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
