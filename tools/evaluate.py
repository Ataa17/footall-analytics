"""Evaluate pipeline outputs against hand-made ground truth.

    python tools/evaluate.py minimap data/match.mp4

minimap: projects every clicked image point through the pipeline's smoothed
homography for that frame and measures the distance (metres) to the true
landmark position. Milestone 3 passes at a mean of 2 m or less.

Errors are measured in the minimap's display orientation (far touchline at
the top, image-left goal on the left), the same convention the click tool
uses. Frames without a valid homography are reported as uncovered, never
silently dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.minimap import Minimap  # noqa: E402
from src.pitch import homography_of, landmarks, project  # noqa: E402
from src.video import probe  # noqa: E402


def eval_minimap(video: str, cfg: dict, target_m: float) -> int:
    name = os.path.splitext(os.path.basename(video))[0]
    gt_path = os.path.join(cfg["paths"]["data_dir"], f"{name}_landmarks_gt.json")
    hom_path = os.path.join(cfg["paths"]["output_dir"], name, "homography.parquet")
    for p in (gt_path, hom_path):
        if not os.path.exists(p):
            print(f"missing {p}", file=sys.stderr)
            return 2
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)["frames"]
    homs = pd.read_parquet(hom_path).set_index("frame")
    info = probe(video)
    mm = Minimap(cfg, homs.reset_index(), info.width, info.height)
    L, W = cfg["pitch"]["length"], cfg["pitch"]["width"]
    true_xy = {n: (x, y) for n, x, y in landmarks(L, W)}

    rows, uncovered = [], []
    for fkey, pairs in sorted(gt.items(), key=lambda kv: int(kv[0])):
        fi = int(fkey)
        if not pairs:
            continue
        if fi not in homs.index or not homs.at[fi, "valid"]:
            uncovered.append((fi, len(pairs)))
            continue
        H = homography_of(homs.loc[fi])
        img = np.array([[p["x"], p["y"]] for p in pairs])
        est = project(H, img)
        if mm.flip_x:
            est[:, 0] = L - est[:, 0]
        if mm.flip_y:
            est[:, 1] = W - est[:, 1]
        for p, e in zip(pairs, est):
            tx, ty = true_xy[p["landmark"]]
            rows.append((fi, p["landmark"], float(np.hypot(e[0] - tx, e[1] - ty)),
                         bool(homs.at[fi, "filled"])))

    df = pd.DataFrame(rows, columns=["frame", "landmark", "error_m", "filled"])
    n_frames = sum(1 for v in gt.values() if v)
    print(f"ground truth: {sum(len(v) for v in gt.values())} points in {n_frames} frames")
    print(f"covered: {df.frame.nunique()} frames / {len(df)} points; "
          f"uncovered (no valid homography): {len(uncovered)} frames "
          f"{[f for f, _ in uncovered]}")
    if df.empty:
        print("RESULT: no covered points - cannot evaluate")
        return 1
    print("\nper frame (mean error, m):")
    for fi, g in df.groupby("frame"):
        tag = " (gap-filled)" if g.filled.iloc[0] else ""
        print(f"  frame {fi:5d}: {g.error_m.mean():5.2f}  over {len(g)} points{tag}")
    worst = df.sort_values("error_m", ascending=False).head(5)
    print("\nworst points:")
    for r in worst.itertuples(index=False):
        print(f"  frame {r.frame:5d}  {r.landmark:<30} {r.error_m:5.2f} m")
    mean = df.error_m.mean()
    print(f"\nmean {mean:.2f} m | median {df.error_m.median():.2f} m | "
          f"max {df.error_m.max():.2f} m | target <= {target_m} m")
    print("RESULT:", "PASS" if mean <= target_m and not uncovered else
          ("PASS on covered frames only" if mean <= target_m else "FAIL"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["minimap"])
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--target-m", type=float, default=2.0)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return eval_minimap(args.video, cfg, args.target_m)


if __name__ == "__main__":
    sys.exit(main())
