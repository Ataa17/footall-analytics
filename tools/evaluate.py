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

    # The frame the calibration was clicked on is not an independent test.
    anchor_path = os.path.join(cfg["paths"]["output_dir"], name, "calib.json")
    anchor_frame = None
    if os.path.exists(anchor_path):
        with open(anchor_path, "r", encoding="utf-8") as f:
            anchor_frame = int(json.load(f)["frame"])
        if str(anchor_frame) in gt:
            print(f"excluding frame {anchor_frame}: the calibration was clicked on it")

    rows, uncovered = [], []
    for fkey, pairs in sorted(gt.items(), key=lambda kv: int(kv[0])):
        fi = int(fkey)
        if not pairs or fi == anchor_frame:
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
    gt = {k: v for k, v in gt.items() if int(k) != anchor_frame}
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


def eval_ball(video: str, cfg: dict, tol_px: float, target: float) -> int:
    """Share of frames with a visible ball where the pipeline's ball lies
    within tol_px of the hand-marked position. 'unknown' counts as a miss."""
    name = os.path.splitext(os.path.basename(video))[0]
    gt_path = os.path.join(cfg["paths"]["data_dir"], f"{name}_ball_gt.json")
    ball_path = os.path.join(cfg["paths"]["output_dir"], name, "ball.parquet")
    for p in (gt_path, ball_path):
        if not os.path.exists(p):
            print(f"missing {p}", file=sys.stderr)
            return 2
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    print(f"ground truth labelled by: {gt.get('labelled_by', '?')}")
    ball = pd.read_parquet(ball_path).set_index("frame")
    hits, n = 0, 0
    for fkey, xy in sorted(gt["frames"].items(), key=lambda kv: int(kv[0])):
        if xy is None:
            continue
        n += 1
        r = ball.loc[int(fkey)]
        if r.state == "unknown":
            print(f"  frame {int(fkey):5d}: MISS (unknown)")
            continue
        d = float(np.hypot(r.x - xy[0], r.y - xy[1]))
        ok = d <= tol_px
        hits += ok
        print(f"  frame {int(fkey):5d}: {'OK  ' if ok else 'MISS'} {d:6.1f} px ({r.state})")
    rate = hits / n if n else 0.0
    print(f"\nball correct in {hits}/{n} frames where visible = {rate:.0%} "
          f"(tolerance {tol_px:.0f} px, target >= {target:.0%})")
    print("RESULT:", "PASS" if rate >= target else "FAIL")
    return 0


def eval_events(video: str, cfg: dict, tol_s: float) -> int:
    """Precision/recall of passes, interceptions and tackles against a hand
    count in data/<name>_events_gt.json:
        {"events": [{"time_s": 7.1, "type": "pass", "team": "Man City"}, ...]}
    A detection matches an unmatched hand-counted event of the same type and
    team within tol_s seconds. Raw counts are printed beside every rate."""
    name = os.path.splitext(os.path.basename(video))[0]
    gt_path = os.path.join(cfg["paths"]["data_dir"], f"{name}_events_gt.json")
    st_path = os.path.join(cfg["paths"]["output_dir"], f"{name}_stats.json")
    if not os.path.exists(gt_path):
        print(f"No hand count at {gt_path}. Watch the clip and write each pass, "
              "interception and tackle there as {\"events\": [{\"time_s\": .., "
              "\"type\": \"pass\", \"team\": \"Man City\"}]}.", file=sys.stderr)
        return 2
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)["events"]
    with open(st_path, "r", encoding="utf-8") as f:
        det = json.load(f)["events"]
    for kind in ("pass", "interception", "tackle"):
        g = [e for e in gt if e["type"] == kind]
        d = [e for e in det if e["type"] == kind]
        used, tp = set(), 0
        for e in d:
            for i, h in enumerate(g):
                if i not in used and h["team"] == e["team"] and abs(h["time_s"] - e["time_s"]) <= tol_s:
                    used.add(i)
                    tp += 1
                    break
        p = f"{tp}/{len(d)}" + (f" = {tp / len(d):.0%}" if d else "")
        r = f"{tp}/{len(g)}" + (f" = {tp / len(g):.0%}" if g else "")
        print(f"{kind:<13} precision {p:<12} recall {r}")
    print(f"(match window +/-{tol_s} s; few events in a short clip - read the raw counts)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["minimap", "ball", "events"])
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--target-m", type=float, default=2.0)
    ap.add_argument("--ball-tol-px", type=float, default=15.0)
    ap.add_argument("--ball-target", type=float, default=0.80)
    ap.add_argument("--event-tol-s", type=float, default=1.0)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.what == "ball":
        return eval_ball(args.video, cfg, args.ball_tol_px, args.ball_target)
    if args.what == "events":
        return eval_events(args.video, cfg, args.event_tol_s)
    return eval_minimap(args.video, cfg, args.target_m)


if __name__ == "__main__":
    sys.exit(main())
