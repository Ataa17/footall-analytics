"""analyze.py - run the three-stage football analytics pipeline.

Usage:
    python analyze.py data/match.mp4
    python analyze.py data/match.mp4 --force       # ignore caches
    python analyze.py data/match.mp4 --stage detect

Stages:
    1. detect  (GPU)  -> outputs/<name>/detections.parquet
    2. track   (CPU)  -> outputs/<name>/tracks.parquet
       teams   (CPU)  -> outputs/<name>/teams.parquet
    3. render         -> outputs/<name>_annotated.mp4

Each stage is cached and reruns only when its config section or its input
changes (or with --force).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd
import yaml

from src.ball import run_ball
from src.detect import run_detection
from src.pitch import run_homography, run_landmarks, run_positions
from src.track import run_tracking
from src.teams import run_teams
from src.render import run_render


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Football video analytics pipeline")
    parser.add_argument("video", help="Path to the input .mp4")
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--force", action="store_true", help="Ignore cached stage outputs")
    parser.add_argument("--stage", choices=["detect", "track", "teams", "render", "all"],
                        default="all", help="Run up to and including this stage")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Input video not found: {args.video}", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    name = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = cfg["paths"]["output_dir"]
    work_dir = os.path.join(out_dir, name)
    det_path = os.path.join(work_dir, "detections.parquet")
    trk_path = os.path.join(work_dir, "tracks.parquet")
    team_path = os.path.join(work_dir, "teams.parquet")
    kp_path = os.path.join(work_dir, "keypoints.parquet")
    hom_path = os.path.join(work_dir, "homography.parquet")
    pos_path = os.path.join(work_dir, "positions.parquet")
    ball_path = os.path.join(work_dir, "ball.parquet")
    annotated = os.path.join(out_dir, f"{name}_annotated.mp4")

    order = ["detect", "track", "teams", "render"]
    last = order.index(args.stage) if args.stage != "all" else len(order) - 1
    timer = Timer()

    # Stage 1 (GPU): players, then pitch landmarks - one model at a time.
    detections = run_detection(args.video, cfg, det_path, force=args.force)
    timer.lap("detect")
    kps = run_landmarks(args.video, cfg, kp_path, force=args.force)
    timer.lap("landmarks")
    if last < order.index("track"):
        return 0

    # Stage 2 (CPU)
    tracks = run_tracking(args.video, detections, cfg, trk_path, det_path,
                          force=args.force)
    timer.lap("track")
    ball = run_ball(args.video, detections, cfg, ball_path, det_path, force=args.force)
    timer.lap("ball")
    homs = run_homography(args.video, kps, cfg, hom_path, kp_path, force=args.force)
    positions = run_positions(tracks, homs, cfg)
    if positions is not None:
        # Rewrite only on change, so the teams cache stays valid.
        if not (os.path.exists(pos_path)
                and pd.read_parquet(pos_path).equals(positions)):
            positions.to_parquet(pos_path, index=False)
    elif os.path.exists(pos_path):
        os.remove(pos_path)  # stale positions from an older model
    timer.lap("homography")
    if last < order.index("teams"):
        return 0

    teams = run_teams(args.video, tracks, cfg, team_path, trk_path,
                      force=args.force, pos_path=pos_path)
    timer.lap("teams")
    if last < order.index("render"):
        return 0

    # Stage 3
    run_render(args.video, tracks, cfg, annotated, teams=teams,
               homs=homs, positions=positions, ball=ball)
    timer.lap("render")
    print(f"[time] TOTAL: {timer.total():.1f}s  ->  {annotated}")
    return 0


class Timer:
    def __init__(self):
        self.t0 = self.t = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        print(f"[time] {name}: {now - self.t:.1f}s")
        self.t = now

    def total(self) -> float:
        return time.perf_counter() - self.t0


if __name__ == "__main__":
    sys.exit(main())
