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

import yaml

from src.detect import run_detection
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
    annotated = os.path.join(out_dir, f"{name}_annotated.mp4")

    order = ["detect", "track", "teams", "render"]
    last = order.index(args.stage) if args.stage != "all" else len(order) - 1

    t0 = time.perf_counter()

    # Stage 1
    detections = run_detection(args.video, cfg, det_path, force=args.force)
    t_detect = time.perf_counter()
    print(f"[time] detect: {t_detect - t0:.1f}s")
    if last < order.index("track"):
        return 0

    # Stage 2
    tracks = run_tracking(args.video, detections, cfg, trk_path, det_path,
                          force=args.force)
    t_track = time.perf_counter()
    print(f"[time] track: {t_track - t_detect:.1f}s")
    if last < order.index("teams"):
        return 0

    teams = run_teams(args.video, tracks, cfg, team_path, trk_path, force=args.force)
    t_teams = time.perf_counter()
    print(f"[time] teams: {t_teams - t_track:.1f}s")
    if last < order.index("render"):
        return 0

    # Stage 3
    run_render(args.video, tracks, cfg, annotated, teams=teams)
    t_render = time.perf_counter()
    print(f"[time] render: {t_render - t_teams:.1f}s")
    print(f"[time] TOTAL: {t_render - t0:.1f}s  ->  {annotated}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
