"""analyze.py - run the three-stage football analytics pipeline.

Usage:
    python analyze.py data/match.mp4
    python analyze.py data/match.mp4 --force       # ignore caches
    python analyze.py data/match.mp4 --stage teams # stop after a stage

Stages:
    1. detect / landmarks (GPU) -> detections.parquet, keypoints.parquet
    2. track, ball, homography, teams, events, speed (CPU)
    3. render (NVENC)           -> outputs/<name>_annotated.mp4
                                   outputs/<name>_stats.json

Every stage is cached and reruns only when its config section or its input
changes (or with --force). Player names live in outputs/<name>/names.json
({"<track id>": "Name"}); editing them reruns only the render.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable

import pandas as pd
import yaml

from src.ball import run_ball
from src.autopin import available as autopin_available
from src.autopin import choose_anchor, gated_candidates, run_autopin_candidates
from src.calib import anchor_mode, load_anchor, run_calibration
from src.camera import run_camera
from src.detect import run_detection
from src.events import run_events
from src.pitch import run_homography, run_landmarks, run_positions
from src.rejoin import apply_mapping, camera_pan, rejoin
from src.render import run_render
from src.speed import compute_speeds, compute_speeds_approx
from src.teams import run_teams
from src.track import run_tracking
from src.video import probe

STAGES = ["detect", "track", "teams", "render"]
Progress = Callable[[str, float], None]   # (stage label, fraction 0..1)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths_for(video: str, cfg: dict) -> dict[str, str]:
    name = os.path.splitext(os.path.basename(video))[0]
    out_dir = cfg["paths"]["output_dir"]
    work = os.path.join(out_dir, name)
    p = {k: os.path.join(work, f"{k}.parquet") for k in
         ("detections", "tracks", "teams", "keypoints", "homography", "positions", "ball")}
    p.update(name=name, work=work, names=os.path.join(work, "names.json"),
             camera=os.path.join(work, "camera.npz"),            # camera motion + line masks
             anchor=os.path.join(work, "calib.json"),            # clicked pitch points / off
             autopin=os.path.join(work, "autopin.parquet"),      # PnLCalib candidates
             anchor_used=os.path.join(work, "anchor_used.json"), # how the pitch was pinned
             thumb=os.path.join(work, "calib_frame.jpg"),
             players=os.path.join(work, "players.parquet"),     # tracks, one ID per player
             roles=os.path.join(work, "roles.parquet"),         # team/role per player ID
             rejoin=os.path.join(work, "rejoin.json"),
             video_out=os.path.join(out_dir, f"{name}_annotated.mp4"),
             stats=os.path.join(out_dir, f"{name}_stats.json"))
    return p


def load_names(path: str, mapping: dict | None = None) -> dict[str, str]:
    """Names keyed by player ID. Names given to an ID that has since been
    joined into another player carry over to that player's ID (an explicit
    name on the player ID itself wins)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = {str(k): str(v).strip() for k, v in json.load(f).items() if str(v).strip()}
    if not mapping:
        return raw
    out: dict[str, str] = {}
    for k, v in raw.items():
        pid = str(mapping.get(int(k), int(k))) if k.isdigit() else k
        if pid not in out or k == pid:
            out[pid] = v
    return out


def load_mapping(path: str) -> dict[int, int]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return {int(k): int(v) for k, v in json.load(f).items()}
    return {}


class Timer:
    def __init__(self):
        self.t0 = self.t = time.perf_counter()
        self.laps: dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.laps[name] = now - self.t
        print(f"[time] {name}: {now - self.t:.1f}s")
        self.t = now

    def total(self) -> float:
        return time.perf_counter() - self.t0


def run_side_by_side(jobs: dict[str, Callable], say: Callable[[float], None],
                     timer: Timer) -> dict:
    """Run independent stages at the same time on threads (the heavy parts
    are OpenCV and PyTorch, which release the GIL). Each job gets a `tick`
    callback for its own 0..1 progress; only this (main) thread reports
    progress, since the Streamlit UI must be updated from its own thread.
    Exceptions are re-raised here."""
    frac = {k: 0.0 for k in jobs}
    t0 = time.perf_counter()

    def wrap(name, fn):
        def tick(f):
            frac[name] = float(f)
        def run():
            r = fn(tick)
            frac[name] = 1.0
            print(f"[time]   {name} finished after {time.perf_counter() - t0:.1f}s")
            return r
        return run

    with ThreadPoolExecutor(len(jobs)) as pool:
        futs = {pool.submit(wrap(k, fn)): k for k, fn in jobs.items()}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            say(sum(frac.values()) / len(frac))
            for f in done:
                f.result()        # raise early
        out = {futs[f]: f.result() for f in futs}
    timer.lap("+".join(jobs))
    return out


def run_pipeline(video: str, cfg: dict, force: bool = False, stage: str = "all",
                 progress: Progress | None = None) -> dict:
    """Run everything up to `stage`; returns paths, timings and results."""
    say = progress or (lambda label, frac: None)
    p = paths_for(video, cfg)
    last = STAGES.index(stage) if stage != "all" else len(STAGES) - 1
    timer = Timer()
    info = probe(video)
    res: dict = {"paths": p, "info": info}

    # Stage 1 (GPU): players + ball, then pitch landmarks - one model at a time.
    say("Spotting players and the ball", 0.0)
    detections = run_detection(video, cfg, p["detections"], force=force,
                               progress=lambda i, n: say("Spotting players and the ball", i / n))
    timer.lap("detect")
    say("Finding the pitch lines", 0.0)
    kps = run_landmarks(video, cfg, p["keypoints"], force=force,
                        progress=lambda i, n: say("Finding the pitch lines", i / n))
    timer.lap("landmarks")
    # Next, side by side (independent of each other, all need only the
    # detections): the automatic pitch pin on the GPU (PnLCalib, the only
    # model loaded now), camera motion + line masks on the CPU threads, and
    # the ball path. Candidates are computed also with clicked points: they
    # re-anchor the tracker where it drifts.
    mode = anchor_mode(p["anchor"]) if cfg["calibration"].get("enabled", True) else "off"
    want_pin = mode != "off" and autopin_available(cfg)
    anchor = load_anchor(p["anchor"]) if mode == "user" else None
    cam_for_track = cfg["track"]["gmc_method"] == "camera"
    want_cam = cfg["calibration"].get("enabled", True) and (
        anchor is not None or want_pin or cam_for_track)
    if last < STAGES.index("track"):
        if want_pin:
            run_autopin_candidates(video, cfg, p["autopin"], force=force)
            timer.lap("autopin")
        return res
    jobs = {}
    if want_pin:
        jobs["autopin"] = lambda tick: run_autopin_candidates(video, cfg, p["autopin"], force=force,
                                                              progress=tick)
    if want_cam:
        jobs["camera"] = lambda tick: run_camera(video, detections, cfg, p["camera"], p["detections"],
                                                 force=force, progress=tick)
    jobs["ball"] = lambda tick: run_ball(video, detections, cfg, p["ball"], p["detections"], force=force)
    out = run_side_by_side(jobs, lambda f: say("Finding the pitch lines", f), timer)
    cands, cam, ball = out.get("autopin"), out.get("camera"), out["ball"]

    # Stage 2 (CPU)
    say("Following every player", 0.0)
    tracks = run_tracking(video, detections, cfg, p["tracks"], p["detections"], force=force,
                          cam=cam, cam_path=p["camera"])
    timer.lap("track")
    homs = None
    if cam is not None and (anchor is not None or cands is not None):
        say("Mapping the pitch", 0.0)
        good = gated_candidates(cands, cam, cfg)
        if anchor is None:                       # automatic pin
            anchor = choose_anchor(good, 0 if cands is None else len(cands))
        res["anchor"] = anchor
        with open(p["anchor_used"], "w", encoding="utf-8") as f:   # for the app's notes
            json.dump({k: v for k, v in (anchor or {"source": "none"}).items()
                       if k != "homography"} | {"reanchor_candidates": len(good)}, f)
        homs = run_calibration(video, cam, anchor, info, cfg, p["homography"],
                               p["camera"], force=force, reanchors=good)
    elif kps is not None:   # landmark model only (off by default: it failed its test)
        say("Mapping the pitch", 0.5)
        homs = run_homography(video, kps, cfg, p["homography"], p["keypoints"], force=force)
    else:
        why = {"off": "turned off for this clip",
               "auto": "not pinned, and automatic pinning (PnLCalib) is not installed"}.get(mode, "")
        print(f"[calib] minimap off ({why}) - speeds approximate. "
              "Pin it in the app or run tools/calibrate.py.")
        for stale in (p["homography"], p["anchor_used"]):
            if os.path.exists(stale):
                os.remove(stale)
    positions = run_positions(tracks, homs, cfg)
    if positions is not None:
        # Rewrite only on change, so the teams cache stays valid.
        if not (os.path.exists(p["positions"])
                and pd.read_parquet(p["positions"]).equals(positions)):
            positions.to_parquet(p["positions"], index=False)
    elif os.path.exists(p["positions"]):
        os.remove(p["positions"])  # stale positions from an older model
    timer.lap("homography")
    if last < STAGES.index("teams"):
        return res

    say("Sorting out the teams", 0.0)
    teams = run_teams(video, tracks, cfg, p["teams"], p["tracks"], force=force,
                      pos_path=p["positions"])
    timer.lap("teams")

    # One ID per player: stitch tracks broken by occlusion (plan's fallback).
    say("Sorting out the teams", 0.6)
    mapping = rejoin(tracks, teams, info.n_frames, info.fps, cfg)
    tracks, teams = apply_mapping(tracks, teams, mapping)
    tracks.to_parquet(p["players"], index=False)
    teams.to_parquet(p["roles"], index=False)
    with open(p["rejoin"], "w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in mapping.items()}, f)
    if positions is not None:
        positions = (positions.assign(track_id=positions.track_id.map(lambda x: mapping.get(int(x), int(x))))
                     .drop_duplicates(["frame", "track_id"], keep="last").reset_index(drop=True))
    n_ids = int(teams.role.isin(["player", "goalkeeper"]).sum())
    print(f"[rejoin] {len(mapping) - len(set(mapping.values()))} track breaks joined -> {n_ids} player IDs")
    timer.lap("rejoin")

    say("Counting passes and possession", 0.5)
    ctrl, segs, events = run_events(p["name"], tracks, teams, ball, homs, info, cfg, p["stats"])
    if positions is not None:
        speeds = compute_speeds(positions, info.fps, cfg)
    else:   # no pitch model: approximate speed from player height
        speeds = compute_speeds_approx(tracks, camera_pan(tracks, info.n_frames), info.fps, cfg)
    timer.lap("events")
    res.update(tracks=tracks, teams=teams, ball=ball, homs=homs, positions=positions,
               segs=segs, events=events, speeds=speeds, ctrl=ctrl, mapping=mapping)
    if last < STAGES.index("render"):
        return res

    # Stage 3
    say("Drawing the overlays", 0.0)
    run_render(video, tracks, cfg, p["video_out"], teams=teams, homs=homs,
               positions=positions, ball=ball, segs=segs, events=events,
               speeds=speeds, names=load_names(p["names"], mapping),
               progress=lambda i, n: say("Drawing the overlays", i / n))
    timer.lap("render")
    res["timings"] = dict(timer.laps, total=timer.total())
    print(f"[time] TOTAL: {timer.total():.1f}s  ->  {p['video_out']}")
    say("Done", 1.0)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Football video analytics pipeline")
    parser.add_argument("video", help="Path to the input .mp4")
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--force", action="store_true", help="Ignore cached stage outputs")
    parser.add_argument("--stage", choices=STAGES + ["all"], default="all",
                        help="Run up to and including this stage")
    args = parser.parse_args()
    if not os.path.exists(args.video):
        print(f"Input video not found: {args.video}", file=sys.stderr)
        return 2
    run_pipeline(args.video, load_config(args.config), force=args.force, stage=args.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
