"""Stage 2 (part): ball control, possession and events (CPU).

Every number comes from one signal: which player controls the ball.

Control  : the ball is within `control_height_ratio` player heights of a
           player's feet (box bottom-centre) for at least
           `control_min_seconds`. Measured in the image, not on the minimap:
           the homography assumes the ball is on the ground.
Possession: a team's controlled time / both teams' controlled time; loose
           and unknown time is excluded.
At each change of control (A -> B), with d = ball travel from A's release
to B's first touch:
  teammate, d >= pass_min_m      -> pass
  teammate, d <  pass_min_m      -> nothing (guards against ID swaps)
  opponent, d >= pass_min_m      -> interception
  opponent, d <  pass_min_m      -> tackle
  ball missing > max_ball_missing_seconds in between -> nothing
Events are timed at the release (the end of A's control).

Distances use the minimap homography when valid at both ends; otherwise a
local scale from the players' on-screen heights (approximate, and flagged).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .pitch import homography_of, project


@dataclass
class Segment:
    track_id: int
    team: str
    start: int      # first frame
    end: int        # last frame


def controller_per_frame(tracks: pd.DataFrame, teams: pd.DataFrame,
                         ball: pd.DataFrame, ecfg: dict[str, Any]) -> pd.Series:
    """Track id controlling the ball in each frame, or -1."""
    eligible = teams[teams.role.isin(["player", "goalkeeper"]) & (teams.team != "")]
    ok_ids = set(eligible.track_id.astype(int))
    t = tracks[tracks.track_id.isin(ok_ids)]
    b = ball.set_index("frame")
    ctrl = pd.Series(-1, index=ball.frame.to_numpy(), dtype=int)
    thr = ecfg["control_height_ratio"]
    for fi, g in t.groupby("frame"):
        if fi not in b.index or b.at[fi, "state"] == "unknown":
            continue
        bx, by = b.at[fi, "x"], b.at[fi, "y"]
        fx = ((g.x1 + g.x2) / 2).to_numpy()
        fy = g.y2.to_numpy()
        h = (g.y2 - g.y1).to_numpy()
        ratio = np.hypot(fx - bx, fy - by) / np.maximum(h, 1.0)
        k = int(np.argmin(ratio))
        if ratio[k] <= thr:
            ctrl.at[fi] = int(g.track_id.to_numpy()[k])
    return ctrl


def control_segments(ctrl: pd.Series, team_of: dict[int, str], fps: float,
                     ecfg: dict[str, Any]) -> list[Segment]:
    """Runs of one controller lasting >= control_min_seconds. Short dropouts
    (<= control_gap_seconds) inside a run are bridged."""
    min_len = max(1, int(round(ecfg["control_min_seconds"] * fps)))
    gap_tol = int(round(ecfg["control_gap_seconds"] * fps))
    frames, ids = ctrl.index.to_numpy(), ctrl.to_numpy()
    runs: list[list[int]] = []          # [track, start, end]
    for f, tid in zip(frames, ids):
        if tid < 0:
            continue
        if runs and runs[-1][0] == tid and f - runs[-1][2] - 1 <= gap_tol:
            runs[-1][2] = f
        else:
            runs.append([tid, f, f])
    segs = [Segment(int(t), team_of[int(t)], int(s), int(e))
            for t, s, e in runs if e - s + 1 >= min_len]
    return _remove_contests(segs, fps, ecfg)


def _remove_contests(segs: list[Segment], fps: float,
                     ecfg: dict[str, Any]) -> list[Segment]:
    """A -> B -> A where B's spell is short is a contested ball that A kept
    (a duel), not two changes of control: drop B and merge the two A spells.
    Added after the first event review showed duels counted as two tackles."""
    max_len = ecfg["contest_max_seconds"] * fps
    changed = True
    while changed:
        changed = False
        for k in range(1, len(segs) - 1):
            a, b, c = segs[k - 1], segs[k], segs[k + 1]
            if (a.track_id == c.track_id != b.track_id
                    and b.end - b.start + 1 <= max_len):
                segs = segs[:k - 1] + [Segment(a.track_id, a.team, a.start, c.end)] + segs[k + 2:]
                changed = True
                break
    return segs


def _feet(tracks: pd.DataFrame, frame: int, tid: int, ball: pd.DataFrame) -> np.ndarray:
    r = tracks[(tracks.frame == frame) & (tracks.track_id == tid)]
    if len(r):
        return np.array([(r.x1.iloc[0] + r.x2.iloc[0]) / 2, r.y2.iloc[0]], float)
    return ball.loc[frame, ["x", "y"]].to_numpy(float)   # player box missing: use the ball


def _ball_distance_m(ball: pd.DataFrame, f0: int, f1: int, homs: pd.DataFrame | None,
                     tracks: pd.DataFrame, a: int, b: int, ecfg: dict[str, Any]):
    """How far the ball travelled from passer to receiver, in metres, and how
    it was measured. Measured from the passer's feet at release to the
    receiver's feet at the first touch: measuring the ball at the edges of
    the two control zones would cut up to two control radii off every pass."""
    p0 = _feet(tracks, f0, a, ball)
    p1 = _feet(tracks, f1, b, ball)
    if homs is not None:
        hv = homs.set_index("frame")
        if hv.at[f0, "valid"] and hv.at[f1, "valid"]:
            q0 = project(homography_of(hv.loc[f0]), p0)[0]
            q1 = project(homography_of(hv.loc[f1]), p1)[0]
            return float(np.hypot(*(q1 - q0))), "homography"
    # Fallback: local scale from the two players' on-screen heights. Travel
    # towards/away from the camera is foreshortened on screen, so vertical
    # image distance is scaled by the same assumed factor the speed uses.
    ha = tracks[(tracks.frame == f0) & (tracks.track_id == a)]
    hb = tracks[(tracks.frame == f1) & (tracks.track_id == b)]
    hs = [float((r.y2 - r.y1).iloc[0]) for r in (ha, hb) if len(r)]
    px_per_m = (np.mean(hs) if hs else 80.0) / ecfg["player_height_m"]
    d = p1 - p0
    return float(np.hypot(d[0], d[1] * ecfg["depth_factor"]) / px_per_m), "player-height scale"


def detect_events(tracks: pd.DataFrame, teams: pd.DataFrame, ball: pd.DataFrame,
                  homs: pd.DataFrame | None, fps: float, cfg: dict[str, Any]):
    ecfg = dict(cfg["events"], depth_factor=cfg["speed"]["approx_depth_factor"])
    team_of = {int(r.track_id): r.team for r in teams.itertuples(index=False)}
    ctrl = controller_per_frame(tracks, teams, ball, ecfg)
    segs = control_segments(ctrl, team_of, fps, ecfg)
    b = ball.set_index("frame")
    max_missing = int(round(ecfg["max_ball_missing_seconds"] * fps))

    events = []
    for A, B in zip(segs, segs[1:]):
        if A.track_id == B.track_id:
            continue
        between = b.loc[A.end + 1:B.start - 1, "state"]
        if (between == "unknown").sum() > max_missing:
            continue
        d, how = _ball_distance_m(b, A.end, B.start, homs, tracks,
                                  A.track_id, B.track_id, ecfg)
        same = A.team == B.team
        if same and d >= ecfg["pass_min_m"]:
            kind = "pass"
        elif same:
            continue                       # ID-swap guard
        elif d >= ecfg["pass_min_m"]:
            kind = "interception"
        else:
            kind = "tackle"
        events.append({"type": kind, "team": B.team if kind != "pass" else A.team,
                       "time_s": round(A.end / fps, 2), "frame": A.end,
                       "from_track": A.track_id, "from_team": A.team,
                       "to_track": B.track_id, "to_team": B.team,
                       "distance_m": round(d, 1), "distance_method": how})
    return ctrl, segs, events


def summarise(segs: list[Segment], events: list[dict], names: list[str],
              n_frames: int, fps: float, upto_frame: int | None = None) -> dict:
    """Stats up to (and including) `upto_frame`; whole clip when None."""
    end = n_frames - 1 if upto_frame is None else upto_frame
    ctrl_s = {n: 0.0 for n in names}
    for s in segs:
        if s.start > end:
            continue
        ctrl_s[s.team] = ctrl_s.get(s.team, 0.0) + (min(s.end, end) - s.start + 1) / fps
    total = sum(ctrl_s.values())
    poss = {n: (round(100 * ctrl_s[n] / total, 1) if total else None) for n in names}
    ev = [e for e in events if e["frame"] <= end]
    count = lambda k, n: sum(1 for e in ev if e["type"] == k and e["team"] == n)  # noqa: E731
    return {"possession_pct": poss,
            "controlled_seconds": {n: round(ctrl_s[n], 2) for n in names},
            "passes": {n: count("pass", n) for n in names},
            "interceptions": {n: count("interception", n) for n in names},
            "tackles": {n: count("tackle", n) for n in names}}


def run_events(video_name: str, tracks, teams, ball, homs, info, cfg,
               stats_path: str) -> tuple[pd.Series, list[Segment], list[dict]]:
    names = [k["name"] for k in cfg["teams"]["kits"]]
    ctrl, segs, events = detect_events(tracks, teams, ball, homs, info.fps, cfg)
    stats = summarise(segs, events, names, info.n_frames, info.fps)
    methods = sorted({e["distance_method"] for e in events})
    out = {"video": video_name, "duration_s": round(info.n_frames / info.fps, 2),
           "fps": info.fps, **stats,
           "loose_or_unknown_seconds": round(info.n_frames / info.fps
                                             - sum(stats["controlled_seconds"].values()), 2),
           "distance_methods_used": methods,
           "events": events,
           "notes": ["Counts are measured by the pipeline, not checked against a "
                     "hand count unless stated in the README.",
                     "'player-height scale' distances are approximate (no minimap "
                     "calibration in those frames)."]}
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[events] {len(segs)} control spells, {len(events)} events -> {stats_path}")
    print(f"[events]   possession {stats['possession_pct']} | passes {stats['passes']} | "
          f"interceptions {stats['interceptions']} | tackles {stats['tackles']}")
    return ctrl, segs, events
