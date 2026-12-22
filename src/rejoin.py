"""Stage 2 (part): rejoin broken tracks into one ID per player (CPU).

The tracker gives a player a new ID when they are hidden behind someone and
reappear. This is the plan's fallback: "rejoin broken tracks by position,
time gap and team".

A track A that ends can continue as a track B that starts later when:
  * same team and role (players with players, keepers with keepers,
    officials with officials);
  * B starts within `max_gap_seconds` of A's end (or overlaps it by at most
    `max_overlap_seconds`, when the tracker spawned B before dropping A);
  * B's start is where A could have run to: the distance, after removing the
    camera's pan, is at most `base_heights + run_heights_per_s * gap` player
    heights (A's last velocity is extrapolated, and the closer of the moving
    and stationary predictions is used);
  * the two box heights agree within `max_height_change`.
Candidate links are taken cheapest first, and a link is refused if it would
make one player appear twice at the same moment.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def camera_pan(tracks: pd.DataFrame, n_frames: int) -> np.ndarray:
    """Cumulative image shift (x, y) per frame, from the median frame-to-frame
    motion of all tracked feet. Players' own runs mostly cancel out in the
    median; the camera's pan does not."""
    t = tracks.assign(fx=(tracks.x1 + tracks.x2) / 2, fy=tracks.y2)
    piv = t.pivot_table(index="frame", columns="track_id", values=["fx", "fy"])
    d = piv.diff()
    step = np.zeros((n_frames, 2))
    if len(d):
        mx = d["fx"].median(axis=1).fillna(0.0)
        my = d["fy"].median(axis=1).fillna(0.0)
        step[mx.index.to_numpy().astype(int)] = np.stack([mx, my], axis=1)
    return np.cumsum(step, axis=0)


def _ends(tracks: pd.DataFrame, pan: np.ndarray, fps: float, vel_s: float):
    """Per track: first/last frame, start/end feet in pan-free coordinates,
    end velocity (px/frame, pan-free) and box heights at both ends."""
    k = max(2, int(round(vel_s * fps)))
    out = {}
    for tid, g in tracks.groupby("track_id"):
        g = g.sort_values("frame")
        f = g.frame.to_numpy()
        feet = np.stack([((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()], 1) - pan[f]
        h = (g.y2 - g.y1).to_numpy()
        tail = slice(max(0, len(f) - k), len(f))
        if len(f) >= 2 and f[-1] > f[tail][0]:
            v = (feet[-1] - feet[tail][0]) / (f[-1] - f[tail][0])
        else:
            v = np.zeros(2)
        out[int(tid)] = dict(start=int(f[0]), end=int(f[-1]), p0=feet[0], p1=feet[-1],
                             v=v, h0=float(np.median(h[:k])), h1=float(np.median(h[-k:])))
    return out


def rejoin(tracks: pd.DataFrame, teams: pd.DataFrame, n_frames: int, fps: float,
           cfg: dict[str, Any]) -> dict[int, int]:
    """Return {track_id: player_id}; player_id is the chain's earliest track."""
    rc = cfg["rejoin"]
    pan = camera_pan(tracks, n_frames)
    info = _ends(tracks, pan, fps, rc["velocity_seconds"])
    group = {}
    for r in teams.itertuples(index=False):
        if r.role in ("player", "goalkeeper"):
            group[int(r.track_id)] = f"{r.role}:{r.team}"
        elif r.role == "referee":
            group[int(r.track_id)] = "referee"
    max_gap = rc["max_gap_seconds"] * fps
    max_ovl = rc["max_overlap_seconds"] * fps

    cands = []
    ids = [t for t in info if t in group]
    for a in ids:
        A = info[a]
        for b in ids:
            if a == b or group[a] != group[b]:
                continue
            B = info[b]
            gap = B["start"] - A["end"]
            if gap < -max_ovl or gap > max_gap or B["end"] <= A["end"]:
                continue
            h = (A["h1"] + B["h0"]) / 2
            if abs(A["h1"] - B["h0"]) / max(A["h1"], B["h0"]) > rc["max_height_change"]:
                continue
            g = max(gap, 0)
            moving = A["p1"] + A["v"] * g
            d = min(np.linalg.norm(B["p0"] - moving), np.linalg.norm(B["p0"] - A["p1"])) / h
            limit = rc["base_heights"] + rc["run_heights_per_s"] * g / fps
            if d > limit:
                continue
            cands.append((d / limit + rc["gap_cost_per_s"] * g / fps, a, b))

    cands.sort()
    nxt, prv = {}, {}
    chain_of = {t: [t] for t in info}

    def span(ch):
        return min(info[t]["start"] for t in ch), max(info[t]["end"] for t in ch)

    def clash(ca, cb):
        # Overlap beyond the allowed hand-over between any two members.
        for x in ca:
            for y in cb:
                lo = max(info[x]["start"], info[y]["start"])
                hi = min(info[x]["end"], info[y]["end"])
                if hi - lo > max_ovl:
                    return True
        return False

    for _, a, b in cands:
        if a in nxt or b in prv:
            continue
        ca, cb = chain_of[a], chain_of[b]
        if ca is cb or clash(ca, cb):
            continue
        nxt[a], prv[b] = b, a
        merged = ca + cb
        for t in merged:
            chain_of[t] = merged
    mapping = {}
    for t, ch in chain_of.items():
        mapping[t] = min(ch, key=lambda x: info[x]["start"])
    return mapping


def apply_mapping(tracks: pd.DataFrame, teams: pd.DataFrame,
                  mapping: dict[int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Relabel tracks with player IDs. Where two members of a chain overlap
    for a few frames at a hand-over, keep the later member's box. Each
    player's role/team comes from its longest member."""
    t = tracks.copy()
    t["member"] = t.track_id
    t["track_id"] = t.track_id.map(lambda x: mapping.get(int(x), int(x)))
    t = t.sort_values(["frame", "member"]).drop_duplicates(["frame", "track_id"], keep="last")
    length = tracks.groupby("track_id").size()
    tm = teams.copy()
    tm["length"] = tm.track_id.map(length).fillna(0)
    tm["player_id"] = tm.track_id.map(lambda x: mapping.get(int(x), int(x)))
    tm = tm.sort_values("length", ascending=False).drop_duplicates("player_id")
    tm = tm.assign(track_id=tm.player_id).drop(columns=["player_id", "length"])
    return t.drop(columns=["member"]).reset_index(drop=True), tm.reset_index(drop=True)
