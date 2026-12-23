"""Stage 2 (part): team, goalkeeper and referee assignment (CPU).

For every track:
  1. Sample the box every `sample_seconds`, skipping tiny boxes and boxes
     that overlap another player (their colours would mix).
  2. Crop the torso, drop grass-coloured pixels, and take the most frequent
     colour of what is left (quantised Lab bins).
  3. Take the median of the samples: one colour per track, so the team label
     can never flicker within a track.

Then across tracks:
  - dark, nearly colourless tracks are referees (officials);
  - the rest are split into two kits with k-means, ignoring colour outliers;
  - the clusters are named by the nearest reference kit colour in config;
  - outliers (goalkeepers, stewards) join the team whose players are nearest
    on average, at most one goalkeeper per team at a time; extras are "other";
  - `overrides` in config win over everything.

Writes teams.parquet: one row per track.
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .video import probe

ROLE_PLAYER = "player"
ROLE_GK = "goalkeeper"
ROLE_REF = "referee"
ROLE_OTHER = "other"


# --- colour features -------------------------------------------------------

def bgr_to_lab(bgr) -> np.ndarray:
    px = np.uint8([[list(bgr)]])
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def chroma(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    return np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)


def dominant_lab(frame: np.ndarray, box, tcfg: dict[str, Any]):
    """Most frequent torso colour (Lab) in `box`, ignoring grass.

    Returns (lab, n_pixels_used, dark_fraction) or (None, 0, 0.0) if the crop
    is empty. dark_fraction is the share of non-grass torso pixels darker than
    `dark_v` (HSV value): high for black referee kits.
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    t = tcfg["torso"]
    cx1 = int(max(0, x1 + t["left"] * bw))
    cx2 = int(min(w_img, x1 + t["right"] * bw))
    cy1 = int(max(0, y1 + t["top"] * bh))
    cy2 = int(min(h_img, y1 + t["bottom"] * bh))
    if cx2 <= cx1 or cy2 <= cy1:
        return None, 0, 0.0
    crop = frame[cy1:cy2, cx1:cx2]

    g = tcfg["grass_hsv"]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = ((hsv[:, 0] >= g["h_min"]) & (hsv[:, 0] <= g["h_max"])
             & (hsv[:, 1] >= g["s_min"]) & (hsv[:, 2] >= g["v_min"]))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    keep = ~grass
    if keep.sum() < tcfg["min_pixels"]:
        keep = np.ones(len(lab), dtype=bool)  # e.g. a green goalkeeper shirt
    px = lab[keep].astype(np.int32)
    dark_frac = float((hsv[keep, 2] < tcfg["referee"]["dark_v"]).mean())

    b = tcfg["color_bins"]
    q = np.stack([px[:, 0] // b["L"], px[:, 1] // b["a"], px[:, 2] // b["b"]], axis=1)
    codes = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    vals, counts = np.unique(codes, return_counts=True)
    winner = vals[np.argmax(counts)]
    return px[codes == winner].mean(axis=0), int(keep.sum()), dark_frac


# --- sampling --------------------------------------------------------------

def _pairwise_max_iou(boxes: np.ndarray) -> np.ndarray:
    n = len(boxes)
    if n < 2:
        return np.zeros(n)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    iou = inter / (area[:, None] + area[None, :] - inter + 1e-9)
    np.fill_diagonal(iou, 0.0)
    return iou.max(axis=1)


def plan_samples(tracks: pd.DataFrame, fps: float,
                 tcfg: dict[str, Any]) -> pd.DataFrame:
    """Choose which (frame, track) boxes to sample for colour."""
    df = tracks.copy()
    df["h"] = df["y2"] - df["y1"]
    df["overlap"] = 0.0
    for _, idx in df.groupby("frame").groups.items():
        boxes = df.loc[idx, ["x1", "y1", "x2", "y2"]].to_numpy()
        df.loc[idx, "overlap"] = _pairwise_max_iou(boxes)

    step = max(1, int(round(tcfg["sample_seconds"] * fps)))
    max_n = tcfg["max_samples_per_track"]
    chosen = []
    for tid, g in df.groupby("track_id"):
        g = g[g["h"] >= tcfg["min_box_height_px"]].sort_values("frame")
        if g.empty:
            continue
        clean = g[g["overlap"] <= tcfg["max_overlap_iou"]]
        pool = clean if len(clean) else g
        picked, last = [], -10 ** 9
        for row in pool.itertuples():
            if row.frame - last >= step:
                picked.append(row.Index)
                last = row.frame
        if len(picked) > max_n:
            keep = np.linspace(0, len(picked) - 1, max_n).round().astype(int)
            picked = [picked[i] for i in keep]
        chosen.extend(picked)
    return df.loc[chosen, ["frame", "track_id", "x1", "y1", "x2", "y2"]]


def extract_samples(video_path: str, plan: pd.DataFrame,
                    tcfg: dict[str, Any]) -> pd.DataFrame:
    """Read only the planned frames and compute one colour per sample."""
    by_frame = {f: g for f, g in plan.groupby("frame")}
    rows = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        last_needed = max(by_frame) if by_frame else -1
        frame_idx = 0
        while frame_idx <= last_needed:
            g = by_frame.get(frame_idx)
            if g is None:
                if not cap.grab():
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                for r in g.itertuples(index=False):
                    lab, n, dark = dominant_lab(frame, (r.x1, r.y1, r.x2, r.y2), tcfg)
                    if lab is not None:
                        rows.append((r.track_id, frame_idx, *lab, n, dark))
            frame_idx += 1
    finally:
        cap.release()
    return pd.DataFrame(rows, columns=["track_id", "frame", "L", "a", "b",
                                       "n_px", "dark_frac"])


# --- classification --------------------------------------------------------

def _kmeans2(x: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(x.astype(np.float32), 2, None, criteria,
                                    10, cv2.KMEANS_PP_CENTERS)
    return labels.ravel(), centers.astype(np.float64)


def _team_nearest_distance(gk_tid: int, team_tids: list[list[int]],
                           pos: pd.DataFrame, k: int) -> np.ndarray:
    """For each team: mean over frames of the GK's mean distance to that
    team's k nearest players in the frame. A team centroid misleads when the
    attacking side crowds the box; the nearest few defenders do not."""
    gk = pos[pos.track_id == gk_tid].set_index("frame")[["cx", "cy"]]
    out = np.full(len(team_tids), np.inf)
    for t, tids in enumerate(team_tids):
        members = pos[pos.track_id.isin(tids) & pos.frame.isin(gk.index)]
        per_frame = []
        for f, g in members.groupby("frame"):
            if len(g) < k:
                continue
            gx, gy = gk.loc[f, "cx"], gk.loc[f, "cy"]
            d = np.sort(np.hypot(g.cx.to_numpy() - gx, g.cy.to_numpy() - gy))[:k]
            per_frame.append(d.mean())
        if per_frame:
            out[t] = float(np.mean(per_frame))
    return out


def detector_roles(tracks: pd.DataFrame, role_classes: dict, min_share: float) -> pd.Series:
    """Per track, the role the detector gave it in most frames: "player",
    "goalkeeper" or "referee", or "" when no class reaches min_share (or the
    detector names no roles, e.g. stock COCO)."""
    if not role_classes or "cls" not in tracks.columns:
        return pd.Series(dtype=object)
    names = {int(k): v for k, v in role_classes.items()}
    lab = tracks.cls.map(lambda c: names.get(int(c), ROLE_PLAYER))
    share = lab.groupby(tracks.track_id).value_counts(normalize=True)
    out = {}
    for tid, g in share.groupby(level=0):
        role, s = g.droplevel(0).idxmax(), g.max()
        out[tid] = role if s >= min_share else ""
    return pd.Series(out, dtype=object)


def classify(feats: pd.DataFrame, samples: pd.DataFrame, tracks: pd.DataFrame,
             tcfg: dict[str, Any], positions: pd.DataFrame | None = None,
             det_roles: pd.Series | None = None) -> pd.DataFrame:
    """Assign role and team to each track from its colour, plus the
    detector's role votes (det_roles) where it clearly says goalkeeper or
    referee. Its "player" vote is not used to overrule colour."""
    kits = tcfg["kits"]
    names = [k["name"] for k in kits]
    df = feats.copy()
    df["chroma"] = chroma(df[["L", "a", "b"]].to_numpy())
    df["role"] = ROLE_PLAYER
    df["team"] = ""
    df["kit_dist"] = np.nan
    df["purity"] = np.nan
    det = (det_roles if det_roles is not None else pd.Series(dtype=object)).reindex(df.index).fillna("")
    df["det_role"] = det

    ref = tcfg["referee"]
    colour_ref = ((df["dark_frac"] >= ref["min_dark_frac"])
                  | ((df["L"] <= ref["max_L"]) & (df["chroma"] <= ref["max_chroma"])))
    # The detector's "player" label does not veto the colour rule: on the
    # development clip it called linesmen "player" in most of their frames.
    is_ref = (det == ROLE_REF) | colour_ref
    df.loc[is_ref, "role"] = ROLE_REF

    # Lightness changes with sun and shade far more than hue does, so it gets
    # a smaller weight in every colour distance below.
    w = np.array([tcfg["lightness_weight"], 1.0, 1.0])
    cand = df[~is_ref]
    x = cand[["L", "a", "b"]].to_numpy() * w
    if len(cand) >= 2:
        # k-means, then drop colour outliers and refit on clean kits.
        labels, centers = _kmeans2(x)
        dist = np.linalg.norm(x - centers[labels], axis=1)
        inlier = dist <= tcfg["outlier_distance"]
        if inlier.sum() >= 2:
            labels_in, centers = _kmeans2(x[inlier])
        all_d = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        labels = all_d.argmin(axis=1)
        dist = all_d.min(axis=1)

        # Name the clusters by the nearest reference kit (2x2 assignment).
        ref_lab = np.stack([bgr_to_lab(k["kit_bgr"]) for k in kits]) * w
        cost = np.linalg.norm(centers[:, None, :] - ref_lab[None, :, :], axis=2)
        perm = [0, 1] if cost[0, 0] + cost[1, 1] <= cost[0, 1] + cost[1, 0] else [1, 0]
        cluster_name = {c: names[perm[c]] for c in (0, 1)}

        df.loc[cand.index, "team"] = [cluster_name[c] for c in labels]
        df.loc[cand.index, "kit_dist"] = dist
        # Colour outliers are goalkeeper candidates; so are the detector's
        # own goalkeepers.
        cdet = det.loc[cand.index]
        gk_idx = cand.index[(dist > tcfg["outlier_distance"]) | (cdet == ROLE_GK)]
        df.loc[gk_idx, "role"] = ROLE_GK
        df.loc[gk_idx, "team"] = ""

        # Purity: share of a track's own samples that agree with its vote.
        s = samples[samples.track_id.isin(cand.index)]
        if len(s):
            sd = np.linalg.norm((s[["L", "a", "b"]].to_numpy() * w)[:, None, :]
                                - centers[None, :, :], axis=2).argmin(axis=1)
            s = s.assign(sample_team=[cluster_name[c] for c in sd])
            for tid, g in s.groupby("track_id"):
                if df.at[tid, "role"] == ROLE_PLAYER:
                    df.at[tid, "purity"] = float((g.sample_team == df.at[tid, "team"]).mean())

    # Goalkeeper candidates join the team whose players are nearest.
    pos = tracks.assign(cx=(tracks.x1 + tracks.x2) / 2, cy=tracks.y2)
    team_tids = [df.index[(df.role == ROLE_PLAYER) & (df.team == n)].tolist() for n in names]
    gks = df.index[df.role == ROLE_GK].tolist()
    span = tracks.groupby("track_id")["frame"].agg(["min", "max", "size"])
    for tid in gks:
        d = _team_nearest_distance(tid, team_tids, pos, tcfg["goalkeeper_nearest_k"])
        df.at[tid, "team"] = names[int(np.argmin(d))] if np.isfinite(d).any() else ""
    # At most one goalkeeper per team at a time: the detector's goalkeepers
    # first, then the longest-lived.
    for n in names:
        accepted: list[int] = []
        for tid in sorted([t for t in gks if df.at[t, "team"] == n],
                          key=lambda t: (det.get(t, "") != ROLE_GK, -span.at[t, "size"])):
            a0, a1 = span.at[tid, "min"], span.at[tid, "max"]
            clash = any(not (a1 < span.at[o, "min"] or a0 > span.at[o, "max"])
                        for o in accepted)
            if clash:
                df.at[tid, "role"] = ROLE_OTHER
                df.at[tid, "team"] = ""
            else:
                accepted.append(tid)

    # Off the pitch most of the time (stewards, staff): not a player.
    if positions is not None and len(positions):
        share_off = 1.0 - positions.groupby("track_id")["on_pitch"].mean()
        for tid, off in share_off.items():
            if (tid in df.index and off >= tcfg["off_pitch_share"]
                    and df.at[tid, "role"] in (ROLE_PLAYER, ROLE_GK)):
                df.at[tid, "role"] = ROLE_OTHER
                df.at[tid, "team"] = ""

    # Manual overrides win.
    for tid, label in (tcfg.get("overrides") or {}).items():
        tid = int(tid)
        if tid not in df.index:
            continue
        if label in names:
            if df.at[tid, "role"] not in (ROLE_PLAYER, ROLE_GK):
                df.at[tid, "role"] = ROLE_PLAYER
            df.at[tid, "team"] = label
        elif label in (ROLE_REF, ROLE_OTHER):
            df.at[tid, "role"] = label
            df.at[tid, "team"] = ""
    return df


def run_teams(video_path: str, tracks: pd.DataFrame, cfg: dict[str, Any],
              out_path: str, trk_path: str, force: bool = False,
              pos_path: str | None = None) -> pd.DataFrame:
    tcfg = cfg["teams"]
    role_classes = cfg["detect"].get("role_classes") or {}
    positions = None
    key = {"teams": tcfg, "role_classes": role_classes,
           "tracks": file_sig(trk_path), "video": file_sig(video_path)}
    if pos_path and os.path.exists(pos_path):
        positions = pd.read_parquet(pos_path)
        key["positions"] = file_sig(pos_path)
    if not force and is_fresh(out_path, key):
        print(f"[teams] cache hit -> {out_path} (use --force to redo)")
        return pd.read_parquet(out_path)

    info = probe(video_path)
    plan = plan_samples(tracks, info.fps, tcfg)
    samples = extract_samples(video_path, plan, tcfg)
    feats = samples.groupby("track_id")[["L", "a", "b", "dark_frac"]].median()
    feats["n_samples"] = samples.groupby("track_id").size()
    det_roles = detector_roles(tracks, role_classes, tcfg["detector_role_min_share"])
    df = classify(feats, samples, tracks, tcfg, positions, det_roles)

    # Tracks too small to sample get no team.
    missing = sorted(set(tracks.track_id) - set(df.index))
    for tid in missing:
        df.loc[tid, ["role", "team", "n_samples"]] = [ROLE_OTHER, "", 0]
    df.index.name = "track_id"
    df = df.reset_index()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    counts = df.groupby(["role", "team"]).size()
    print(f"[teams] {len(df)} tracks, {len(samples)} colour samples -> {out_path}")
    for (role, team), n in counts.items():
        print(f"[teams]   {role:<10} {team or '-':<10} {n}")
    return df
